"""Fuse BF16 SwiGLU and attention gating with the installed PyTorch activations."""
import logging

import torch
import torch.nn.functional as F


_SOURCE = r"""
extern "C" __global__ void swiglu(const unsigned short *gate, const unsigned short *value,
                                 const unsigned short *activation, unsigned short *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = __uint_as_float((unsigned)activation[gate[i]] << 16);
    float b = __uint_as_float((unsigned)value[i] << 16);
    float product = __fmul_rn(a, b);
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(product));
    out[i] = result;
}
"""


@torch.inference_mode()
def enable_swiglu(model):
    """A BF16 gate has only 65536 possible bit patterns, including signed zero."""
    device = model.device
    if (not hasattr(torch.cuda, "_compile_kernel") or not torch.version.cuda
            or model.dtype != torch.bfloat16 or device.type != "cuda"
            or torch.cuda.get_device_capability(device)[0] < 8):
        return False
    try:
        with torch.cuda.device(device):
            kernel = torch.cuda._compile_kernel(_SOURCE, "swiglu")
            bits = torch.arange(65536, device=device, dtype=torch.int32).short().view(torch.bfloat16)
            def apply(gate, value, table, activation):
                n = gate.numel()
                if (not 0 < n < 2**31 or gate.shape != value.shape
                        or any(t.device != device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                               for t in (gate, value))):
                    return activation(gate) * value
                out = torch.empty_like(gate)
                kernel(grid=((n+255)//256, 1, 1), block=(256, 1, 1),
                       args=[gate, value, table, out, n], stream=torch.cuda.current_stream(device))
                return out

            silu = F.silu(bits)
            sigmoid = torch.sigmoid(bits)

            def swiglu(gate, value):
                return apply(gate, value, silu, F.silu)

            def attention_gate(gate, value):
                return apply(gate, value, sigmoid, torch.sigmoid)

            values = torch.linspace(-2, 2, 65536, device=device).bfloat16()
            for fused, table in ((swiglu, silu), (attention_gate, sigmoid)):
                actual = fused(bits, values)
                expected = table * values
                valid = ~expected.isnan()
                if not torch.equal(actual.view(torch.int16)[valid], expected.view(torch.int16)[valid]):
                    raise ValueError("BF16 gate output mismatch")
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        logging.warning("Optional CUDA SwiGLU unavailable: %s", exc)
        return False
    for block in model.blocks:
        block.mlp.fused_swiglu = swiglu
        block.attention.fused_gate = attention_gate
    return True
