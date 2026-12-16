"""Optional BF16 inference kernel for AdaLN with PyTorch's original RMS reduction."""
import logging

import torch
from .cuda_rms import inverse_rms


# Each (batch, frame) uses one RMS factor, with a common shift/scale per batch
# item. Preserve all three FP32 roundings, including the one before the add.
_SOURCE = r"""
__device__ float fp(unsigned short a) { return __uint_as_float((unsigned)a << 16); }

extern "C" __global__ void adaln(
    const unsigned short *x, const float *inv, const unsigned short *shift,
    const unsigned short *scale, unsigned short *out, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    int row = blockIdx.z * gridDim.y + blockIdx.y;
    int i = row * width + col;
    int j = blockIdx.z * width + col;
    float norm = __fmul_rn(fp(x[i]), inv[row]);
    float value = __fadd_rn(__fmul_rn(norm, fp(scale[j])), fp(shift[j]));
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
    out[i] = result;
}
"""


def _apply(kernel, x, inv, shift, scale):
    batch, frames, width = x.shape
    out = torch.empty_like(x, dtype=torch.bfloat16)
    kernel(grid=((width + 255) // 256, frames, batch), block=(256, 1, 1),
           args=[x, inv, shift, scale, out, width],
           stream=torch.cuda.current_stream(x.device))
    return out


@torch.inference_mode()
def enable_adaln(model):
    """Compile and check on the model device before any graph capture."""
    if (not hasattr(torch.cuda, "_compile_kernel") or not torch.version.cuda
            or model.dtype != torch.bfloat16 or model.device.type != "cuda"
            or torch.cuda.get_device_capability(model.device)[0] < 8):
        return False
    device = model.device
    try:
        with torch.cuda.device(device):
            kernel = torch.cuda._compile_kernel(_SOURCE, "adaln")
            layer = model.blocks[0].attention_adaln
            width = layer.shift_up.out_features
            # A private generator leaves request seeding and the global RNG alone.
            rng = torch.Generator(device=device).manual_seed(42)
            x = torch.randn((3, 101, width), generator=rng, device=device,
                            dtype=torch.bfloat16).float()
            shift, scale = torch.randn((2, 3, 1, width), generator=rng, device=device,
                                       dtype=torch.bfloat16)
            inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + layer.eps)
            expected = (x * inv * scale + shift).bfloat16()
            actual = _apply(kernel, x.bfloat16(), inverse_rms(x.bfloat16(), layer.eps), shift, scale)
            if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                raise ValueError("BF16 output mismatch")
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        logging.warning("Optional CUDA AdaLN kernel unavailable: %s", exc)
        return False

    def apply(x, eps, shift, scale):
        if (x.device == device and x.ndim == 3 and x.is_contiguous()
                and 0 < x.numel() < 2**31 and max(x.shape[:2]) <= 65535
                and all(t.device == device and t.dtype == torch.bfloat16
                        and t.shape == (x.shape[0], 1, x.shape[2]) and t.is_contiguous()
                        for t in (shift, scale))):
            return _apply(kernel, x, inverse_rms(x, eps), shift, scale)
        x = x.float()
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
        return (x * inv * scale + shift).bfloat16()

    for block in model.blocks:
        block.attention_adaln.fused_adaln = apply
        block.mlp_adaln.fused_adaln = apply
    return True
