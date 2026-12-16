"""Optional BF16 inference kernel for AdaLN with PyTorch's original RMS reduction."""
import logging

import torch
from .cuda_rms import ROW_REDUCTION, checked_row_rms, inverse_rms, row_inverse_rms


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


# The 1280-wide reduction visits ten aligned groups of four values per lane.
# Keep those groups in registers, then reuse them for modulation in the same
# warp. Broadcast lane zero only after completing the original addition tree.
_ROW_ADALN = ROW_REDUCTION + r"""
__device__ float fp(unsigned short a) { return __uint_as_float((unsigned)a << 16); }
__device__ unsigned short modulate(unsigned short x, float inv, unsigned short shift,
                                   unsigned short scale) {
    float value = __fadd_rn(__fmul_rn(__fmul_rn(fp(x), inv), fp(scale)), fp(shift));
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(value));
    return out;
}
extern "C" __global__ void row_adaln(
    const ushort4 *x, const ushort4 *shift, const ushort4 *scale, ushort4 *out, int frames) {
    int frame = blockIdx.x * 4 + threadIdx.y;
    if (frame >= frames) return;
    int row = (blockIdx.y * frames + frame) * 320 + threadIdx.x;
    int cond = blockIdx.y * 320 + threadIdx.x;
    ushort4 values[10];
    float acc[4] = {};
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        ushort4 v = x[row + j * 32];
        values[j] = v;
        float a[4] = {fp(v.x), fp(v.y), fp(v.z), fp(v.w)};
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            acc[k] = __fadd_rn(acc[k], __fmul_rn(a[k], a[k]));
    }
    float inv = __shfl_sync(0xffffffff, row_reduce(acc), 0);
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        ushort4 v = values[j], s = shift[cond + j * 32], m = scale[cond + j * 32];
        ushort4 result = {modulate(v.x, inv, s.x, m.x), modulate(v.y, inv, s.y, m.y),
                          modulate(v.z, inv, s.z, m.z), modulate(v.w, inv, s.w, m.w)};
        out[row + j * 32] = result;
    }
}
"""


def _apply_row(kernel, x, shift, scale):
    batch, frames, _ = x.shape
    out = torch.empty_like(x)
    kernel(grid=((frames+3)//4, batch, 1), block=(32, 4, 1),
           args=[x, shift, scale, out, frames], stream=torch.cuda.current_stream(x.device))
    return out


def _checked_row_adaln(x, shift, scale, eps, expected):
    try:
        source = _ROW_ADALN.replace("EPSILON", f"{eps:.17e}f")
        kernel = torch.cuda._compile_kernel(source, "row_adaln")
        actual = _apply_row(kernel, x, shift, scale)
        if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
            raise ValueError("BF16 row AdaLN mismatch")
        return kernel
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        logging.warning("Optional CUDA row AdaLN unavailable: %s", exc)
        return None


# Round the gated branch before summing with the skip connection. A single
# fused multiply-add changes the states passed to the next diffusion block.
_RESIDUAL = r"""
__device__ float fp(unsigned short a) { return __uint_as_float((unsigned)a << 16); }
__device__ unsigned short bf(float x) {
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}
extern "C" __global__ void residual(
    const unsigned short *x, const unsigned short *gate, const unsigned short *branch,
    unsigned short *out, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    int row = blockIdx.z * gridDim.y + blockIdx.y;
    int i = row * width + col;
    int j = blockIdx.z * width + col;
    unsigned short product = bf(__fmul_rn(fp(gate[j]), fp(branch[i])));
    out[i] = bf(__fadd_rn(fp(x[i]), fp(product)));
}
"""


def _residual(kernel, device, x, gate, branch):
    if (x.ndim != 3 or not 0 < x.numel() < 2**31 or max(x.shape[:2]) > 65535
            or branch.shape != x.shape or gate.shape != (x.shape[0], 1, x.shape[2])
            or any(t.device != device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (x, gate, branch))):
        return x + gate * branch
    batch, frames, width = x.shape
    out = torch.empty_like(x)
    kernel(grid=((width + 255) // 256, frames, batch), block=(256, 1, 1),
           args=[x, gate, branch, out, width], stream=torch.cuda.current_stream(device))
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
            residual_kernel = torch.cuda._compile_kernel(_RESIDUAL, "residual")

            def residual(x, gate, branch):
                return _residual(residual_kernel, device, x, gate, branch)

            expected = x.bfloat16() + shift * actual
            result = residual(x.bfloat16(), shift, actual)
            if not torch.equal(result.view(torch.int16), expected.view(torch.int16)):
                raise ValueError("BF16 gated residual mismatch")
            norm_eps = layer.eps
            row_kernel = checked_row_rms(device, width, norm_eps, rng)
            fused_row = (_checked_row_adaln(x.bfloat16(), shift, scale, norm_eps, actual)
                         if row_kernel is not None else None)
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
            if (row_kernel is not None and eps == norm_eps and x.shape[-1] == 1280
                    and x.shape[0] * x.shape[1] >= 32):
                if fused_row is not None and all(t.data_ptr() % 8 == 0 for t in (x, shift, scale)):
                    return _apply_row(fused_row, x, shift, scale)
                inv = row_inverse_rms(row_kernel, x)
            else:
                inv = inverse_rms(x, eps)
            return _apply(kernel, x, inv, shift, scale)
        x = x.float()
        inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
        return (x * inv * scale + shift).bfloat16()

    for block in model.blocks:
        block.fused_residual = residual
        block.attention_adaln.fused_adaln = apply
        block.mlp_adaln.fused_adaln = apply
    return True
