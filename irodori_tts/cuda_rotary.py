"""Optional CUDA inference kernels for RMSNorm and half RoPE."""
import logging
import struct
import torch
from .cuda_rms import inverse_rms

# Match the contiguous FP32 mean's lane assignment and reduction tree. For
# 64 columns PyTorch reads strided pairs, for 128 it reads aligned groups of 4.
_MEAN = r"""
extern "C" __global__ void mean_square(const unsigned short *x, float *out, int rows) {
    int row = blockIdx.x * 8 + threadIdx.y, lane = threadIdx.x;
    if (row >= rows) return;
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < WIDTH / 32; ++j) {
        int col = WIDTH == 64 ? lane + j * 32 : lane * 4 + j;
        float a = __uint_as_float((unsigned)x[row * WIDTH + col] << 16);
        sum = __fadd_rn(sum, __fmul_rn(a, a));
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, delta));
    if (lane == 0) out[row] = sum / WIDTH;
}
"""


def _mean_square(kernel, x):
    out = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
    rows = out.numel()
    kernel(grid=((rows + 7)//8, 1, 1), block=(32, 8, 1), args=[x, out, rows],
           stream=torch.cuda.current_stream(x.device))
    return out


def _checked_mean(device, width):
    if width not in (64, 128):
        return None
    try:
        kernel = torch.cuda._compile_kernel(_MEAN.replace("WIDTH", str(width)), "mean_square")
        rng = torch.Generator(device=device).manual_seed(17)
        x = torch.randn((4097, width), device=device, generator=rng, dtype=torch.bfloat16)
        if torch.equal(_mean_square(kernel, x), x.float().square().mean(-1, keepdim=True)):
            return kernel
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        logging.warning("Optional CUDA mean square unavailable: %s", exc)
    return None


# Preserve the PyTorch reduction and round the normalized Q/K to BF16 *before*
# rotating. A contracted multiply/add here changes seeded speech.
_SOURCE = r"""
__device__ unsigned short bf(float x) {
    unsigned short y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
__device__ float fp(unsigned short a) { return __uint_as_float((unsigned)a << 16); }

extern "C" __global__ void norm_rope(
    const unsigned short *x, const float *inv, const unsigned short *w,
    const float *cosine, const float *sine, unsigned short *out,
    int pairs, int heads, int dim) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= pairs * 2) return;
    int row = i / dim, head = row % heads, lane = i % dim;
    int j = head * dim + lane;
    float r = inv[row];
    unsigned short a = bf(__fmul_rn(__fmul_rn(fp(x[i]), r), fp(w[j])));
    unsigned short b = bf(__fmul_rn(__fmul_rn(fp(x[i+1]), r), fp(w[j+1])));
    if (head < heads / 2) {
        int p = (row / heads) * dim + lane;
        float c = cosine[p], s = sine[p+1];
        float u = fp(a), v = fp(b);
        a = bf(__fadd_rn(__fmul_rn(u, c), __fmul_rn(v, -s)));
        b = bf(__fadd_rn(__fmul_rn(v, c), __fmul_rn(u, s)));
    }
    out[i] = a;
    out[i+1] = b;
}
"""


# Each warp keeps one head in registers through normalization and rotation.
# Use the same lane layout as _MEAN and preserve the intermediate BF16 round.
_WARP = r"""
extern "C" __global__ void warp_rope(
    const unsigned short *x, const unsigned short *w, const float *cosine,
    const float *sine, unsigned short *out, int rows, int heads, int eps_bits) {
    int row = blockIdx.x * 8 + threadIdx.y, lane = threadIdx.x;
    if (row >= rows) return;
    int head = row % heads;
    float v[WIDTH/32], sum = 0.f;
    #pragma unroll
    for (int j = 0; j < WIDTH/32; ++j) {
        int col = WIDTH == 64 ? lane + j*32 : lane*4 + j;
        v[j] = fp(x[row * WIDTH + col]);
        sum = __fadd_rn(sum, __fmul_rn(v[j], v[j]));
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, delta));
    float r = rsqrtf(__fadd_rn(__shfl_sync(0xffffffff, sum, 0) / WIDTH, __int_as_float(eps_bits)));
    #pragma unroll
    for (int j = 0; j < WIDTH/32; ++j) {
        int col = WIDTH == 64 ? lane + j*32 : lane*4 + j;
        v[j] = fp(bf(__fmul_rn(__fmul_rn(v[j], r), fp(w[head * WIDTH + col]))));
    }
    #pragma unroll
    for (int j = 0; j < WIDTH/32; ++j) {
        int col = WIDTH == 64 ? lane + j*32 : lane*4 + j;
        float a = v[j];
        if (head < heads / 2) {
            float b = WIDTH == 64 ? __shfl_xor_sync(0xffffffff, a, 1) : v[j ^ 1];
            int p = (row / heads) * WIDTH + col;
            a = __fadd_rn(__fmul_rn(a, cosine[p]), __fmul_rn(b, sine[p]));
        }
        out[row * WIDTH + col] = bf(a);
    }
}
"""


def _warp_apply(kernel, x, norm, factors, eps_bits):
    rows = x.numel() // x.shape[-1]
    out = torch.empty_like(x)
    kernel(grid=((rows + 7)//8, 1, 1), block=(32, 8, 1),
           args=[x, norm.weight, *factors, out, rows, x.shape[-2], eps_bits],
           stream=torch.cuda.current_stream(x.device))
    return out


def normalized_rotary(kernel, x, norm, factors):
    # Inputs are the contiguous DiT projections and paired, per-position
    # FP32 factors from JointAttention.geometry. Never read arbitrary strides.
    if (not x.is_contiguous() or x.dtype != torch.bfloat16 or x.numel() >= 2**31
            or norm.weight.dtype != torch.bfloat16 or not norm.weight.is_contiguous()
            or norm.weight.shape != x.shape[-2:] or norm.weight.device != x.device
            or any(t.shape != (*x.shape[:2], 1, x.shape[-1] // 2, 2)
                   or t.dtype != torch.float32 or not t.is_contiguous()
                   or t.device != x.device for t in factors)):
        from .layers import half_rotary
        return half_rotary(norm(x), None, factors)
    warp = getattr(norm, "warp_rope", None)
    if (warp is not None and x.shape[-1] == warp[0] and norm.eps == warp[1]
            and x.numel() // x.shape[-1] >= 32):
        return _warp_apply(warp[2], x, norm, factors, warp[3])
    mean = getattr(norm, "mean_square_kernel", None)
    if mean is not None and x.shape[-1] == mean[0] and x.numel() // x.shape[-1] >= 32:
        inv = torch.rsqrt(_mean_square(mean[1], x) + norm.eps)
    else:
        inv = inverse_rms(x, norm.eps)
    out = torch.empty_like(x)
    pairs = x.numel() // 2
    if pairs:
        kernel(grid=((pairs+255)//256, 1, 1), block=(256, 1, 1),
               args=[x, inv, norm.weight, *factors, out, pairs, *x.shape[-2:]],
               stream=torch.cuda.current_stream(x.device))
    return out


@torch.inference_mode()
def enable_rotary(model):
    from .layers import half_rotary, rotary_factors
    if not hasattr(torch.cuda, "_compile_kernel") or not torch.version.cuda:
        return False
    device = model.device
    first = model.blocks[0].attention
    if (first.heads % 2 or first.head_dim % 2 or model.dtype != torch.bfloat16
            or torch.cuda.get_device_capability(device)[0] < 8):
        return False
    try:
        with torch.cuda.device(device):
            kernel = torch.cuda._compile_kernel(_SOURCE, "norm_rope")
            mean = _checked_mean(device, first.head_dim)
            pos = torch.arange(101, device=device).expand(3, -1)
            factors = rotary_factors(first.head_dim, pos, paired=True)
            x = torch.linspace(-4, 4, pos.numel()*first.dim, device=device).view(
                *pos.shape, first.heads, first.head_dim).bfloat16()
            expected = half_rotary(first.q_norm(x), pos, factors)
            if not torch.equal(normalized_rotary(kernel, x, first.q_norm, factors), expected):
                raise ValueError("BF16 output mismatch")
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        logging.warning("Optional CUDA rotary kernel unavailable: %s", exc)
        return False
    warp = None
    if mean is not None:
        try:
            with torch.cuda.device(device):
                eps = first.q_norm.eps
                bits = struct.unpack("i", struct.pack("f", eps))[0]
                code = _SOURCE + _WARP.replace("WIDTH", str(first.head_dim))
                fused = torch.cuda._compile_kernel(code, "warp_rope")
                result = _warp_apply(fused, x, first.q_norm, factors, bits)
                if torch.equal(result.view(torch.int16), expected.view(torch.int16)):
                    warp = (first.head_dim, eps, fused, bits)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            logging.warning("Optional warp rotary unavailable: %s", exc)
    for block in model.blocks:
        block.attention.rotary_kernel = kernel
        for norm in (block.attention.q_norm, getattr(block.attention, "k_norm", None)):
            if norm is not None and block.attention.head_dim == first.head_dim:
                norm.mean_square_kernel = (first.head_dim, mean) if mean is not None else None
                norm.warp_rope = warp
    return True
