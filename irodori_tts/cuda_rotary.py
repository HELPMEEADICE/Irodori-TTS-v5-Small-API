"""Optional CUDA inference kernel for the final RMSNorm operations and half RoPE."""
import logging
import torch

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
    const float *x, const float *inv, const unsigned short *w,
    const float *cosine, const float *sine, unsigned short *out,
    int pairs, int heads, int dim) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= pairs * 2) return;
    int row = i / dim, head = row % heads, lane = i % dim;
    int j = head * dim + lane;
    float r = inv[row];
    unsigned short a = bf(__fmul_rn(__fmul_rn(x[i], r), fp(w[j])));
    unsigned short b = bf(__fmul_rn(__fmul_rn(x[i+1], r), fp(w[j+1])));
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
    fp = x.float()
    inv = torch.rsqrt((fp * fp).mean(-1, keepdim=True) + norm.eps)
    out = torch.empty_like(x)
    pairs = x.numel() // 2
    if pairs:
        kernel(grid=((pairs+255)//256, 1, 1), block=(256, 1, 1),
               args=[fp, inv, norm.weight, *factors, out, pairs, *x.shape[-2:]],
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
    for block in model.blocks:
        block.attention.rotary_kernel = kernel
    return True
