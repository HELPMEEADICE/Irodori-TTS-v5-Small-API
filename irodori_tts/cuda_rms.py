"""Keep the original PyTorch reduction without materializing float32 inputs."""
from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def square_kernel(device):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(r"""
            extern "C" __global__ void square_bf16(const unsigned short *x, float *out, int n) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) {
                    float a = __uint_as_float((unsigned)x[i] << 16);
                    out[i] = __fmul_rn(a, a);
                }
            }
        """, "square_bf16")


def inverse_rms(x, eps):
    # Callers check contiguous BF16, model device and 32-bit index range.
    squares = torch.empty_like(x, dtype=torch.float32)
    n = x.numel()
    if n:
        square_kernel(x.device)(grid=((n+255)//256, 1, 1), block=(256, 1, 1),
                                args=[x, squares, n], stream=torch.cuda.current_stream(x.device))
    return torch.rsqrt(squares.mean(dim=-1, keepdim=True) + eps)
