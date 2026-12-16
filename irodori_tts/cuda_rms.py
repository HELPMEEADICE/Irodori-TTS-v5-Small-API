"""Keep the original PyTorch RMS reduction order for BF16 inputs."""
from functools import lru_cache
import logging

import torch


# On 1280-wide contiguous FP32 rows with >=32 rows, Reduce.cuh assigns a
# warp per row and four accumulators per lane. Keep the same addition tree
# and separate square rounding without writing out the full FP32 tensor.
ROW_REDUCTION = r"""
__device__ __forceinline__ float row_reduce(float *acc) {
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, delta));
    return rsqrtf(__fadd_rn(__fmul_rn(sum, 1.0f / 1280.0f), EPSILON));
}
"""

_ROW_RMS = ROW_REDUCTION + r"""
extern "C" __global__ void row_rms(const unsigned short *x, float *inv, int rows) {
    int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= rows) return;
    int lane = threadIdx.x;
    float acc[4] = {};
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        const unsigned short *p = x + row * 1280 + lane * 4 + j * 128;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float a = __uint_as_float((unsigned)p[k] << 16);
            acc[k] = __fadd_rn(acc[k], __fmul_rn(a, a));
        }
    }
    float inverse = row_reduce(acc);
    if (lane == 0)
        inv[row] = inverse;
}
"""


def row_inverse_rms(kernel, x):
    inv = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
    rows = inv.numel()
    kernel(grid=((rows + 3)//4, 1, 1), block=(32, 4, 1),
           args=[x, inv, rows], stream=torch.cuda.current_stream(x.device))
    return inv


def checked_row_rms(device, width, eps, rng):
    """Call before graph capture. Other PyTorch reduction layouts use inverse_rms."""
    if width != 1280:
        return None
    try:
        source = _ROW_RMS.replace("EPSILON", f"{eps:.17e}f")
        kernel = torch.cuda._compile_kernel(source, "row_rms")
        x = torch.randn((2049, width), generator=rng, device=device, dtype=torch.bfloat16)
        expected = inverse_rms(x, eps)
        if not torch.equal(row_inverse_rms(kernel, x).view(torch.int32), expected.view(torch.int32)):
            raise ValueError("FP32 RMS mismatch")
        return kernel
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        logging.warning("Optional CUDA AdaLN reduction unavailable: %s", exc)
        return None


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
