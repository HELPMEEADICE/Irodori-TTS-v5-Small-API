"""Pack noisy and conditioning KV in one pass without changing SDPA layout."""
import logging

import torch


# Each CTA copies one token from one of six segments. All lanes in the CTA
# take the same branch. uint4 moves eight BF16 elements without arithmetic.
_SOURCE = r"""
extern "C" __global__ void pack_kv(
    const uint4 *k0, const uint4 *v0, const uint4 *k1, const uint4 *v1,
    const uint4 *k2, const uint4 *v2, const uint4 *k3, const uint4 *v3,
    const uint4 *k4, const uint4 *v4, const uint4 *k5, const uint4 *v5,
    uint4 *keys, uint4 *values, int n0, int n1, int n2, int n3, int n4, int n5) {
    int t = blockIdx.x;
    int dest = (blockIdx.y * gridDim.x + t) * blockDim.x + threadIdx.x;
    #define COPY(N) if (t < n##N) { \
        int src = (blockIdx.y * n##N + t) * blockDim.x + threadIdx.x; \
        keys[dest] = k##N[src]; values[dest] = v##N[src]; return; \
    } t -= n##N;
    COPY(0) COPY(1) COPY(2) COPY(3) COPY(4) COPY(5)
}
"""


def _pack(kernel, device, k, v, context):
    batch, length, heads, width = k.shape
    lanes, tail = divmod(heads * width, 8)
    if (len(context) != 10 or not 0 < batch <= 65535 or not length
            or tail or not 0 < lanes <= 1024):
        return None
    tensors = (k, v, *context)
    if any(t.device != device or t.dtype != torch.bfloat16 or not t.is_contiguous()
           or t.ndim != 4 or t.shape[0] != batch or t.shape[2:] != (heads, width)
           or t.data_ptr() % 16 for t in tensors):
        return None
    sizes = [t.shape[1] for t in tensors[::2]]
    total = sum(sizes)
    if total * batch * lanes >= 2**31 or sizes != [t.shape[1] for t in tensors[1::2]]:
        return None
    keys = k.new_empty((batch, total, heads, width))
    values = torch.empty_like(keys)
    kernel(grid=(total, batch, 1), block=(lanes, 1, 1),
           args=[*tensors, keys, values, *sizes], stream=torch.cuda.current_stream(device))
    return keys, values


@torch.inference_mode()
def enable_kv(model):
    device = model.device
    try:
        with torch.cuda.device(device):
            kernel = torch.cuda._compile_kernel(_SOURCE, "pack_kv")
            def pack(k, v, context):
                return _pack(kernel, device, k, v, context)

            attn = model.blocks[0].attention
            rng = torch.Generator(device=device).manual_seed(42)
            data = [torch.randn((3, n, attn.heads, attn.head_dim), device=device,
                                dtype=torch.bfloat16, generator=rng)
                    for n in (401, 97, 52, 1, 1, 3) for _ in range(2)]
            result = pack(data[0], data[1], data[2:])
            if result is None or any(not torch.equal(t, torch.cat(data[i::2], 1))
                                     for i, t in enumerate(result)):
                raise ValueError("BF16 KV packing mismatch")
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        logging.warning("Optional KV packing unavailable: %s", exc)
        return False
    for block in model.blocks:
        block.attention.pack_kv = pack
    return True
