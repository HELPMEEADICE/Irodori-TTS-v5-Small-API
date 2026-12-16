"""Compare the optional CUDA math paths with PyTorch on the current GPU."""
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from irodori_tts.attention import prefix_key_mask_attention
from irodori_tts.cuda_kv import enable_kv
from irodori_tts.cuda_rotary import _mean_square, enable_rotary, normalized_rotary
from irodori_tts.layers import RMSNorm, half_rotary, rotary_factors


@torch.inference_mode()
def verify():
    torch.manual_seed(2026)
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    for length in (1, 29, 31, 56, 63, 64, 65, 127, 129, 187, 256, 257):
        qkv = torch.randn(3, 1, length, 12, 64, dtype=dtype, device=device)
        mask = torch.arange(length, device=device)[None] < length - length//4
        if length == 1:
            mask.zero_()
            qkv.zero_()
        with patch.dict(os.environ, IRODORI_SDPA_BUCKETS="0"):
            expected = prefix_key_mask_attention(*qkv, mask)
        with patch.dict(os.environ, IRODORI_SDPA_BUCKETS="1"):
            actual = prefix_key_mask_attention(*qkv, mask)
        assert torch.equal(expected, actual), length
    print("Reference attention PASS")
    for heads, dim in ((20, 64), (10, 128)):
        norm = RMSNorm((heads, dim)).to(device=device, dtype=dtype)
        norm.weight.normal_()
        attn = SimpleNamespace(dim=heads*dim, heads=heads, head_dim=dim, q_norm=norm)
        model = SimpleNamespace(device=device, dtype=dtype, blocks=[SimpleNamespace(attention=attn)])
        if enable_kv(model):
            for batch, length in ((1, 17), (3, 851)):
                # Include arbitrary bit patterns, including NaNs and signed zeros.
                inputs = [torch.randint(-32768, 32768, (batch, n, heads, dim),
                                        device=device, dtype=torch.int16).view(dtype)
                          for n in (length, 131, 39, 1, 1, 7) for _ in range(2)]
                k, v, *context = inputs
                result = attn.pack_kv(k, v, context)
                for index, actual in enumerate(result):
                    expected = torch.cat(inputs[index::2], 1)
                    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                assert attn.pack_kv(k, v, context[:-2]) is None
                assert attn.pack_kv(k, v[:, :-1], context) is None
                assert attn.pack_kv(k, v, [context[0][:, ::2], *context[1:]]) is None
            print("KV packing PASS", dim)
        if not enable_rotary(model):
            print("Optional kernel unavailable, using PyTorch")
            return
        if norm.mean_square_kernel is not None:
            width, kernel = norm.mean_square_kernel
            for rows in (32, 33, 8191, 65536):
                data = torch.randn(rows, width, device=device, dtype=dtype)
                expected = data.float().square().mean(-1, keepdim=True)
                actual = _mean_square(kernel, data)
                assert torch.equal(expected.view(torch.int32), actual.view(torch.int32)), (rows, width)
            print("Mean square PASS", width)
        print("Warp rotary enabled:", norm.warp_rope is not None)
        for batch, length in ((1, 1), (1, 4), (3, 106), (2, 400), (3, 831)):
            x = torch.randn(batch, length, heads, dim, device=device, dtype=dtype)
            pos = torch.arange(length, device=device)[None] + torch.arange(batch, device=device)[:, None]
            factors = rotary_factors(dim, pos, paired=True)
            expected = half_rotary(norm(x), pos, factors)
            actual = normalized_rotary(attn.rotary_kernel, x, norm, factors)
            assert torch.equal(expected.view(torch.int16), actual.view(torch.int16)), (heads, length)
    print("Fused rotary PASS")


if __name__ == "__main__" and torch.cuda.is_available():
    verify()
