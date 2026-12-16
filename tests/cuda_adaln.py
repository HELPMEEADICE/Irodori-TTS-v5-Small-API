"""Compare AdaLN, gated residuals and sigmoid gating across clip lengths."""
from types import SimpleNamespace

import torch

from irodori_tts.cuda_adaln import _apply_row, _checked_row_adaln, enable_adaln
from irodori_tts.cuda_rms import checked_row_rms, row_inverse_rms
from irodori_tts.cuda_swiglu import enable_swiglu
from irodori_tts.layers import LowRankAdaLN


@torch.inference_mode()
def verify():
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(2026)
    reduction = checked_row_rms(device, 1280, 1e-6, rng)
    if reduction is not None:
        for rows in (32, 33, 397, 1200, 2556, 4097):
            data = torch.randn((rows, 1280), generator=rng, device=device, dtype=dtype)
            data[0].zero_()
            expected = torch.rsqrt(data.float().square().mean(-1, keepdim=True) + 1e-6)
            actual = row_inverse_rms(reduction, data)
            assert torch.equal(expected.view(torch.int32), actual.view(torch.int32)), rows
        print("Fused AdaLN FP32 reduction PASS")
    else:
        print("Fused AdaLN FP32 reduction unavailable, testing fallback")
    for width in (1280, 510):
        layer = LowRankAdaLN(width, 16, 1e-6).to(device=device, dtype=dtype)
        block = SimpleNamespace(attention_adaln=layer, mlp_adaln=layer,
                                attention=SimpleNamespace(), mlp=SimpleNamespace())
        model = SimpleNamespace(blocks=[block], device=device, dtype=dtype)
        has_gate = enable_swiglu(model)
        if not enable_adaln(model):
            print("Optional AdaLN kernel unavailable, using PyTorch")
            return
        row = None
        for batch, frames in ((1, 1), (3, 33), (3, 400), (2, 831), (1, 852), (3, 1041)):
            x = torch.randn(batch, frames, width, generator=rng, device=device, dtype=dtype)
            mod = torch.randn(3, batch, 1, width, generator=rng, device=device, dtype=dtype)
            shift, scale, gate = mod
            fp = x.float()
            norm = fp * torch.rsqrt((fp * fp).mean(dim=-1, keepdim=True) + layer.eps)
            expected = (norm * scale + shift).bfloat16()
            if width == 1280 and frames == 33 and reduction is not None:
                row = _checked_row_adaln(x, shift, scale, layer.eps, expected)
                print("Single-kernel AdaLN enabled:", row is not None)
            if row is not None:
                fused = _apply_row(row, x, shift, scale)
                assert torch.equal(expected.view(torch.int16), fused.view(torch.int16)), frames
                # Contiguous slices can still be misaligned for ushort4 loads.
                offset = torch.empty(x.numel()+1, dtype=dtype, device=device)[1:].view_as(x)
                offset.copy_(x)
                fallback, _ = layer(offset, None, mod)
                assert torch.equal(expected.view(torch.int16), fallback.view(torch.int16)), frames
            actual, actual_gate = layer(x, None, mod)
            assert torch.equal(expected.view(torch.int16), actual.view(torch.int16)), (width, frames)
            assert torch.equal(gate, actual_gate)
            for branch in (actual, actual[..., ::2]):
                value = x if branch is actual else x[..., ::2]
                weight = gate if branch is actual else gate[..., ::2]
                expected = value + weight * branch
                result = block.fused_residual(value, weight, branch)
                assert torch.equal(expected.view(torch.int16), result.view(torch.int16))
                if has_gate:
                    expected = branch * torch.sigmoid(value)
                    result = block.attention.fused_gate(value, branch)
                    assert torch.equal(expected.view(torch.int16), result.view(torch.int16))
    print("Fused AdaLN and residual PASS, sigmoid gate", "PASS" if has_gate else "unavailable")


if __name__ == "__main__" and torch.cuda.is_available():
    verify()
