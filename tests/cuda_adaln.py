"""Compare AdaLN, gated residuals and sigmoid gating across clip lengths."""
from types import SimpleNamespace

import torch

from irodori_tts.cuda_adaln import enable_adaln
from irodori_tts.cuda_swiglu import enable_swiglu
from irodori_tts.layers import LowRankAdaLN


@torch.inference_mode()
def verify():
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(2026)
    for width in (1280, 510):
        layer = LowRankAdaLN(width, 16, 1e-6).to(device=device, dtype=dtype)
        block = SimpleNamespace(attention_adaln=layer, mlp_adaln=layer,
                                attention=SimpleNamespace(), mlp=SimpleNamespace())
        model = SimpleNamespace(blocks=[block], device=device, dtype=dtype)
        has_gate = enable_swiglu(model)
        if not enable_adaln(model):
            print("Optional AdaLN kernel unavailable, using PyTorch")
            return
        for batch, frames in ((1, 1), (3, 33), (3, 400), (2, 831)):
            x = torch.randn(batch, frames, width, generator=rng, device=device, dtype=dtype)
            mod = torch.randn(3, batch, 1, width, generator=rng, device=device, dtype=dtype)
            shift, scale, gate = mod
            fp = x.float()
            norm = fp * torch.rsqrt((fp * fp).mean(dim=-1, keepdim=True) + layer.eps)
            expected = (norm * scale + shift).bfloat16()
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
