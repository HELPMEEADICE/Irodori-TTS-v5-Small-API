"""Compare packed RF projections with independent linear layers on CUDA."""
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from irodori_tts.long_projections import enable_long_projections


@torch.inference_mode()
def verify():
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16
    torch.manual_seed(123)

    def linear(width):
        return nn.Linear(1280, width, bias=False, device=device, dtype=dtype)

    attention = SimpleNamespace(wq=linear(1280), wk=linear(1280), wv=linear(1280), gate=linear(1280))
    mlp = SimpleNamespace(w1=linear(3680), w3=linear(3680))
    model = SimpleNamespace(training=False, dtype=dtype, device=device,
                            blocks=[SimpleNamespace(attention=attention, mlp=mlp)])
    layers = [attention.wq, attention.wk, attention.wv, attention.gate, mlp.w1, mlp.w3]
    original = [m.weight.clone() for m in layers]
    if not enable_long_projections(model):
        print("Long projections unavailable on this build")
        return
    for layer, weight in zip(layers, original, strict=True):
        assert torch.equal(layer.weight, weight)
    for frames in (750, 751, 831, 840, 852, 1000, 1025, 1200, 1500):
        for batch in (1, 3):
            x = torch.randn(batch, frames, 1280, device=device, dtype=dtype)
            assert attention.long_projection(x) is None
            state = torch.cuda.get_rng_state()
            model.prepare_long_projections(batch, frames)
            assert torch.equal(state, torch.cuda.get_rng_state())
            for module in (attention, mlp):
                group = module.long_projection
                outputs = group(x)
                assert outputs is not None, (batch, frames)
                for out, layer in zip(outputs, group.layers, strict=True):
                    assert out.is_contiguous()
                    assert torch.equal(out.view(torch.int16), layer(x).view(torch.int16))
    x = x[:, :851].contiguous()
    with patch.object(mlp.long_projection, "matches", return_value=False):
        model.prepare_long_projections(3, 851)
    assert attention.long_projection(x) is None and mlp.long_projection(x) is None
    print("Long projections PASS, including simulated mismatch fallback")


if __name__ == "__main__" and torch.cuda.is_available():
    verify()
