"""Check inference weight conversion without a GPU."""
import torch
from torch import nn

from irodori_tts.devices import move_module


class Probe(nn.Linear):
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        # A separate device-only pass would leave the whole model in FP32.
        assert self.weight.dtype == torch.bfloat16
        return self


def verify():
    model = nn.Sequential(Probe(3, 2, bias=False))
    weight = model[0].weight
    weight.grad = torch.full_like(weight, 1.25)
    expected = weight.detach().bfloat16()
    model.register_buffer("scale", torch.tensor([0.1]))
    model.register_buffer("rotary", torch.tensor([1 + 2j]), persistent=False)
    model.register_buffer("ids", torch.tensor([101, 102]))
    model.register_buffer("mask", torch.tensor([True, False]))
    model.register_buffer("unused", None)

    assert move_module(model, device=torch.device("cpu"), dtype=torch.bfloat16) is model
    assert model[0].weight is weight and weight.requires_grad
    torch.testing.assert_close(weight, expected)
    torch.testing.assert_close(weight.grad, torch.full_like(expected, 1.25))
    torch.testing.assert_close(model.scale, torch.tensor([0.1], dtype=torch.bfloat16))
    torch.testing.assert_close(model.rotary, torch.tensor([1 + 2j]))
    torch.testing.assert_close(model.ids, torch.tensor([101, 102]))
    torch.testing.assert_close(model.mask, torch.tensor([True, False]))
    assert model.unused is None
    print("PASS: single-pass conversion, gradients and mixed buffers")


if __name__ == "__main__":
    verify()
