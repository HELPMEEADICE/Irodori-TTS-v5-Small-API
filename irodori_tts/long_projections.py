"""Batch independent projections of the same input in long RF step graphs."""
import logging

import torch
from torch import nn


def _project(x, weights):
    # Each output has its original contiguous layout. No concatenated output
    # dimension or change of the inner product's length.
    flat = x.view(-1, x.shape[-1])
    result = torch.bmm(flat.expand(len(weights), -1, -1), weights.transpose(1, 2))
    return result.view(len(weights), *x.shape[:2], -1).unbind()


class _Group:
    def __init__(self, layers, approved):
        self.layers = layers
        self.approved = approved
        self.weights = torch.stack([layer.weight for layer in layers])
        # The resident API model is fixed. Reuse the packed storage for the
        # original nn.Linear path as well, without retaining a second model.
        for layer, weight in zip(layers, self.weights.unbind(), strict=True):
            layer.weight.set_(weight)

    def __call__(self, x):
        if (x.ndim == 3 and x.shape[:2] in self.approved and x.is_contiguous()
                and x.dtype == self.weights.dtype and x.device == self.weights.device
                and torch.is_inference_mode_enabled()):
            return _project(x, self.weights)
        return None

    def matches(self, x):
        outputs = _project(x, self.weights)
        return all(torch.equal(output.view(torch.int16), layer(x).view(torch.int16))
                   for layer, output in zip(self.layers, outputs, strict=True))


@torch.inference_mode()
def enable_long_projections(model):
    device = model.device
    # Keep other cuBLAS builds and GPU architectures on their original GEMMs.
    if (model.training or model.dtype != torch.bfloat16 or device.type != "cuda"
            or torch.cuda.get_device_capability(device) != (12, 0)
            or torch.__version__ != "2.10.0+cu128"):
        return False
    groups = []
    for block in model.blocks:
        attn, mlp = block.attention, block.mlp
        groups.append((attn, (attn.wq, attn.wk, attn.wv, attn.gate), 1280))
        groups.append((mlp, (mlp.w1, mlp.w3), 3680))
    if any(type(layer) is not nn.Linear or layer.bias is not None
           or layer.weight.shape != (width, 1280) or layer.weight.dtype != model.dtype
           or layer.weight.device != device
           for _, layers, width in groups for layer in layers):
        return False
    approved, checked = set(), set()
    for module, layers, _ in groups:
        module.long_projection = _Group(layers, approved)

    def prepare(batch, frames):
        # cuBLAS can choose different algorithms for new shapes. Probe both
        # real weight layouts before capture and keep the original path on mismatch.
        shape = (batch, frames)
        if not 750 <= frames <= 1500 or batch not in (1, 2, 3, 4) or shape in checked:
            return
        checked.add(shape)
        try:
            rng = torch.Generator(device=device).manual_seed(42)
            x = torch.randn((*shape, 1280), device=device, dtype=torch.bfloat16, generator=rng)
            if all(module.long_projection.matches(x) for module, _, _ in groups[:2]):
                approved.add(shape)
            else:
                logging.warning("Long RF projection mismatch for %s, using linear layers", shape)
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as exc:
            logging.warning("Long RF projections unavailable for %s: %s", shape, exc)

    model.prepare_long_projections = prepare
    return True
