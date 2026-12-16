"""Check runtime empty-condition shortcuts without weights or CUDA."""
from dataclasses import fields
from itertools import product
from types import SimpleNamespace

import torch
from torch import nn

from irodori_tts.encoders import LatentEncoder
from irodori_tts.inference_runtime import InferenceRuntime
from irodori_tts.layers import RMSNorm
from irodori_tts.model import TextToLatentRFDiT


class MiniModel(TextToLatentRFDiT):
    def __init__(self):
        nn.Module.__init__(self)
        self.cfg = SimpleNamespace(speaker_patch_size=4, prefix_patch_size=4, speaker_dim=8,
                                   caption_dim=8, prefix_dim=8)
        self.speaker_encoder = self.prefix_encoder = LatentEncoder(
            in_dim=16, dim=8, layers=1, heads=2, mlp_ratio=2, norm_eps=1e-6, dropout=0
        )
        self.speaker_norm = self.prefix_norm = self.caption_norm = self.style_norm = RMSNorm(8)
        self.pretrained_caption_backbone = None
        self.caption_encoder = self.style_encoder = self.project
        self.calls = 0

    def project(self, backbone, ids, mask):
        self.calls += 1
        return ids[..., None].expand(-1, -1, 8).float()

    def encode_text(self, ids, mask):
        return ids[..., None].float()


@torch.inference_mode()
def verify():
    torch.set_num_threads(1)
    model = MiniModel().eval()
    runtime = SimpleNamespace(model=model, is_meanflow=False)
    batch = dict(text_ids=torch.ones(1, 5), text_mask=torch.ones(1, 5, dtype=torch.bool),
                 prefix_latent=torch.zeros(1, 1, 4), prefix_mask=torch.zeros(1, 1, dtype=torch.bool),
                 target_start=torch.zeros(1, dtype=torch.long), ref_latent=torch.randn(1, 4, 4),
                 voice_ids=torch.ones(1, 3), style_ids=torch.ones(1, 4))
    for speaker, voice, style in product((False, True), repeat=3):
        batch.update(ref_mask=torch.full((1, 4), speaker), voice_mask=torch.full((1, 3), voice),
                     style_mask=torch.full((1, 4), style))
        req = SimpleNamespace(voice_caption="voice" if voice else " ", style_caption="style" if style else None)
        plan = SimpleNamespace(num_candidates=1, req=req, uses_speaker=speaker)
        expected = model.encode_conditions(batch, include_prefix=True)
        for warm in (False, True):
            model.calls = 0
            runtime._encoders_warmed = warm
            actual = InferenceRuntime._encode_for_sampling(runtime, plan, batch)
            assert model.calls == (voice + style if warm else 2)
            for field in fields(actual):
                assert torch.equal(getattr(expected, field.name), getattr(actual, field.name)), field.name
    print("PASS: 16 condition combinations")


if __name__ == "__main__":
    verify()
