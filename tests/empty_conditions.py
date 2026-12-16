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
    runtime = SimpleNamespace(model=model, is_meanflow=False, model_device=torch.device("cpu"),
                              _lora_adapter_names={}, _reference_wavs=SimpleNamespace(max_entries=1),
                              _last_text=None, _last_speaker=None)
    batch = dict(text_ids=torch.ones(1, 5), text_mask=torch.ones(1, 5, dtype=torch.bool),
                 prefix_latent=torch.zeros(1, 1, 4), prefix_mask=torch.zeros(1, 1, dtype=torch.bool),
                 target_start=torch.zeros(1, dtype=torch.long), ref_latent=torch.randn(1, 4, 4),
                 voice_ids=torch.ones(1, 3), style_ids=torch.ones(1, 4))
    for speaker, voice, style in product((False, True), repeat=3):
        batch.update(ref_mask=torch.full((1, 4), speaker), voice_mask=torch.full((1, 3), voice),
                     style_mask=torch.full((1, 4), style))
        req = SimpleNamespace(voice_caption="voice" if voice else " ", style_caption="style" if style else None)
        plan = SimpleNamespace(num_candidates=1, req=req, uses_speaker=speaker,
                               reference_source=batch["ref_latent"] if speaker else None,
                               text_token_key=(1,) * 5)
        expected = model.encode_conditions(batch, include_prefix=True)
        for warm in (False, True):
            model.calls = 0
            runtime._encoders_warmed = warm
            actual = InferenceRuntime._encode_for_sampling(runtime, plan, batch)
            assert model.calls == (voice + style if warm else 2)
            for field in fields(actual):
                assert torch.equal(getattr(expected, field.name), getattr(actual, field.name)), field.name
    # The last iteration used both text and speaker. Each has an independent key.
    first = actual
    def encode():
        actual = InferenceRuntime._encode_for_sampling(runtime, plan, batch)
        expected = model.encode_conditions(batch, include_prefix=False).drop_rows(batch)
        for field in fields(actual):
            assert torch.equal(getattr(expected, field.name), getattr(actual, field.name)), field.name
        return actual

    same = encode()
    assert same.text is first.text and same.speaker is first.speaker
    batch["text_ids"] = torch.full((1, 5), 2)
    plan.text_token_key = (2,) * 5
    changed = encode()
    assert changed.text is not first.text and changed.speaker is first.speaker
    plan.reference_source = batch["ref_latent"] = torch.randn(1, 4, 4)
    replaced = encode()
    assert replaced.speaker is not first.speaker and replaced.text is changed.text
    batch["speaker_drop"] = torch.tensor([True])
    assert not encode().speaker_mask.any()
    del batch["speaker_drop"]
    assert encode().speaker_mask.all()
    runtime._lora_adapter_names["test"] = "adapter"
    assert encode().speaker is not replaced.speaker
    runtime._lora_adapter_names.clear()
    runtime._reference_wavs.max_entries = 0
    assert encode().text is not replaced.text
    print("PASS: 16 condition combinations and independent encoder cache invalidation")


if __name__ == "__main__":
    verify()
