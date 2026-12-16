"""Alternate the original and fused decoder on the same device and latent."""
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from api.config import isolate, settings
from irodori_tts.codec import DACVAECodec
from irodori_tts.cuda_decoder import enable_fused_decoder


@torch.inference_mode()
def verify():
    isolate()
    torch.set_num_threads(8)
    path = Path(settings()["model"]["codec_path"]) / "weights.pth"
    codec = DACVAECodec.load(str(path), device="cuda")
    decoder = codec.model.decoder
    original = {m: m.forward for m in decoder.model.modules()}
    assert enable_fused_decoder(decoder), "Fused decoder unavailable"
    changed = [(m, (fn, m.forward)) for m, fn in original.items() if m.forward != fn]
    assert changed
    rng = torch.Generator(device="cuda").manual_seed(42)
    for frames in (33, 397, 600, 852):
        times = [[], []]
        for i in range(10):
            latent = torch.randn((1, frames, codec.latent_dim), device="cuda", generator=rng)
            results = []
            for mode in (i % 2, 1 - i % 2):
                for module, forwards in changed:
                    module.forward = forwards[mode]
                torch.cuda.synchronize()
                start = perf_counter()
                audio = codec.decode_latent(latent)
                torch.cuda.synchronize()
                if i >= 2:
                    times[mode].append((perf_counter() - start) * 1000)
                results.append(audio)
            assert torch.equal(results[0].view(torch.int32), results[1].view(torch.int32)), (frames, i)
        print(frames, "frames PASS, median ms (original, fused):",
              *(round(median(group), 2) for group in times), flush=True)


if __name__ == "__main__":
    verify()
