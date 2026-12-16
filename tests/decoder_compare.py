"""Compare original, fused and compact fused decoders on identical latents."""
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from api.config import isolate, settings
from irodori_tts.codec import DACVAECodec, _compact_decoder
from irodori_tts.cuda_decoder import enable_fused_decoder


@torch.inference_mode()
def verify():
    isolate()
    torch.set_num_threads(8)
    path = Path(settings()["model"]["codec_path"]) / "weights.pth"
    with patch("irodori_tts.codec._compact_decoder"):
        codec = DACVAECodec.load(str(path), device="cuda")
    compact = DACVAECodec.load(str(path), device="cuda")
    decoder = codec.model.decoder
    # An unsupported last stage must leave the entire decoder intact.
    modules = list(decoder.modules())
    with patch.object(decoder.model[-1], "_chunk_size", 3):
        _compact_decoder(decoder)
    assert list(decoder.modules()) == modules

    def weight_bytes(module):
        return sum(p.nbytes for p in module.parameters())

    saved = weight_bytes(decoder) - weight_bytes(compact.model.decoder)
    assert saved > 0, "Unexpected DACVAE layout"
    print("Decoder weights saved (MiB)", round(saved / 2**20, 2))
    original = {m: m.forward for m in decoder.model.modules()}
    assert enable_fused_decoder(decoder), "Fused decoder unavailable"
    assert enable_fused_decoder(compact.model.decoder)
    changed = [(m, (fn, m.forward)) for m, fn in original.items() if m.forward != fn]
    assert changed
    rng = torch.Generator(device="cuda").manual_seed(42)
    for frames in (33, 397, 600, 852):
        times = [[], [], []]
        peaks = [[], [], []]
        for i in range(10):
            latent = torch.randn((1, frames, codec.latent_dim), device="cuda", generator=rng)
            results = []
            for mode in ((0, 1, 2) if i % 2 == 0 else (2, 1, 0)):
                active = compact if mode == 2 else codec
                if mode != 2:
                    for module, forwards in changed:
                        module.forward = forwards[mode]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                start = perf_counter()
                audio = active.decode_latent(latent)
                torch.cuda.synchronize()
                if i >= 2:
                    times[mode].append((perf_counter() - start) * 1000)
                    peaks[mode].append((torch.cuda.max_memory_allocated() - before) / 2**20)
                results.append(audio)
            for other in results[1:]:
                assert torch.equal(results[0].view(torch.int32), other.view(torch.int32)), (frames, i)
        print(frames, "frames PASS, median ms (original, fused, compact):",
              *(round(median(group), 2) for group in times), "peak MiB:",
              *(round(max(group)) for group in peaks), flush=True)


if __name__ == "__main__":
    verify()
