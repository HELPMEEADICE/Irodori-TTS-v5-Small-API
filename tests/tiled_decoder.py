"""Check every FP32 sample, including seams, using the real compact decoder."""
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from api.config import isolate, settings
from irodori_tts.codec import DACVAECodec
from irodori_tts.cuda_decoder import enable_fused_decoder, enable_tiled_decoder


@torch.inference_mode()
def verify():
    isolate()
    torch.set_num_threads(8)
    path = Path(settings()["model"]["codec_path"]) / "weights.pth"
    codec = DACVAECodec.load(str(path), device="cuda")
    decoder = codec.model.decoder
    assert enable_fused_decoder(decoder)
    original = decoder.forward
    with patch.object(decoder.model[20], "stride", (3,)):
        assert not enable_tiled_decoder(decoder)
        assert decoder.forward == original
    state = torch.cuda.get_rng_state()
    with patch("irodori_tts.cuda_decoder._decode_tiles", return_value=torch.zeros(1, device="cuda")):
        assert not enable_tiled_decoder(decoder)
        assert decoder.forward == original
    assert enable_tiled_decoder(decoder)
    assert torch.equal(state, torch.cuda.get_rng_state())
    forwards = (original, decoder.forward)
    rng = torch.Generator(device="cuda").manual_seed(42)
    for frames in (33, 384, 385, 448, 449, 600, 831, 1025, 1200, 1499, 1525, 1536, 1500):
        torch.cuda.empty_cache()
        times = [[], []]
        peaks = [[], []]
        for i in range(10 if frames == 1500 else 1):
            latent = torch.randn((1, frames, codec.latent_dim), device="cuda", generator=rng)
            outputs = []
            for mode in (i % 2, 1 - i % 2):
                decoder.forward = forwards[mode]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                start = perf_counter()
                audio = codec.decode_latent(latent)
                torch.cuda.synchronize()
                times[mode].append((perf_counter() - start) * 1000)
                peaks[mode].append((torch.cuda.max_memory_allocated() - before) / 2**20)
                assert audio.shape == (1, 1, 1920 * frames)
                outputs.append(audio.view(torch.int32))
            assert torch.equal(*outputs), (frames, i)
        print(frames, "frames PASS, peak MiB (full, tiled):",
              *(round(max(group)) for group in peaks), flush=True)
        if frames == 1500:
            assert max(peaks[1]) < min(peaks[0]) / 2
            print("Median ms after warmup:", *(round(median(group[2:]), 2) for group in times))


if __name__ == "__main__":
    verify()
