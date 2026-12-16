"""Compare the fast mono conversion against the installed libsndfile."""
import io

import numpy as np
import soundfile as sf

from api.audio import encode, _FAST_PCM


def verify():
    rng = np.random.default_rng(42)
    edges = np.arange(-32768, 32769, dtype=np.float32) / 32768.
    bits = rng.integers(0, 2**32, 1_600_000, dtype=np.uint32).view(np.float32)
    cases = [
        np.concatenate([edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)]),
        np.arange(-65536, 65537, dtype=np.float32) * 2**-32,
        bits[np.isfinite(bits)],
        *(rng.standard_normal(n, dtype=np.float32) for n in (65535, 65536, 65537, 1635840)),
    ]
    for data in cases:
        for fmt in ("wav", "pcm"):
            reference = io.BytesIO()
            if fmt == "wav":
                sf.write(reference, data, 48000, format="WAV", subtype="PCM_16")
            else:
                sf.write(reference, data, 48000, format="RAW", subtype="PCM_16", endian="LITTLE")
            payload, seconds = encode(data, 48000, fmt, 1.)
            assert payload == reference.getvalue(), (fmt, data.size)
            assert seconds == len(data) / 48000
    print("PCM16 and WAV PASS, fast path enabled:", _FAST_PCM)


if __name__ == "__main__":
    verify()
