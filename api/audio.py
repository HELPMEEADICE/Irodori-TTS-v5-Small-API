"""Mono output encoders. All conversions happen after each synthesis unit."""
import io
import struct
import sys
from fractions import Fraction

import numpy as np
import soundfile as sf

MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac",
        "ogg": "audio/ogg", "pcm": "audio/pcm"}

# Restrict the conversion to the tested libsndfile build. Other platforms
# and versions may use different rounding for float -> PCM16.
_WAV = struct.Struct("<4sI8sIHHIIHH4sI")


def _pcm16(data, rate, wav):
    offset = _WAV.size // 2 if wav else 0
    output = np.empty(data.size + offset, dtype="<i2")
    if wav:
        size = data.size * 2
        _WAV.pack_into(output, 0, b"RIFF", 36 + size, b"WAVEfmt ", 16, 1, 1,
                       rate, rate * 2, 2, 16, b"data", size)
    # libsndfile rounds to signed 32-bit first, then takes the upper word.
    # Direct PCM16 rounding changes quiet samples near zero. Clip at the
    # greatest float32 below one to keep the signed conversion in range.
    block = 65536
    scaled = np.empty(block, dtype=np.float32)
    words = np.empty(block, dtype="<i4")
    ceiling = np.float32(1 - 2**-24)
    for start in range(0, data.size, block):
        chunk = data[start:start + block]
        values = scaled[:chunk.size]
        np.clip(chunk, -1., ceiling, out=values)
        values *= 2147483648.
        np.rint(values, out=values)
        words[:chunk.size] = values
        output[offset + start:offset + start + block] = words[:chunk.size].view("<i2")[1::2]
    return output.tobytes()


def _compatible_pcm():
    if sys.platform != "win32" or getattr(sf, "__libsndfile_version__", None) != "1.2.2":
        return False
    # Different builds can share a version number but differ in clipping or rounding.
    probe = np.array([-2, -1, -.7, -2**-31, -2**-32, 0, 2**-32, .3, 1, 2], dtype=np.float32)
    try:
        for wav in (True, False):
            buf = io.BytesIO()
            sf.write(buf, probe, 48000, format="WAV" if wav else "RAW", subtype="PCM_16")
            if buf.getvalue() != _pcm16(probe, 48000, wav):
                return False
    except (ValueError, RuntimeError, OSError):
        return False
    return True


_FAST_PCM = _compatible_pcm()


def tempo(samples, rate, speed):
    import av
    graph = av.filter.Graph()
    source = graph.add_abuffer(sample_rate=rate, format="flt", layout="mono",
                               time_base=Fraction(1, rate))
    # atempo skips samples above 2x. Cascade two filters for extreme speeds.
    values = [speed] if 0.5 <= speed <= 2 else [speed ** .5] * 2
    graph.link_nodes(source, *(graph.add("atempo", str(v)) for v in values),
                     graph.add("abuffersink"))
    graph.configure()
    frame = av.AudioFrame.from_ndarray(samples[None, :], format="flt", layout="mono")
    frame.sample_rate = rate
    frame.pts = 0
    frame.time_base = Fraction(1, rate)
    graph.push(frame)
    graph.push(None)
    parts = []
    while True:
        try:
            parts.append(graph.pull().to_ndarray().reshape(-1))
        except av.error.EOFError:
            break
    if not parts:
        raise ValueError("Audio too short for tempo conversion")
    return np.concatenate(parts)


def encode(audio, rate, fmt, speed):
    data = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
    if not data.size or not np.isfinite(data).all():
        raise RuntimeError("Model returned empty or invalid audio")
    if speed != 1:
        data = tempo(data, rate, speed)
    elif (_FAST_PCM and fmt in ("wav", "pcm") and 65536 <= data.size < 2**30
          and rate == 48000):
        return _pcm16(data, rate, fmt == "wav"), len(data) / rate
    buf = io.BytesIO()
    if fmt == "pcm":
        sf.write(buf, data, rate, format="RAW", subtype="PCM_16", endian="LITTLE")
    else:
        sf.write(buf, data, rate, format=fmt.upper(),
                 subtype={"wav": "PCM_16", "ogg": "VORBIS"}.get(fmt))
    return buf.getvalue(), len(data) / rate
