"""Mono output encoders. All conversions happen after each synthesis unit."""
import io
from fractions import Fraction

import numpy as np
import soundfile as sf

MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac",
        "ogg": "audio/ogg", "pcm": "audio/pcm"}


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
    buf = io.BytesIO()
    if fmt == "pcm":
        sf.write(buf, data, rate, format="RAW", subtype="PCM_16", endian="LITTLE")
    else:
        sf.write(buf, data, rate, format=fmt.upper(),
                 subtype={"wav": "PCM_16", "ogg": "VORBIS"}.get(fmt))
    return buf.getvalue(), len(data) / rate
