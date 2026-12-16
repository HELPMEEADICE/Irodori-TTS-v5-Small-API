"""End-to-end HTTP test. Requires a running, warmed server with default settings."""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import requests
import soundfile as sf


def check(base):
    session = requests.Session()
    session.trust_env = False

    def call(method, path, expected=200, **kwargs):
        result = session.request(method, base + path, timeout=120, **kwargs)
        print(method, path, result.status_code, result.headers["content-type"], len(result.content), flush=True)
        assert result.status_code == expected, result.text[:500]
        return result

    def decode(response, fmt="wav"):
        mime = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac",
                "ogg": "audio/ogg", "pcm": "audio/pcm"}
        assert response.headers["content-type"] == mime[fmt]
        if fmt == "pcm":
            data = np.frombuffer(response.content, dtype="<i2")
            rate = int(response.headers["x-sample-rate"])
        else:
            data, rate = sf.read(io.BytesIO(response.content), dtype="float32")
        assert data.ndim == 1 and data.size > 0 and np.isfinite(data).all() and np.abs(data).max() > .001
        if "x-tts-stats" in response.headers:
            stats = json.loads(response.headers["x-tts-stats"])
            assert stats["sample_rate"] == rate
        return data, rate

    assert call("GET", "/healthz").json()["default_voice"] is None
    assert call("GET", "/v1/voices").json()["data"]
    assert isinstance(call("GET", "/lora/list").json()["loras"], dict)
    call("POST", "/lora/unload", 501)
    call("GET", "/lora/switch", 501, params={"lora_id": "qwen-not-available"})
    call("POST", "/control", 400, json={"command": "unknown"})
    call("POST", "/", 400, json={"text": ""})
    call("POST", "/", 400, json={"text": "こんにちは", "refer_wav_path": "missing.wav"})
    call("GET", "/v1/audio/missing", 404)
    speech = "/v1/audio/speech"
    qwen = dict(model="qwen3-tts-1.7b", voice="default", language_type="Japanese", text="こんにちは！")
    call("POST", speech, json=dict(qwen, stream=True))
    call("POST", speech, 400, json=dict(qwen, model="invalid"))
    audio_id = call("POST", speech, json=dict(qwen, stream=False)).json()["output"]["audio"]["id"]
    _, rate = decode(call("GET", "/v1/audio/" + audio_id))
    assert rate == 24000
    for fmt in ("wav", "pcm", "flac", "ogg", "mp3"):
        req = dict(model="irodori-tts-v5-small", voice="example", input="今日も一日お疲れさまでした。",
                   response_format=fmt, speed=1.15, seed=42)
        samples, rate = decode(call("POST", speech, json=req), fmt)

    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "cache") as tmp:
        ref = Path(tmp) / "参考 音频.mp3"
        sf.write(ref, samples, rate)
        params = dict(refer_wav_path=str(ref), text="明日のライブに向けて、もう少しだけ一緒に練習しませんか？",
                      text_language="Japanese", cut_punc="", temperature=0.9, speed_factor=1.05)
        call("POST", "/", json=dict(params, media_type="ogg", stream_mode="normal",
                                           stream_format="framed", chunk_size=8))
        decode(call("POST", "/", json=dict(params, media_type="wav", stream_mode="close")))
        decode(call("GET", "/", params=dict(params, streaming_mode=0, seed=42)))
        decode(call("POST", "/", data=dict(text="こんにちは！", ref_audio_path=str(ref))))
        call("GET", "/change_refer", params=dict(refer_wav_path=str(ref)))
        try:
            decode(call("POST", "/", json={"text": "おかえりなさい。"}))
        finally:
            call("POST", "/change_refer", json={"reset": True})
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:9880")
    check(parser.parse_args().url.rstrip("/"))
