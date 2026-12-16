"""Test hot refresh, reference file invalidation and local format support."""
import io
import json
from pathlib import Path
import tempfile
import requests
import soundfile as sf

base = "http://127.0.0.1:9880"
session = requests.Session()
session.trust_env = False
def names():
    return {v["voice"] for v in session.get(base+"/v1/voices",timeout=5).json()["data"]}

with tempfile.TemporaryDirectory(dir="voices") as tmp:
    p = Path(tmp)
    profile = p.name
    assert profile not in names()
    target = p/"参考 A.flac"
    def change(letter):
        data, rate = sf.read(f"outputs/benchmark/声音 {letter}.wav")
        sf.write(target, data, rate)
    change("A")
    (p/"voice.json").write_text(json.dumps(dict(name=profile,reference_audio=[target.name])), "utf8")
    assert profile in names()
    def synth(hit):
        r = session.post(base+"/v1/audio/speech", json=dict(voice=profile,input="こんにちは！",seed=42),timeout=120)
        r.raise_for_status()
        assert json.loads(r.headers["x-tts-stats"])["cache_hit"]==hit
        assert sf.info(io.BytesIO(r.content)).samplerate==48000
        return r.content
    a = synth(False)
    assert a == synth(True)
    change("B")
    assert a != synth(False)
assert profile not in names()
print("PASS: preset rescan, FLAC, seed, LRU invalidation")
