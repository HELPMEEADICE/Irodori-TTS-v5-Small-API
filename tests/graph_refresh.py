"""Check voice and text changes without changing the captured tensor shapes."""
from pathlib import Path
import hashlib
import json
import requests
import soundfile as sf
import sys
import tempfile

base = sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:9880"
s = requests.Session()
s.trust_env = False
folder = Path("outputs/benchmark")
a = folder/"声音 A.wav"
b = folder/"声音 B.wav"

def synth(ref, text="おかえりなさい。今日も一日お疲れさまでした。", **kwargs):
    r=s.post(base+"/v1/irodori/synthesize", json=dict(text=text,reference_audio=[str(ref.resolve())],
             seed=42,seconds=4.24,**kwargs),timeout=120)
    r.raise_for_status()
    stats=json.loads(r.headers["x-tts-stats"])
    sha=hashlib.sha256(r.content).hexdigest()
    print(sha,stats["graph_hits"],stats["graph_captures"],flush=True)
    return sha,stats["graph_hits"]

with tempfile.TemporaryDirectory(dir="cache") as temp:
    tmp = Path(temp)/"second.wav"
    samples, rate = sf.read(b)
    sf.write(tmp,samples[:sf.info(a).frames],rate)
    initial,_ = synth(a)
    changed,hits = synth(tmp)
    assert changed != initial and hits==2
    restored,hits = synth(a)
    assert restored==initial and hits==2
    assert restored==hashlib.sha256((folder/"clone.wav").read_bytes()).hexdigest()
    for kwargs in [dict(speaker_kv_scale=1.0),dict(context_kv_cache=False),dict(cfg_guidance_mode="alternating")]:
        result,hits=synth(a,**kwargs)
        assert hits==0
        if "cfg_guidance_mode" not in kwargs:
            assert result==initial
print("PASS")
