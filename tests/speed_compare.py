"""Alternate two source trees on a single GPU, checking raw FP32 waveforms."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

if len(sys.argv) < 2:
    sys.exit("Usage: speed_compare.py BASELINE_DIRECTORY [engine options]")
baseline = Path(sys.argv.pop(1)).resolve(strict=True)
for package in ("api", "irodori_tts"):
    if not (baseline / package / "__init__.py").is_file():
        sys.exit(f"Missing {package} package in {baseline}")
from api.config import isolate, settings
isolate()
from api.inference import Engine

cfg = settings()
new = Engine(cfg)
# Keep both engines resident, each with its own model and graph cache.
for name in list(sys.modules):
    if name.startswith("irodori_tts.") or name in ("irodori_tts", "api.inference"):
        del sys.modules[name]
import api
api.__path__.insert(0, str(baseline / "api"))
sys.path.insert(0, str(baseline))
from api.inference import Engine as OldEngine
assert Path(sys.modules["irodori_tts"].__file__).resolve().parent == baseline / "irodori_tts"
old = OldEngine(cfg)
rows = []
ref = ["outputs/benchmark/声音 A.wav"]
for kind, count, options in [
    ("short", 10, dict(text="こんにちは！")),
    ("clone", 11, dict(reference_audio=ref, seconds=4.24)),
    ("variable", 6, dict(reference_audio=ref)),
    ("switch", 1, dict(reference_audio=["outputs/benchmark/声音 B.wav"], seconds=4.24)),
    ("sway", 1, dict(num_steps=23, t_schedule_mode="sway")),
    ("linear", 1, dict(num_steps=23)),
    ("long", 4, dict(seconds=16, reference_audio=ref)),
]:
    group = []
    for i in range(count):
        p = dict(text="おかえりなさい。今日も一日お疲れさまでした。", seed=42+i)
        p.update(options)
        if kind == "variable":
            p["text"] += "ありがとう。" * (i+1)
        pair = dict(kind=kind, index=i)
        for engine in ((old, new) if i % 2 == 0 else (new, old)):
            t = time.perf_counter()
            data, sr, stats = engine.synthesize(p, warmup=True)
            wall = time.perf_counter()-t
            sha = hashlib.sha256(data.tobytes()).hexdigest()
            pair["old" if engine is old else "new"] = dict(wall=wall, sha=sha, rate=sr, **stats)
        print(kind, i, sha[:12], *(round(pair[k]["wall"],4) for k in ("old","new")),flush=True)
        group.append(pair)
        rows.append(pair)
        Path("outputs/speed-ab.json").write_text(json.dumps(rows,indent=2),"utf8")
        for key in ("sha", "rate"):
            assert pair["old"][key] == pair["new"][key], pair
    measured = group[1:] if kind == "clone" else group
    print("median", kind, *(statistics.median(r[k]["wall"] for r in measured)
                            for k in ("old", "new")), flush=True)
