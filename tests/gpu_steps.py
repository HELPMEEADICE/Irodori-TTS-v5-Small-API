"""Alternate exact velocity-only / full-step CUDA graphs on one loaded engine."""
from api.config import isolate, settings
isolate()
from api.inference import Engine
import hashlib
import json
import statistics
import time
from pathlib import Path

cfg = settings()
engine = Engine(cfg)
assert engine.graphs is not None
rows=[]
for i in range(10):
    for mode in ([False,True] if i%2==0 else [True,False]):
        engine.graphs.full_steps=mode
        prompt=dict(text="おかえりなさい。今日も一日お疲れさまでした。",
                    reference_audio=["outputs/benchmark/声音 A.wav"], seed=42+i, seconds=4.24)
        start=time.thread_time()
        audio,rate,stats=engine.synthesize(prompt)
        cpu=time.thread_time()-start
        digest=hashlib.sha256(audio.tobytes()).hexdigest()
        if rows and rows[-1]['seed']==prompt['seed']:
            assert digest==rows[-1]['sha']
        rows.append(dict(full=mode,sha=digest,thread_s=cpu,**stats))
        print(i,mode,round(cpu,4),round(stats["total_s"],4),stats["graph_hits"],stats.get("gpu_steps"), flush=True)
Path("outputs/gpu-ab.json").write_text(json.dumps(rows,indent=2),"utf8")
for mode in [False,True]:
    measured=[r for r in rows[2:] if r['full']==mode]
    for key in ['thread_s','total_s','sample_rf_s','dispatch_ms']:
        print(mode,key,statistics.median(r[key] for r in measured))
