"""Compare GPU step scheduling against the uncached eager reference path."""
import hashlib
import sys
import requests
import json

base = sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:9880"
session=requests.Session()
session.trust_env=False
for options in [dict(num_steps=40, t_schedule_mode="sway", sway_coeff=-0.7),
                dict(num_steps=40, t_schedule_mode="linear"),
                dict(num_steps=40, t_schedule_mode="sway", sway_coeff=-0.7),
                dict(num_steps=23, t_schedule_mode="sway", cfg_scale_text=2.9),
                dict(num_steps=23, t_schedule_mode="linear", cfg_scale_text=2.9),
                dict(num_steps=23, cfg_scale_text=4.5, cfg_min_t=0.2),
                dict(num_steps=12, cfg_scale_text=0.0),
                dict(num_steps=11)]:
    results=[]
    for cached in (True,False):
        r=session.post(base+"/v1/irodori/synthesize",timeout=120,json=dict(
            text="今日はとても楽しかったね。",seconds=3.12,seed=123,
            context_kv_cache=cached,**options))
        r.raise_for_status()
        stats=json.loads(r.headers["x-tts-stats"])
        assert stats["gpu_steps"]==(options["num_steps"] if cached and options["num_steps"]>=12 else 0)
        results.append(hashlib.sha256(r.content).hexdigest())
    print(options,results,flush=True)
    assert results[0]==results[1]
print("PASS")
