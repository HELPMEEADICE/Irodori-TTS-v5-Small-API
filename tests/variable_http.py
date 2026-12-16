"""Use fresh processes for each version, with one worker for startup and requests."""
import hashlib
import json
from pathlib import Path
import socket
import statistics
from concurrent.futures import ThreadPoolExecutor
import sys
import time
import requests
import uvicorn
from api.config import isolate, settings

if len(sys.argv) < 3:
    sys.exit("Usage: variable_http.py TAG SOURCE_DIRECTORY [--auto-long | --over-30 | --mixed | --minute] [--simulate-8gb] [--compare JSON] [engine options]")
tag = sys.argv.pop(1)
source = Path(sys.argv.pop(1)).resolve()
baseline = None
simulate = "--simulate-8gb" in sys.argv
if simulate:
    sys.argv.remove("--simulate-8gb")
minute = "--minute" in sys.argv
over_30 = minute or "--over-30" in sys.argv
mixed = "--mixed" in sys.argv
auto_long = over_30 or "--auto-long" in sys.argv
if minute:
    sys.argv.remove("--minute")
elif mixed:
    sys.argv.remove("--mixed")
elif over_30:
    sys.argv.remove("--over-30")
elif auto_long:
    sys.argv.remove("--auto-long")
compare_keys = ("group", "index", "sha", "sample_rate")
if auto_long or mixed:
    compare_keys += ("raw_sha", "audio_s", "steps")
if mixed:
    compare_keys += ("gpu_steps", "graph_hits", "graph_captures")
if "--compare" in sys.argv:
    index = sys.argv.index("--compare")
    baseline = json.loads(Path(sys.argv[index+1]).read_text("utf8"))
    del sys.argv[index:index+2]
isolate()
cfg = settings()
import api
api.__path__.insert(0,str(source/"api"))
sys.path.insert(0,str(source))
from api.inference import Engine
from api.server import create_app
import torch
if simulate:
    # Limit real allocator requests, leaving 2 GiB for the driver and desktop.
    # Model the smaller device's free-space reports for graph admission only.
    budget = 6 << 30
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(budget / total, 0)
    real_memory = torch.cuda.mem_get_info

    def limited_memory(device=None):
        free, size = real_memory(device)
        return max(0, (8 << 30) - (size - free)), 8 << 30

    torch.cuda.mem_get_info = limited_memory
assert Path(sys.modules["irodori_tts"].__file__).resolve().parent == source/"irodori_tts"
assert Path(sys.modules["api.inference"].__file__).resolve().parent == source/"api"
rows=[]
phrases = ["おかえりなさい。今日も一日お疲れさまでした。","今日は久しぶりにみんなで練習できて、本当に楽しかったね。","明日のライブに向けて、もう少しだけ一緒に練習しませんか？","大丈夫、焦らずに、一つずつ確認していこう。","みんなの音がぴったり重なる瞬間が、私は一番好きなんだ。","今夜はゆっくり休んで、明日また元気に会おうね。"]
with socket.socket() as sock, ThreadPoolExecutor(1) as worker, ThreadPoolExecutor(1) as pool, requests.Session() as client:
    client.trust_env=False
    sock.bind(("127.0.0.1",0))
    engine=worker.submit(Engine,cfg).result()
    if simulate and engine.graphs is not None:
        engine.graphs.step_frame_limit = 320
    if auto_long or mixed:
        # Keep the last mono output alive until after HTTP timing, then hash it.
        synthesize = engine.synthesize
        raw = []
        def capture(*args, **kwargs):
            result = synthesize(*args, **kwargs)
            raw.append(result[0])
            return result
        engine.synthesize = capture
    url=f"http://127.0.0.1:{sock.getsockname()[1]}/v1/irodori/synthesize"
    server=uvicorn.Server(uvicorn.Config(create_app(engine,cfg,worker=worker),access_log=False))
    task=pool.submit(server.run,sockets=[sock])
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            if task.done() or time.monotonic() > deadline:
                raise RuntimeError("Failed to start local benchmark service")
            time.sleep(.02)
        groups = [("short",[0]*14),("vary",[16,23,18,30,15,24,19,32,21,17,27,20]),("auto",[0]*4),("after",[0]*6)]
        if minute:
            groups = [("first", [0]), ("minute", [60]*10)]
        elif mixed:
            lengths = [4.24, 16, 2, 23, 6, 18, 30, 1.32, 15, 24, 19, 32, 21, 17, 27, 20]
            groups = [("mixed", lengths), ("reverse", lengths[::-1]), ("again", lengths)]
        elif over_30:
            groups = [("first",[0]), ("auto",[0]*6), ("specified",[31,38,33,40,32,36,34,35]),
                      ("repeat",[35]*4), ("extended",[42,48,55,60])]
        elif auto_long:
            groups = [("first",[0]), ("auto",[0]*24)]
        for group, lengths in groups:
            for i,seconds in enumerate(lengths):
                p=dict(text="こんにちは！", seed=42+i)
                if mixed:
                    j = (i + len(rows) // len(lengths)) % len(phrases)
                    seq = phrases[j:] + phrases[:j]
                    p.update(text="".join(seq[:max(1, round(seconds / 5))]), seconds=seconds,
                             reference_audio=[str(Path("outputs/benchmark/声音 A.wav").resolve())])
                elif over_30:
                    j = 1 if group == "repeat" else i % len(phrases)
                    text = phrases[0] if group == "first" else "".join(phrases[j:]+phrases[:j])
                    p.update(text=text, reference_audio=[str(Path("outputs/benchmark/声音 A.wav").resolve())])
                    if seconds:
                        p["seconds"] = seconds
                elif auto_long:
                    # Each rotation occurs with each of the four sentence counts.
                    offset = (i + i//6) % 4
                    seq = phrases[i%6:] + phrases[:i%6]
                    p.update(text="".join(seq[:3+offset]) if group == "auto" else phrases[0],
                             reference_audio=[str(Path("outputs/benchmark/声音 A.wav").resolve())])
                elif group in ("vary","auto"):
                    seq=phrases[i%6:]+phrases[:i%6]
                    p.update(text="".join(seq[:(3+i if not seconds else round(seconds/5))]),reference_audio=[str(Path("outputs/benchmark/声音 A.wav").resolve())])
                    if seconds:p["seconds"]=seconds
                start=time.perf_counter()
                r=client.post(url,json=p,timeout=120)
                wall=time.perf_counter()-start
                if not r.ok: raise RuntimeError(r.text)
                row=dict(group=group,index=i,wall=wall,sha=hashlib.sha256(r.content).hexdigest(),**json.loads(r.headers["x-tts-stats"]))
                if engine.cuda:
                    row["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
                    if simulate:
                        stats = torch.cuda.memory_stats()
                        row["ooms"] = stats["num_ooms"]
                        row["alloc_retries"] = stats["num_alloc_retries"]
                        assert row["peak_reserved_mib"] <= budget >> 20 and not row["ooms"], row
                if auto_long or mixed:
                    assert len(raw) == 1
                    row["raw_sha"] = hashlib.sha256(raw.pop().tobytes()).hexdigest()
                    if over_30 and group != "first":
                        assert row["audio_s"] > 30, row["audio_s"]
                    if group == "minute":
                        assert row["audio_s"] == 60 and row["gpu_steps"] == 40, row
                if baseline is not None:
                    for key in compare_keys:
                        assert row[key] == baseline[len(rows)][key], (group, i, key)
                rows.append(row)
                print(group,i,round(wall,3),row["audio_s"],row["graph_hits"],row["reserved_mib"],flush=True)
                Path(f"outputs/variable-{tag}.json").write_text(json.dumps(rows,indent=2),"utf8")
            print(group, "median seconds", statistics.median(r["wall"] for r in rows[-len(lengths):]))
        if baseline is not None:
            assert len(rows) == len(baseline)
    finally:
        server.should_exit=True
        task.result()
