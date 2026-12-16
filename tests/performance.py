"""Measure real HTTP latency on fixed and changing inputs, including graph reuse."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:9880")
parser.add_argument("--out", default="outputs/performance.json")
args = parser.parse_args()
s = requests.Session()
s.trust_env = False
rows = []
ref = "outputs/benchmark/声音 A.wav"
if not Path(ref).is_file():
    raise SystemExit("Run benchmark.bat first.")

def measure(group, text, **kwargs):
    start = time.perf_counter()
    r = s.post(args.url+"/v1/irodori/synthesize", json=dict(text=text, **kwargs), timeout=120)
    elapsed = time.perf_counter()-start
    r.raise_for_status()
    row = dict(group=group, elapsed=elapsed, sha=hashlib.sha256(r.content).hexdigest(),
               **json.loads(r.headers["x-tts-stats"]))
    assert row["performance_cores"] in (True, False) and row["steps"]==40
    rows.append(row)
    print(group, round(elapsed,3), row["graph_hits"], row["graph_captures"],row["allocated_mib"],flush=True)
    return row["sha"]


text = "おかえりなさい。今日も一日お疲れさまでした。"
for i in range(11):
    measure("first" if not i else "repeat",text,seed=42+i,reference_audio=[ref],seconds=4.24)
assert len({r["sha"] for r in rows})==11
for i, sentence in enumerate(["明日も一緒に歌おうね。","そろそろ出かけようか。","窓を開けたら、春の風が吹いてきたよ。",
    "大丈夫だよ、心配しないで。","次の曲も楽しみだね。","おやすみなさい。","おはよう！よく眠れた？","今日はとても楽しかったね。"]):
    measure("dialogue",sentence,seed=101+i,reference_audio=[ref])
for group in ["repeat","dialogue"]:
    print(group,"median",median(r["elapsed"] for r in rows if r["group"]==group))
Path(args.out).write_text(json.dumps(rows,indent=2),"utf8")
