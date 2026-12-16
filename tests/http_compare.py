"""Measure one HTTP service at a time to avoid oversubscribing GPU memory."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:9880")
    parser.add_argument("--output", default="outputs/long-latency.json", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    old = json.loads(args.compare.read_text("utf8")) if args.compare else None
    rows = []
    folder = Path("outputs/benchmark").resolve()
    ref = [str(folder/"声音 A.wav")]
    text = "おかえりなさい。今日も一日お疲れさまでした。"
    with requests.Session() as client:
        client.trust_env = False
        for kind, count, opts in [
            ("short", 2, dict(text="こんにちは！")),
            ("clone", 3, dict(reference_audio=ref)),
            ("switch", 1, dict(reference_audio=[str(folder/"声音 B.wav")])),
            ("multi", 1, dict(reference_audio=ref+[str(folder/"clone.wav")])),
            ("16s", 7, dict(text=text*4, seconds=16, reference_audio=ref)),
            ("33s", 7, dict(text=text*8, seconds=33.24, reference_audio=ref)),
            ("variable", 4, dict(text=text*5, reference_audio=ref)),
        ]:
            group = []
            for i in range(count):
                p = {"text": text, "seed": 42+i, **opts}
                if kind == "variable":
                    p["seconds"] = 17+i
                start = time.perf_counter()
                r = client.post(args.url.rstrip("/")+"/v1/irodori/synthesize", json=p, timeout=120)
                elapsed = time.perf_counter()-start
                r.raise_for_status()
                row = dict(kind=kind, index=i, api_s=elapsed, sha=hashlib.sha256(r.content).hexdigest(),
                           **json.loads(r.headers["x-tts-stats"]))
                print(kind, i, round(elapsed,3), row["graph_hits"], row["reserved_mib"], flush=True)
                if old:
                    for key in ("kind","index","sha"):
                        assert old[len(rows)][key] == row[key], (kind,i,key)
                rows.append(row)
                group.append(row)
                args.output.write_text(json.dumps(rows,indent=2),"utf8")
            measured = group[1:] if kind in ("16s","33s") else group
            print("median",kind,median(r["api_s"] for r in measured),flush=True)
    if old:
        assert len(rows)==len(old)

if __name__ == "__main__":
    main()
