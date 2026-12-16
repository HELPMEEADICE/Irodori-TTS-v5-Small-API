"""Run against a warmed local server. No external audio needed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import requests
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:9880")
    parser.add_argument("--output", default="outputs/benchmark")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    folder = Path(__file__).resolve().parents[1] / args.output
    folder.mkdir(exist_ok=True,parents=True)
    rows = []
    session = requests.Session()
    session.trust_env = False
    info = session.get(base+"/healthz",timeout=10).json()["info"]
    print(info)
    greeting = "おかえりなさい。今日も一日お疲れさまでした。"
    practice = "今日は久しぶりにみんなで練習できて、本当に楽しかったね。"
    tomorrow = "明日のライブに向けて、もう少しだけ一緒に練習しませんか？"

    def run(name, text=greeting, **kwargs):
        payload = dict(text=text, seed=42, **kwargs)
        with requests.Session() as client:
            client.trust_env = False
            start = time.perf_counter()
            r = client.post(base+"/v1/irodori/synthesize", json=payload, timeout=240)
            elapsed = time.perf_counter()-start
        if not r.ok:
            raise RuntimeError(r.text)
        audio, rate = sf.read(io.BytesIO(r.content))
        assert rate == info["sample_rate"] and audio.ndim==1 and np.isfinite(audio).all()
        rms = float(np.sqrt(np.mean(audio**2)))
        assert rms > .0001
        stats = json.loads(r.headers["x-tts-stats"])
        seconds = len(audio)/rate
        rows.append(dict(case=name, api_s=elapsed, rtf=elapsed/seconds, realtime=seconds/elapsed,
                         sha256=hashlib.sha256(r.content).hexdigest(), rms=rms, **stats))
        print(name, round(elapsed,3), round(seconds,3), stats["cache_hit"], flush=True)
        path = folder/(name+".wav")
        path.write_bytes(r.content)
        return str(path)

    run("short","こんにちは！")
    a = run("声音 A", practice, voice_caption="明るく澄んだ若い女性の声")
    b = run("声音 B", tomorrow, voice_caption="落ち着いた低めの声の男性")
    run("clone",reference_audio=[a])
    run("repeat",reference_audio=[a])
    assert rows[-1]["cache_hit"]
    run("switch",reference_audio=[b])
    run("back",reference_audio=[a])
    run("multi",tomorrow,reference_audio=[a,str(folder/"clone.wav")])
    run("emotion","[cheerful and animated]おかえりなさい！ずっと待ってたよ！",
        reference_audio=[a],style_caption="明るく元気で、嬉しそうに話す")
    run("continuation",tomorrow,original_text=practice,continuation_wav=a,reference_audio=[a])
    run("control",seconds=4.0,cfg_scale_text=3.5,num_steps=40)
    run("long",greeting+practice+tomorrow+"大丈夫、焦らずに、一つずつ確認していこう。"+
        "みんなの音がぴったり重なる瞬間が、私は一番好きなんだ。今夜はゆっくり休んで、明日また元気に会おうね。",
        reference_audio=[a])
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda i: run(f"parallel{i}",reference_audio=[a]),range(3)))
    output = folder/"results.json"
    output.write_text(json.dumps(dict(info=info, results=rows),ensure_ascii=False,indent=2),"utf8")
    print(output)


if __name__ == "__main__":
    main()
