"""Optional acceptance test with the original desktop client and native decoder.
Use the client's Python ABI with -I -B and its source directory as first argument.
All reference clips are synthesized in a temporary directory under this project.
"""
import io
import time
import threading
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "cache/clientdeps"))
import requests
import soundfile as sf
from bandori_audio.tts_manager import TTSRequestWorker
from bandori_audio.tts_realtime import QwenTTSService, TTSInput
from bandori_core._pet_audio import prepare_playback, NativeOutput


def measure(worker, run, expected, source=None):
    packets, errors = [], []
    initial = requests.get(base + "/healthz", timeout=2).json()["jobs_finished"]
    output = NativeOutput() if "--play" in sys.argv else None
    start = time.perf_counter()
    def ready(seq, gen, data, fmt, lip):
        arrival = time.perf_counter() - start
        try:
            rate = 24000 if fmt == "pcm_s16le" else None
            packet = prepare_playback(data, rate)
            decoded = time.perf_counter() - start
            assert fmt == expected and packet.layout == (rate or 48000, 1)
            if output:
                if packets:
                    assert not output.is_idle(), "playback underrun"
                assert output.enqueue(packet, lip)
            duration = len(data)/48000 if rate else sf.info(io.BytesIO(data)).duration
            health = requests.get(base + "/healthz", timeout=2).json()
            busy = health["inference_busy"], health["jobs_finished"] - initial
            print(fmt, "arrival/decode/duration", *map(lambda x: round(x, 4),
                  (arrival, decoded, duration)), "busy/finished", busy, flush=True)
            if not packets:
                assert busy == (source is None, 1), busy
            packets.append((decoded, duration))
        except Exception as exc:
            errors.append(repr(exc))
        finally:
            if source:
                source.append("今日も一日お疲れさまでした。")
                source.finish()
    worker.audio_ready.connect(ready)
    worker.error.connect(errors.append)
    timer = threading.Timer(8, source.finish) if source else None
    if timer:
        timer.start()
    try:
        run()
        assert not errors and len(packets) == 2, (errors, packets)
        assert packets[1][0] < sum(packets[0])
        if output:
            while not output.is_idle():
                output.tick()
                assert time.perf_counter() - start < 30
                time.sleep(.02)
    finally:
        if timer:
            timer.cancel()
        if output:
            output.reset()


def test(base, directory):
    for i, caption in enumerate(("若い女性の明るい声", "落ち着いた低めの男性の声")):
        r = requests.post(base + "/v1/irodori/synthesize",
                          json={"text": "今日は久しぶりにみんなで練習できて、本当に楽しかったね。",
                                "voice_caption": caption, "seed": i + 6}, timeout=120)
        r.raise_for_status()
        samples, rate = sf.read(io.BytesIO(r.content))
        character = f"测试 角色{i}"
        path = directory / (character + ".mp3")
        sf.write(path, samples, rate)
        config = dict(tts_language="Japanese", tts_translate_to_selected_language=False,
                      tts_api_url=base + "/", tts_streaming=True, tts_speed_rate=1.1)
        worker = TTSRequestWorker(i, 0, "おかえりなさい。今日も一日お疲れさまでした。", character, config)
        worker._reference_dir = lambda: directory
        assert worker._reference_audio_path() == str(path)
        measure(worker, worker.run, "ogg")
    text = "おかえりなさい。今日も一日お疲れさまでした。"
    worker = TTSRequestWorker(3, 0, text, "example", config)
    service = QwenTTSService(base + "/", "qwen3-tts-1.7b", "example", False)
    with requests.Session() as session:
        measure(worker, lambda: worker._run_qwen_http(session, service, text, "Japanese"), "pcm_s16le")


if __name__ == "__main__":
    base = sys.argv[2].rstrip("/")
    if "--ws" in sys.argv:
        source = TTSInput()
        config = dict(tts_language="Japanese", tts_translate_to_selected_language=False,
                      tts_api_url=base + "/", tts_streaming=True)
        worker = TTSRequestWorker(0, 0, source, "default", config)
        if "--cancel" in sys.argv:
            def state():
                return requests.get(base + "/healthz", timeout=2).json()
            initial = state()["jobs_finished"]
            source.append("おかえりなさい。今日も一日お疲れさまでした。" * 6)
            thread = threading.Thread(target=worker.run, daemon=True)
            thread.start()
            deadline = time.monotonic() + 10
            while not state()["inference_busy"]:
                assert time.monotonic() < deadline
                time.sleep(.01)
            worker.cancel()
            thread.join(3)
            assert not thread.is_alive() and not worker._audio_emitted
            while state()["pending"]:
                assert time.monotonic() < deadline
                time.sleep(.02)
            assert state()["jobs_finished"] == initial + 1
            print("Original worker.cancel PASS")
            sys.exit(0)
        source.append("おかえり")
        source.append("なさい。")
        measure(worker, worker.run, "pcm_s16le", source)
    else:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "cache") as tmp:
            test(base, Path(tmp))
