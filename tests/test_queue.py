"""Exercise queue timeout/full and recovery without a GPU. Blocks the first job."""
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
import uvicorn
from api.server import create_app


class Blocker:
    info = {}

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.thread = threading.get_ident()
        self.calls = []

    def synthesize(self, params):
        self.calls.append(threading.get_ident())
        self.entered.set()
        assert self.release.wait(5)
        stats = dict(steps=40, gpu_steps=40, graph_hits=2, dispatch_ms=1, total_s=.1, peak_mib=10)
        if params["text"] == "first":
            stats.update(prepare_reference_s=.01, peak_mib=20)
        return np.zeros(2400), 24000, stats


def exercise(worker=None):
    engine = worker.submit(Blocker).result() if worker else Blocker()
    app = create_app(engine, {"server": {"max_queue_size": 1, "queue_timeout": .5}}, worker=worker)
    server = uvicorn.Server(uvicorn.Config(app, access_log=False))
    with socket.socket() as sock, ThreadPoolExecutor(max_workers=3) as pool:
        sock.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        task = pool.submit(server.run, sockets=[sock])
        try:
            start = time.monotonic()
            while not server.started:
                assert time.monotonic() - start < 4 and not task.done()
                time.sleep(.01)

            def send():
                return requests.post(base, json={"text": "テスト"}, timeout=6).status_code

            running = pool.submit(send)
            assert engine.entered.wait(3)
            queued = pool.submit(send)
            while requests.get(base + "healthz", timeout=1).json()["pending"] != 2:
                assert not queued.done()
                time.sleep(.005)
            assert send() == 429
            assert queued.result() == 504
            engine.release.set()
            assert running.result() == 200
            assert send() == 200
            response = requests.post(base, json={"text": "first\nsecond"}, timeout=6)
            response.raise_for_status()
            stats = json.loads(response.headers["x-tts-stats"])
            assert stats["segments"] == 2 and stats["total_s"] == .2
            assert stats["prepare_reference_s"] == .01 and stats["peak_mib"] == 20
            assert stats["steps"] == 40 and stats["gpu_steps"] == 80
            assert stats["graph_hits"] == 4 and stats["dispatch_ms"] == 2
            assert stats["worker_wait_s"] >= 0 and stats["worker_s"] >= stats["encoding_s"]
            if worker:
                assert engine.calls == [engine.thread] * 4
            print("PASS: overload 429, wait timeout 504, original and recovered requests 200")
        finally:
            engine.release.set()
            server.should_exit = True
            task.result(timeout=5)


if __name__ == "__main__":
    exercise()
    with ThreadPoolExecutor(max_workers=1) as worker:
        exercise(worker)
