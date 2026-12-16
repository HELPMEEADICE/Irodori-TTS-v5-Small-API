"""Exercise queue timeout/full and recovery without a GPU. Blocks the first job."""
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
    entered = threading.Event()
    release = threading.Event()

    def synthesize(self, params):
        self.entered.set()
        assert self.release.wait(5)
        return np.zeros(2400), 24000, {}


if __name__ == "__main__":
    engine = Blocker()
    app = create_app(engine, {"server": {"max_queue_size": 1, "queue_timeout": .5}})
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
            print("PASS: overload 429, wait timeout 504, original and recovered requests 200")
        finally:
            engine.release.set()
            server.should_exit = True
            task.result(timeout=5)
