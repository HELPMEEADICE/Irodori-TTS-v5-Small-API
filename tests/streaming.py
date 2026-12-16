"""Run against an otherwise idle local instance. Uses only synthesized references."""
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from websockets.sync.client import connect

base = sys.argv[1].rstrip("/")
text = "おかえりなさい。今日も一日お疲れさまでした。"
ref = "outputs/benchmark/clone.wav"


def health():
    return requests.get(base + "/healthz", timeout=3).json()


def wait_busy(busy):
    for _ in range(300):
        state = health()
        if state["inference_busy"] == busy:
            return state["jobs_finished"]
        time.sleep(.02)
    raise AssertionError(state)


def stream(i):
    start = time.perf_counter()
    with requests.post(base + "/v1/audio/speech", stream=True, timeout=30,
                       json=dict(text=text, seed=42+i, reference_audio=ref, stream=True)) as r:
        r.raise_for_status()
        packets = []
        for line in r.iter_lines(chunk_size=None):
            pcm = base64.b64decode(json.loads(line)["output"]["audio"]["data"], validate=True)
            assert pcm and not len(pcm) % 2
            packets.append((round(time.perf_counter()-start, 4), len(pcm)/48000))
        assert len(packets) == 2
        print("parallel", i, packets)
        return pcm


def ws():
    sock = connect(base.replace("http:", "ws:") + "/api-ws/v1/realtime")
    assert event(sock) == "session.created"
    sock.send(json.dumps(dict(type="session.update", session=dict(
        continuous=True, voice="default", response_format="pcm", sample_rate=24000))))
    assert event(sock) == "session.updated"
    return sock


def event(sock):
    return json.loads(sock.recv(timeout=10))["type"]


def append(sock, value):
    sock.send(json.dumps(dict(type="input_text_buffer.append", text=value)))


with ThreadPoolExecutor(2) as pool:
    assert len(set(pool.map(stream, range(2)))) == 2
before = wait_busy(False)
with ws() as sock:
    append(sock, text * 5)
    wait_busy(True)
    sock.send('{"type":"response.cancel"}')
    assert json.loads(sock.recv(timeout=3))["response"]["status"] == "cancelled"
    assert event(sock) == "session.finished"
assert wait_busy(False) == before+1
print("WS cancel PASS")
with ws() as sock:
    append(sock, "あ"*4097)
    assert event(sock) == "error"
with ws() as sock:
    append(sock, "今日はとても楽しかったね")
    assert event(sock) == "response.audio.delta"
    sock.send('{"type":"session.finish"}')
    assert event(sock) == "response.done" and event(sock) == "session.finished"
print("WS error, idle flush PASS")
before = wait_busy(False)
with requests.get(base + "/", params=dict(text=text*5, stream_mode="n", media_type="ogg"),
                  stream=True, timeout=30) as r:
    assert next(r.iter_content(None)).startswith(b"OggS")
time.sleep(.1)
assert 1 <= wait_busy(False)-before <= 2
print("HTTP disconnect PASS")
r = requests.post(base + "/v1/audio/speech", json=dict(input=text, stream=True), timeout=30)
assert r.content.startswith(b"RIFF") and r.headers["X-TTS-Segments"] == "2"
print("WAV PASS", len(r.content))
