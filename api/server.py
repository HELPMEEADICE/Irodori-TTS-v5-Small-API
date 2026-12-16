"""HTTP compatibility service. A single FIFO lock serializes inference."""
import asyncio
import json
import logging
import math
import secrets
import time
from collections import OrderedDict
from ipaddress import ip_address

import numpy as np
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from .streaming import CAPS, http_stream, realtime
from .emotion import FIELDS as EMOTION_FIELDS
from .audio import MIME, encode
from .compatibility import MODEL, MODELS, Voices, prepare, references


class Problem(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


async def parameters(request):
    params = dict(request.query_params)
    if request.method == "POST" and await request.body():
        if request.headers.get("content-type", "").split(";")[0] in (
                "application/x-www-form-urlencoded", "multipart/form-data"):
            data = await request.form()
            params.update(data)
            if len(data.getlist("reference_audio")) > 1:
                params["reference_audio"] = data.getlist("reference_audio")
        else:
            obj = await request.json()
            if not isinstance(obj, dict):
                raise ValueError("Expected JSON object")
            params.update(obj)
    return params


def create_app(engine, config, *, worker=None):
    server = config["server"]
    profiles = Voices(config.get("voices", {}))
    advertise = config.get("compatibility", {}).get("advertise_default_voice", False)
    files = OrderedDict()
    lock = asyncio.Lock()
    pending = completed = 0
    app = FastAPI(title="Irodori TTS v5 Small")

    async def serial(options):
        nonlocal pending
        if pending >= int(server.get("max_queue_size", 16)) + 1:
            raise Problem(429, "Inference queue full")
        pending += 1
        start = time.perf_counter()
        try:
            try:
                await asyncio.wait_for(lock.acquire(), float(server.get("queue_timeout", 110)))
            except asyncio.TimeoutError:
                raise Problem(504, "Inference queue timeout")
        except BaseException:
            pending -= 1
            raise

        # Cancelling an HTTP/WS coroutine cannot interrupt a running CUDA graph.
        # Keep ownership until the actual worker exits, even on disconnect.
        def release(task):
            nonlocal pending, completed
            completed += 1
            pending -= 1
            lock.release()
            if not task.cancelled():
                task.exception()

        submitted = time.perf_counter()
        wait = submitted - start
        try:
            if worker is None:
                task = asyncio.create_task(run_in_threadpool(generate, options, submitted))
            else:
                task = asyncio.get_running_loop().run_in_executor(worker, generate, options, submitted)
        except BaseException:
            pending -= 1
            lock.release()
            raise
        task.add_done_callback(release)
        return await asyncio.shield(task), wait

    @app.get("/healthz")
    async def health():
        return {"model": MODEL, "default_voice": profiles.default if advertise else None,
                "capabilities": CAPS, "info": engine.info,
                "pending": pending, "inference_busy": lock.locked(), "jobs_finished": completed}

    @app.get("/v1/voices")
    async def voices():
        return {"data": [{"voice": name, "speaker_name": name, "supported_models": MODELS}
                         for name in profiles.profiles()]}

    @app.get("/v1/audio/{audio_id}")
    async def get_audio(audio_id: str):
        entry = files.get(audio_id)
        if entry is None or time.perf_counter() - entry[0] > 300:
            files.pop(audio_id, None)
            return JSONResponse({"detail": "Audio unavailable"}, 404)
        return Response(entry[1], media_type="audio/wav")

    @app.get("/lora/list")
    async def adapters():
        return {"active_lora_id": None, "active_speaker": None, "loras": {}}

    def generate(options, submitted):
        entered = time.perf_counter()
        opts, chunks, fmt, speed, legacy = options
        results = []
        for index, text in enumerate(chunks, 1):
            result = engine.synthesize({**opts, "text": text})
            results.append(result)
            if len(chunks) > 1:
                samples, rate, _ = result
                label = "变速前时长" if speed != 1 else "音频时长"
                print(f"[非流式] 第 {index}/{len(chunks)} 段  {label} {len(samples)/rate:.3f} 秒", flush=True)
        start = time.perf_counter()
        audio = results[0][0] if len(results) == 1 else np.concatenate([r[0] for r in results])
        _, rate, stats = results[-1]
        if legacy and rate != 24000:
            from scipy.signal import resample_poly
            divisor = math.gcd(rate, 24000)
            audio = resample_poly(audio, 24000 // divisor, rate // divisor)
            rate = 24000
        data, seconds = encode(audio, rate, fmt, speed)
        encoded = time.perf_counter()
        stats = dict(stats)
        if len(results) > 1:
            # Timing stages can be absent from some segments. Keep steps and
            # seed as per-segment settings, but aggregate the work performed.
            totals = {"graph_hits", "graph_captures", "gpu_steps", "dispatch_ms", "graph_prepare_ms"}
            for key in set().union(*(r[2] for r in results)):
                if key.endswith("_s") or key in totals:
                    stats[key] = sum(r[2].get(key, 0) for r in results)
            if "peak_mib" in stats:
                stats["peak_mib"] = max(r[2]["peak_mib"] for r in results)
        stats.update(worker_wait_s=entered - submitted, worker_s=encoded - entered,
                     encoding_s=encoded - start, audio_s=seconds,
                     sample_rate=rate, segments=len(chunks))
        return data, stats

    def stream_inference(protocol):
        index = 0

        async def infer(options):
            nonlocal index
            (data, stats), _ = await serial(options)
            index += 1
            print(f"[{protocol}] 第 {index} 段  音频时长 {stats['audio_s']:.3f} 秒", flush=True)
            return data, stats

        return infer

    def resolve(settings):
        keys = ("model", "voice", "language_type", "style_caption", *EMOTION_FIELDS)
        params = {k: settings[k] for k in keys if k in settings}
        return prepare(dict(params, text="probe"), "/v1/audio/speech", profiles, config.get("audio", {}))

    @app.websocket("/api-ws/v1/realtime")
    async def websocket(ws: WebSocket):
        await realtime(ws, resolve, stream_inference("WebSocket"))

    async def synthesize(request, body):
        streaming = any(str(body.get(k)).strip().lower() not in
                        {"", "0", "false", "none", "off", "close", "c", "no"}
                        for k in ("stream", "stream_mode", "streaming_mode"))
        options = prepare(body, request.url.path, profiles, config.get("audio", {}))
        if body.get("lora_id") or body.get("lora_adapter"):
            raise Problem(501, "LoRA unavailable")
        if streaming:
            return await http_stream(request, body, options, stream_inference("HTTP 流式"))
        (data, stats), wait = await serial(options)
        label = "合并后总时长" if stats["segments"] > 1 else "音频时长"
        print(f"[非流式] {label} {stats['audio_s']:.3f} 秒", flush=True)
        stats["queue_s"] = wait
        headers = {"X-TTS-Stats": json.dumps(stats, separators=(",", ":")),
                   "X-Sample-Rate": str(stats["sample_rate"])}
        if options[-1]:
            audio_id = secrets.token_urlsafe(24)
            files[audio_id] = time.perf_counter(), data
            while len(files) > 32:
                files.popitem(last=False)
            return JSONResponse({"output": {"audio": {"id": audio_id}}}, headers=headers)
        return Response(data, media_type=MIME[options[2]], headers=headers)

    @app.get("/")
    @app.post("/")
    @app.post("/v1/audio/speech")
    @app.post("/v1/irodori/synthesize")
    @app.get("/change_refer")
    @app.post("/change_refer")
    @app.get("/control")
    @app.post("/control")
    @app.get("/lora/switch")
    @app.post("/lora/switch")
    @app.get("/lora/unload")
    @app.post("/lora/unload")
    async def dispatch(request: Request):
        path = request.url.path
        try:
            if request.headers.get("sec-fetch-site") == "cross-site":
                raise Problem(403, "Cross-site request denied")
            body = await parameters(request)
            if path == "/control":
                if not request.client or not ip_address(request.client.host).is_loopback:
                    raise Problem(403, "Local control only")
                command = body.get("command")
                if command not in ("restart", "exit"):
                    raise ValueError("Expected exit or restart")
                return JSONResponse(None, background=BackgroundTask(engine.control, command))
            if path == "/change_refer":
                refs = references(body)
                if not refs and body.get("reset") is not True:
                    raise ValueError('缺少参数: "refer_wav_path"')
                profiles.override = refs
            elif path.startswith("/lora/"):
                raise Problem(501, "LoRA unavailable. Only the base model is installed.")
            else:
                return await synthesize(request, body)
            return {"code": 0, "message": "Success"}
        except Problem as exc:
            code, msg = exc.code, str(exc)
        except (ValueError, TypeError, OSError, OverflowError) as exc:
            code, msg = 400, str(exc)
        except Exception as exc:
            logging.exception("Inference failure")
            code, msg = (503 if "out of memory" in str(exc).lower() else 500), str(exc)
        payload = {"detail": msg} if path.startswith("/v1/") else {"code": code, "message": msg}
        return JSONResponse(payload, code)

    return app

