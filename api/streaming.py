"""Phrase-level streaming for non-causal RF. Each item is one full inference."""
import asyncio
import base64
import json
import re
import struct

from fastapi import Response, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from .audio import MIME

CAPS = {"continuous_text_to_audio": True, "streaming_granularity": "phrase"}


def split(text, final=False):
    """Return committed phrases and the uncommitted suffix."""
    phrases = []
    while text:
        match = re.search(r"[。！？!?；;\n]+[」』”]*|\.(?=\s|$)|(?<=.{6})[、，,](?!\d)", text, re.S)
        if match and match.end() <= 40:
            end = match.end()
        elif len(text) >= 40:
            end = text.rfind(" ", 12, 40) + 1 or 40
        elif final:
            end = len(text)
        else:
            break
        phrase, text = text[:end].strip(), text[end:]
        if any(c.isalnum() for c in phrase):
            phrases.append(phrase)
    return phrases, text


def b64(data):
    return base64.b64encode(data).decode("ascii")


async def http_stream(request, body, options, infer):
    opts, chunks, fmt, speed, legacy = options
    framed = body.get("stream_format") == "framed"
    if legacy:
        fmt = "pcm"
    elif fmt == "flac" and not framed:
        raise ValueError("Use stream_format=framed for FLAC")
    phrases = [p for chunk in chunks for p in split(chunk, True)[0]]
    if not 1 <= len(phrases) <= 128:
        raise ValueError("Expected 1-128 spoken phrases")
    if len(phrases) > 1 and (opts.get("continuation_wav") or opts.get("seconds") is not None):
        raise ValueError("Use non-streaming for whole-text duration or continuation")

    wav_stream = not framed and fmt == "wav" and len(phrases) > 1

    async def render(text):
        data, stats = await infer((opts, [text], "pcm" if wav_stream else fmt, speed, legacy))
        if legacy:
            data = (json.dumps({"output": {"audio": {"data": b64(data)}}}) + "\n").encode()
        elif framed:
            data = struct.pack(">I", len(data)) + data
        return data, stats

    # Validate and admit the first job before committing HTTP status.
    async def disconnected():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    watcher = asyncio.create_task(disconnected())
    job = asyncio.create_task(render(phrases[0]))
    try:
        done, _ = await asyncio.wait((watcher, job), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            return Response(status_code=499)
        first, stats = job.result()
    finally:
        watcher.cancel()
        job.cancel()
        await asyncio.gather(watcher, job, return_exceptions=True)
    if wav_stream:
        rate = stats["sample_rate"]
        first = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 0xffffffff, b"WAVE", b"fmt ",
                            16, 1, 1, rate, rate * 2, 2, 16, b"data", 0xffffffff) + first

    async def packets():
        yield first
        for phrase in phrases[1:]:
            if await request.is_disconnected():
                return
            data, _ = await render(phrase)
            yield data

    mime = "application/x-ndjson" if legacy else "application/octet-stream" if framed else MIME[fmt]
    return StreamingResponse(packets(), media_type=mime, headers={
        "X-Sample-Rate": str(stats["sample_rate"]), "X-TTS-Segments": str(len(phrases)),
        "X-Accel-Buffering": "no", "Cache-Control": "no-store"})


async def realtime(ws, resolve, infer):
    if ws.headers.get("sec-fetch-site") == "cross-site":
        await ws.close(code=1008)
        return
    await ws.accept()
    queue = asyncio.Queue()
    pending = ""
    total = count = 0

    async def receive(timeout):
        event = await asyncio.wait_for(ws.receive_json(), timeout)
        if not isinstance(event, dict):
            raise ValueError("Expected JSON object")
        return event

    async def reader():
        nonlocal pending, total, count
        finished = False
        while True:
            idle_commit = not finished and len(pending.strip()) >= 8
            try:
                event = await receive(.35 if idle_commit else 120)
            except asyncio.TimeoutError:
                if not idle_commit:
                    raise
                event = None
            kind = event.get("type") if event is not None else None
            if kind in ("response.cancel", "session.cancel"):
                return
            if finished:
                raise ValueError("Session already finished")
            finished = kind == "session.finish"
            if not finished and event is not None:
                delta = event.get("text")
                if kind != "input_text_buffer.append" or not isinstance(delta, str):
                    raise ValueError("Expected text or session.finish")
                total += len(delta)
                if total > 4096:
                    raise ValueError("Session exceeds 4096 characters")
                pending += delta
            phrases, pending = split(pending, finished or event is None)
            count += len(phrases)
            if count > 128:
                raise ValueError("Too many phrases")
            for phrase in phrases:
                queue.put_nowait(phrase)
            if finished:
                queue.put_nowait(None)

    async def writer():
        while (phrase := await queue.get()) is not None:
            data, _ = await infer((opts, [phrase], "pcm", speed, True))
            await asyncio.wait_for(ws.send_json({"type": "response.audio.delta",
                                                 "delta": b64(data)}), 10)

    try:
        await ws.send_json({"type": "session.created", "session": {"capabilities": CAPS}})
        update = await receive(15)
        settings = update.get("session")
        if (update.get("type") != "session.update" or not isinstance(settings, dict)
                or settings.get("continuous") is not True or settings.get("response_format") != "pcm"
                or settings.get("sample_rate") != 24000):
            raise ValueError("Expected continuous 24 kHz PCM session")
        opts, _, _, speed, _ = resolve(settings)
        await ws.send_json({"type": "session.updated", "session": settings})
        read, write = asyncio.create_task(reader()), asyncio.create_task(writer())
        try:
            done, _ = await asyncio.wait((read, write), return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            status = "cancelled" if read in done else "completed"
        finally:
            read.cancel()
            write.cancel()
            await asyncio.gather(read, write, return_exceptions=True)
        await ws.send_json({"type": "response.done", "response": {"status": status}})
        await ws.send_json({"type": "session.finished"})
        await ws.close()
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "error": {"message": str(exc) or "Session timeout"}})
            await ws.close(code=1011)
        except (WebSocketDisconnect, RuntimeError):
            pass
