"""Resolve the two client dialects into runtime options, with explicit precedence."""
import json
import logging
import re
from pathlib import Path

from .audio import MIME
from .emotion import apply_emotion

ROOT = Path(__file__).resolve().parents[1]
MODEL = "irodori-tts-v5-small"
MODELS = [MODEL, "qwen3-tts-1.7b"]
REFERENCE_KEYS = ("reference_audio", "refer_wav_path", "ref_audio_path", "ref_wavs", "ref_wav")


def paths(value, base=ROOT):
    if not value:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError("Expected one audio path or an array of audio paths")
    result = []
    for name in value:
        if name.replace("\\", "/").startswith("//"):
            raise ValueError("Only local files are accepted")
        path = (base / name).resolve()
        if path.suffix.lower() not in {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus"}:
            raise ValueError("Invalid reference audio extension")
        if not path.is_file():
            raise ValueError(f"Reference audio not found: {name}")
        result.append(str(path))
    return result


def references(body):
    return paths(next((body[k] for k in REFERENCE_KEYS if body.get(k)), []))


class Voices:
    def __init__(self, config):
        self.directory = ROOT / config.get("directory", "voices")
        self.default = config.get("default_voice", "default")
        self.override = []

    def profiles(self):
        profiles = {}
        for path in sorted(self.directory.glob("*/voice.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8-sig"))
                name = raw.get("name", path.parent.name)
                if not isinstance(name, str) or not name or name in profiles:
                    raise ValueError("Invalid or duplicate name")
                refs = raw.get("reference_audio")
                if not refs and (path.parent / "reference.wav").is_file():
                    refs = ["reference.wav"]
                profiles[name] = dict(reference_audio=paths(refs, path.parent),
                                      voice_caption=raw.get("voice_caption") or None,
                                      style_caption=raw.get("style_caption") or None)
            except (AttributeError, ValueError, OSError, TypeError) as exc:
                logging.warning("Ignoring invalid preset %s: %s", path, exc)
        return profiles

    def apply(self, opts, native):
        refs = references(opts)
        name = opts.get("voice") or (None if refs else opts.get("speaker"))
        profile = {}
        if name or (not native and not refs and not opts.get("voice_caption")):
            name = name or self.default
            profile = self.profiles().get(name)
            if profile is None:
                raise ValueError("Invalid voice or language")
            if not refs and not opts.get("voice_caption"):
                refs = self.override if name == self.default and self.override else profile["reference_audio"]
        for key in REFERENCE_KEYS:
            opts.pop(key, None)
        opts["reference_audio"] = refs
        opts.setdefault("style_caption", profile.get("style_caption"))
        if not refs:
            opts.setdefault("voice_caption", profile.get("voice_caption"))
        for key in ("voice_caption", "style_caption"):
            opts[key] = opts.get(key) or None


def prepare(body, route, voices, audio):
    speech = route == "/v1/audio/speech"
    legacy = speech and "input" not in body
    if speech and str(body.get("model", MODEL)).lower() not in MODELS:
        raise ValueError("Invalid model")
    if speech and ("voice" in body and not isinstance(body["voice"], str)
                   or not isinstance(body.get("language_type", "Auto"), str)):
        raise ValueError("Invalid voice or language")
    text = body.get("input" if speech and not legacy else "text")
    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        raise ValueError("缺少text参数" if route == "/" and not text else "Expected 1-4096 characters")
    default = "wav" if legacy else audio.get("format", "wav")
    fmt = str(body.get("response_format") or body.get("media_type") or default).lower()
    if fmt not in MIME or (legacy and fmt != "wav"):
        raise ValueError("Invalid format. Use input for non-WAV audio")
    speed = float(body.get("speed", body.get("speed_factor", audio.get("speed", 1))))
    if not 0.25 <= speed <= 4:
        raise ValueError("Expected speed between 0.25 and 4")
    opts = dict(body)
    apply_emotion(opts)
    voices.apply(opts, route == "/v1/irodori/synthesize")
    chunks = [text]
    if route == "/":
        split = "".join(x for x in (body.get("cut_punc") or "") if x in "，。？！,.?!~：:—…")
        lines = re.sub(f"([{re.escape(split)}])", r"\1\n", text) if split else text
        chunks = [s.strip() for s in lines.splitlines() if any(c.isalnum() for c in s)] or chunks
        if len(chunks) > 64:
            raise ValueError("At most 64 segments")
    for key in ("voice", "speaker", "model", "input", "media_type", "response_format",
                "speed", "speed_factor", "stream_mode", "streaming_mode", "stream", "stream_format",
                "chunk_size", "top_k", "top_p", "temperature", "cut_punc", "prompt_text",
                "prompt_language", "prompt_lang", "language_type", "text_language", "text_lang",
                "lora_id"):
        opts.pop(key, None)
    return opts, chunks, fmt, speed, legacy
