"""Single resident RF runtime. Callers serialize synthesis."""
import dataclasses
import gc
from pathlib import Path
from time import perf_counter
from typing import get_type_hints

import numpy as np
import psutil
import torch
from pydantic import create_model, ConfigDict
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.request import DEFAULT_RF_STEPS
from .compatibility import paths
from .scheduling import performance_cores
from irodori_tts.velocity_graph import GraphCache
from irodori_tts.cuda_rotary import enable_rotary
from irodori_tts.cuda_adaln import enable_adaln
from irodori_tts.cuda_swiglu import enable_swiglu
from irodori_tts.cuda_decoder import TILE_THRESHOLD, enable_fused_decoder, enable_tiled_decoder
from irodori_tts.codec import DecodePool
from irodori_tts.cuda_kv import enable_kv
from irodori_tts.long_projections import enable_long_projections

# Inherit upstream types/defaults. Do not expose tensor deserialization through HTTP.
EXCLUDE = {"ref_latent", "ref_latents", "ref_embed", "continuation_latent", "lora_adapter",
           "num_candidates", "max_text_len", "max_voice_len", "max_style_len"}
types = get_type_hints(SamplingRequest)
Options = create_model("Options", __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
                       **{f.name: (types[f.name], ... if f.name == "text" else f.default)
                          for f in dataclasses.fields(SamplingRequest) if f.name not in EXCLUDE})


class Engine:


    def __init__(self, config):
        start = perf_counter()
        torch.set_num_threads(min(8, torch.get_num_threads()))
        cfg = config["model"]
        device = cfg["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        codec = cfg["codec_device"]
        if codec == "auto":
            codec = device
        self.cuda = device.startswith("cuda") or codec.startswith("cuda")
        dtype = cfg["dtype"]
        if dtype == "auto":
            dtype = "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported() else "float32"
        model = Path(cfg["path"])
        precision = {"bfloat16": "bf16", "float32": "fp32", "float16": "fp16"}[dtype]
        for f in ["model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]:
            if not (model / f).is_file():
                raise FileNotFoundError(f"{f} missing. Run download_models.bat")
        key = RuntimeKey(str(model / "model.safetensors"), device,
                         str((Path(cfg["codec_path"]) / "weights.pth").resolve(strict=True)),
                         precision, codec)
        self.runtime = InferenceRuntime.from_key(key)
        if self.runtime.is_meanflow:
            raise ValueError("Expected standard Small RF weights")
        self.cache = self.runtime._reference_wavs
        fused_decoder = (codec.startswith("cuda") and cfg.get("fused_decoder", True)
                         and enable_fused_decoder(self.runtime.codec.model.decoder))
        reuse_pools = (self.cuda and cfg.get("reuse_cuda_pools", True)
                       and hasattr(torch.cuda, "MemPool") and hasattr(torch.cuda.MemPool, "use_count")
                       and torch.cuda.get_allocator_backend() == "native")
        tiled_decoder = False
        if (fused_decoder and reuse_pools and self.runtime.codec.dtype == torch.float32
                and self.runtime.codec.model.hop_length == 1920):
            if cfg.get("tiled_decoder", True):
                tiled_decoder = enable_tiled_decoder(self.runtime.codec.model.decoder)
            self.runtime.codec.decode_pool = DecodePool(max_frames=TILE_THRESHOLD if tiled_decoder else 1536)
        self.prefer_fast = device.startswith("cuda") and cfg["performance_cores"]
        self.graphs = None
        fused_rotary = fused_kv = long_projections = False
        fused_adaln = fused_swiglu = False
        if device.startswith("cuda") and cfg["cuda_graphs"] and dtype == "bfloat16":
            capacity = max(0, min(8, int(cfg["graph_cache_entries"]))) if config["cache"]["enabled"] else 0
            self.graphs = GraphCache(self.runtime.model_device, capacity,
                                     reuse_pools=reuse_pools and capacity > 0,
                                     tiled_decoder=tiled_decoder)
            self.graphs.full_steps = cfg["gpu_steps"]
            self.runtime.model.velocity_graphs = self.graphs
            if cfg.get("long_projections", True) and self.graphs.full_steps:
                long_projections = enable_long_projections(self.runtime.model)
            if cfg.get("fused_rotary", True):
                fused_rotary = enable_rotary(self.runtime.model)
            if cfg.get("fused_kv", True):
                fused_kv = enable_kv(self.runtime.model)
            if cfg.get("fused_adaln", True):
                fused_adaln = enable_adaln(self.runtime.model)
            if cfg.get("fused_swiglu", True):
                fused_swiglu = enable_swiglu(self.runtime.model)
        self.cache.max_entries = int(config["cache"]["max_entries"]) if config["cache"]["enabled"] else 0
        self.defaults = config["inference"]
        if self.cuda:
            torch.cuda.synchronize()
        self.info = dict(device=device, dtype=dtype, codec_device=codec, fused_rotary=fused_rotary,
                         fused_adaln=fused_adaln, fused_swiglu=fused_swiglu,
                         fused_decoder=fused_decoder, fused_kv=fused_kv, codec_dtype=str(self.runtime.codec.dtype),
                         decoder_pool=self.runtime.codec.decode_pool is not None,
                         tiled_decoder=tiled_decoder,
                         graph_pools=bool(self.graphs and self.graphs.reuse_pools),
                         long_projections=long_projections, load_peak_mib=self.memory()["peak_mib"],
                         gpu=torch.cuda.get_device_name() if self.cuda else None,
                         sample_rate=self.runtime.codec.sample_rate, load_s=perf_counter()-start)
        if cfg["warmup"]:
            start = perf_counter()
            self.synthesize({"text": "こんにちは！", "seed": 42}, warmup=True)
            self.info["warmup_s"] = perf_counter()-start
        self.info.update(self.memory())
        print(self.info, flush=True)

    def memory(self):
        mb = 1024**2
        return dict(rss_mib=round(psutil.Process().memory_info().rss/mb),
                    allocated_mib=round(torch.cuda.memory_allocated()/mb) if self.cuda else 0,
                    reserved_mib=round(torch.cuda.memory_reserved()/mb) if self.cuda else 0,
                    peak_mib=round(torch.cuda.max_memory_allocated()/mb) if self.cuda else 0)

    def synthesize(self, params, *, warmup=False):
        opts = {**self.defaults, **params}
        if "steps" in opts:
            opts["num_steps"] = opts.pop("steps")
        opts["ref_wavs"] = opts.pop("reference_audio", None) or None
        if opts.get("continuation_wav"):
            opts["continuation_wav"] = paths(opts["continuation_wav"])[0]
        req = SamplingRequest(**Options.model_validate(opts).model_dump())
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        hits = self.cache.hits
        graphs = self.graphs
        hits_before = graphs.hits if graphs else 0
        captures_before = graphs.captures if graphs else 0
        steps_before = graphs.gpu_steps if graphs else 0
        if graphs:
            graphs.dispatch_ms = 0.0
            graphs.prepare_ms = 0.0
        def log_duration(message):
            if message.startswith("[target_duration] "):
                print(f"[生成中] 预计音频时长 {message.split()[-1]} 秒（变速前）", flush=True)

        try:
            with performance_cores(self.prefer_fast) as on_fast:
                result = self.runtime.synthesize(req, log_fn=None if warmup else log_duration)
        except torch.cuda.OutOfMemoryError:
            if self.runtime.codec.decode_pool is not None:
                self.runtime.codec.decode_pool.clear()
            if graphs:
                graphs.clear()
        else:
            data = result.audio.detach().float().cpu().numpy().reshape(-1)
            if not np.isfinite(data).all():
                raise RuntimeError("Non-finite output. Use bfloat16 or float32.")
            stats = {k+"_s": round(v, 6) for k,v in result.stage_timings}
            stats.update(total_s=result.total_to_decode, seed=result.used_seed,
                         performance_cores=on_fast,
                         graph_hits=graphs.hits-hits_before if graphs else 0,
                         graph_captures=graphs.captures-captures_before if graphs else 0,
                         gpu_steps=graphs.gpu_steps-steps_before if graphs else 0,
                         dispatch_ms=graphs.dispatch_ms if graphs else 0,
                         graph_prepare_ms=graphs.prepare_ms if graphs else 0,
                         steps=req.num_steps or DEFAULT_RF_STEPS, cache_hit=self.cache.hits>hits,
                         **self.memory())
            return data, result.sample_rate, stats
        gc.collect()
        torch.cuda.empty_cache()
        raise RuntimeError("CUDA out of memory. Shorten input or use lowvram mode.")

