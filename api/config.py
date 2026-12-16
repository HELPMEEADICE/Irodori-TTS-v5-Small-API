import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def isolate():
    os.chdir(ROOT)
    sys.dont_write_bytecode = True
    for folder in ("outputs", "voices", "logs", "cache"):
        Path(folder).mkdir(exist_ok=True)
    for key, subdir in {
        "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HUGGINGFACE_HUB_CACHE": "hf/hub",
        "TRANSFORMERS_CACHE": "hf/transformers", "HF_MODULES_CACHE": "hf/modules",
        "TORCH_HOME": "torch", "MODELSCOPE_CACHE": "modelscope", "NUMBA_CACHE_DIR": "numba",
        "XDG_CACHE_HOME": "xdg", "CUDA_CACHE_PATH": "cuda", "MPLCONFIGDIR": "mpl",
        "TORCHINDUCTOR_CACHE_DIR": "inductor", "TEMP": "temp", "TMP": "temp",
    }.items():
        path = ROOT / "cache" / subdir
        path.mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    # The local HTTP listener accepts connections, but Python cannot dial external hosts.
    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            host = args[1][0] if event == "socket.connect" else args[0]
            if host not in (None, "localhost", "127.0.0.1", "::1", "0.0.0.0", "::"):
                raise PermissionError("Offline inference: outbound connections disabled")
    sys.addaudithook(offline)


def settings():
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--port", type=int)
    parser.add_argument("-a", "--host")
    parser.add_argument("-m", "--path")
    parser.add_argument("--device", choices=["cuda", "cuda:0", "cpu", "auto"])
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--codec-device")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--realtime", action="store_true")
    args = vars(parser.parse_args())
    cfg = dict(server=dict(host="127.0.0.1", port=9880, log_level="info", max_queue_size=16,
                           queue_timeout=120),
               model=dict(path="models/Irodori-TTS-v5-Small", device="auto", dtype="auto",
                          codec_path="models/Semantic-DACVAE-Japanese-32dim",
                          codec_device="auto", warmup=True, cuda_graphs=True,
                          performance_cores=True, graph_cache_entries=4, gpu_steps=True),
               inference={}, audio=dict(format="wav", speed=1.0),
               cache=dict(enabled=True, max_entries=32),
               voices=dict(directory="voices", default_voice="default"),
               compatibility=dict(advertise_default_voice=False))
    for group, values in (yaml.safe_load(Path(args.pop("config")).read_text("utf-8-sig")) or {}).items():
        cfg[group].update(values)
    if args.pop("realtime"):
        cfg["compatibility"]["advertise_default_voice"] = True
    for k, v in args.items():
        if v is not None:
            cfg["server" if k in ("host", "port") else "model"][k] = v
    return cfg
