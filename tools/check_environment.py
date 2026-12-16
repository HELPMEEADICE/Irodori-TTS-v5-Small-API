"""Run a portable offline CUDA smoke test without loading voice models."""
from api.config import isolate
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
isolate()
print("Python", sys.version, sys.executable)
for entry in sys.path:
    if not Path(entry).resolve().is_relative_to(root):
        raise RuntimeError(f"External import path: {entry}")

import torch
import torchaudio

print("torch", torch.__version__, "torchaudio", torchaudio.__version__)
print("CUDA available", torch.cuda.is_available(), "runtime", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check NVIDIA driver.")
print(torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
print("architectures", torch.cuda.get_arch_list())
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    a = torch.ones((256, 256), device="cuda", dtype=dtype)
    b = a @ a
    torch.cuda.synchronize()
    if not (b == 256).all().item():
        raise ArithmeticError(dtype)
    print(dtype, b[0, 0].item(), "OK")

import fastapi, uvicorn, av, soundfile, transformers
from dacvae import DACVAE
print("Offline imports OK. Run download_models.bat --verify to check weights.")

