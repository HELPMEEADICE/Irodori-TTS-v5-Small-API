"""Offline device smoke test."""
from api.config import isolate, settings

isolate()
from api.inference import Engine
import soundfile as sf
import numpy as np

cfg = settings()
cfg["model"]["warmup"] = False
e = Engine(cfg)
def trial(tag):
    audio, rate, stats = e.synthesize(dict(text="こんにちは！", seed=42))
    print(tag,stats,np.abs(audio).max(),flush=True)
    assert np.isfinite(audio).all() and np.abs(audio).max()>.001
    sf.write("outputs/"+tag+".wav", audio, rate)

trial(e.info["device"].replace(":","")+e.info["dtype"])
