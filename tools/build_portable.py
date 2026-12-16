"""Build two private ZIP64 archives. Run with bundled Python in the release tree."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
BASE = "Irodori-TTS-v5-Small-API-Windows-x64"
DIST = Path("dist")
RUNTIME = Path("cache/runtime-only.zip")


def put(z, file):
    if file.is_symlink() or file.is_junction() or not file.resolve().is_relative_to(ROOT):
        raise ValueError(file)
    if file.is_file() and "__pycache__" not in file.parts and file.suffix not in {".pyc",".pyo",".log",".part"}:
        z.write(file, compress_type=ZIP_STORED if file.parts[0]=="models" else ZIP_DEFLATED,
                compresslevel=1)


def build():
    DIST.mkdir(exist_ok=True)
    RUNTIME.parent.mkdir(exist_ok=True)
    if shutil.disk_usage(ROOT).free < 18 * 1024**3:
        sys.exit("Insufficient space for release staging")
    subprocess.run([sys.executable, "-X", "utf8", "tools/download_models.py", "--verify"], check=True)
    if "--reuse-runtime" not in sys.argv:
        with ZipFile(RUNTIME, "w") as z:
            for f in Path("build_venv").rglob("*"):
                put(z,f)
    if "--runtime-only" in sys.argv:
        return
    small = DIST/(BASE+"-NoModel.zip")
    full = DIST/(BASE+".zip")
    shutil.copyfile(RUNTIME, small)
    with ZipFile(small, "a") as z:
        for directory in ["models","outputs","logs","cache"]:
            z.mkdir(directory)
        for folder in ["api","irodori_tts","tools","tests","licenses"]:
            for f in Path(folder).rglob("*"):
                if "training" not in f.parts:
                    put(z,f)
        for preset in ("example","default"):
            p = Path("voices")/preset/"voice.json"
            if json.loads(p.read_text("utf-8-sig")).get("reference_audio"):
                raise ValueError("Only ship empty demonstration presets")
            put(z,p)
        for name in ("api-irodori.py","models-lock.json","config.yaml","requirements.txt",
                     "requirements-lock.txt","README.md","BENCHMARK.md","PERFORMANCE.md","API_COMPATIBILITY.md",
                     "PORTABLE_BUILD.md","CHANGELOG.md","LICENSE","run-small.bat",
                     "run-small-lowvram.bat","benchmark.bat","check_env.bat","download_models.bat"):
            if not Path(name).is_file():
                raise FileNotFoundError(name)
            put(z,Path(name))
    shutil.copyfile(small, full)
    with ZipFile(full,"a") as z:
        for row in json.loads(Path("models-lock.json").read_text("utf8")):
            put(z,Path("models")/row["repo"].split("/")[-1]/row["path"])
    with (DIST/"SHA256SUMS.txt").open("w",encoding="ascii") as sums:
        for name in [small,full]:
            with name.open("rb") as source:
                print(hashlib.file_digest(source,"sha256").hexdigest(),name.name,sep="  ",file=sums)
            print(name, name.stat().st_size)


if __name__ == "__main__":
    build()
