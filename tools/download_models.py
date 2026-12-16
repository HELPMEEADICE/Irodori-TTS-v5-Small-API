"""Repair or verify the pinned inference resources. Uses only the standard library."""
import argparse
import hashlib
import json
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]


def urls(item, source):
    repo, name = item["repo"], item["path"]
    if source != "huggingface" and "modelscope_revision" in item:
        rev = item["modelscope_revision"]
        yield f"https://modelscope.cn/models/{repo}/resolve/{rev}/{name}"
    if source != "modelscope":
        yield f"https://huggingface.co/{repo}/resolve/{item['revision']}/{name}"


def transfer(part, item, url):
    total = item["size"]
    offset = part.stat().st_size if part.exists() else 0
    if offset >= total:
        if valid(part, item):
            return
        part.unlink()
        offset = 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    print(f"GET {url}  [{offset:,}/{total:,}]", flush=True)
    with urlopen(Request(url, headers=headers), timeout=45) as response:
        if response.status == 200:
            offset = 0
        elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes {offset}-"
        ):
            raise OSError("Unexpected range response")
        last = 0
        with part.open("ab" if offset else "wb") as f:
            while block := response.read(1024 * 1024):
                offset += len(block)
                if offset > total:
                    raise OSError("Unexpected file size")
                f.write(block)
                now = time.monotonic()
                if now - last >= 1 or offset == total:
                    print(f"\r{offset / total:6.1%}  {offset:,} / {total:,} B", end="", flush=True)
                    last = now
    print()
    if offset != total:
        raise OSError("Incomplete download")
    if not valid(part, item):
        part.unlink()
        raise OSError("SHA256 mismatch")


def repair(path, item, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if part.is_symlink():
        raise OSError(f"Refusing symlink {part}")
    for url in urls(item, source):
        for attempt in range(3):
            try:
                transfer(part, item, url)
                part.replace(path)
                return True
            except (OSError, HTTPException) as exc:
                print(f"\nAttempt {attempt + 1}: {exc}")
                if isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                    break
                if isinstance(exc, HTTPError) and exc.code == 416:
                    part.unlink(missing_ok=True)
                if attempt < 2:
                    time.sleep(2**attempt)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["auto", "modelscope", "huggingface"], default="auto",
                        help="modelscope is strict. Model cards require auto or huggingface")
    parser.add_argument("--verify", action="store_true", help="Offline check only")
    args = parser.parse_args()
    failed = []
    for item in json.loads((ROOT / "models-lock.json").read_bytes()):
        folder = item["repo"].split("/")[-1]
        path = ROOT / "models" / folder / item["path"]
        label = path.relative_to(ROOT)
        try:
            if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
                raise OSError("External path or symlink")
            if valid(path, item):
                print("OK ", label, flush=True)
                continue
            if not args.verify and repair(path, item, args.source):
                print("Repaired", label)
                continue
        except OSError as exc:
            print(exc)
        failed.append(str(label))
    if failed:
        print("Missing or invalid (retry with --source auto):", *failed, sep="\n")
        return 1
    print("All files passed SHA256 verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
