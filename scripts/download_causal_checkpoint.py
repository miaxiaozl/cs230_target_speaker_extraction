"""Download and verify the pinned official causal checkpoint without the other models."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/spk_emb_causal_100.json"
URL = "https://drive.usercontent.google.com/download?id=1M4UqK2A2EeHmQ0pCevYqBgaYn3RvklgC&export=download&confirm=t"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RemoteArchive(io.RawIOBase):
    """Seekable, bounded HTTP range reader for the official ZIP archive."""

    def __init__(self, size, cache):
        self.size, self.position, self.cache = size, 0, cache
        cache.mkdir(parents=True, exist_ok=True)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError("Invalid seek mode")
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def fetch(self, bounds):
        start, end = bounds
        expected = end - start + 1
        destination = self.cache / f"{start}-{end}.bin"
        if destination.exists() and destination.stat().st_size == expected:
            return destination.read_bytes()
        for attempt in range(3):
            try:
                with requests.get(URL, headers={"Range": f"bytes={start}-{end}"},
                                  stream=True, timeout=(20, 60)) as response:
                    response.raise_for_status()
                    wanted = f"bytes {start}-{end}/{self.size}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != wanted:
                        raise RuntimeError("Official archive range/size changed; check source before retrying")
                    data = response.content
                if len(data) != expected:
                    raise RuntimeError("Truncated archive range")
                partial = destination.with_suffix(".part")
                partial.write_bytes(data)
                partial.replace(destination)
                if expected > 1024 * 1024:
                    print(f"Downloaded {expected / 1024 ** 2:.1f} MiB", flush=True)
                return data
            except (requests.RequestException, RuntimeError):
                if attempt == 2:
                    raise

    def read(self, size=-1):
        end = self.size - 1 if size < 0 else min(self.size - 1, self.position + size - 1)
        if end < self.position:
            return b""
        chunk = 8 * 1024 * 1024
        ranges = [(start, min(start + chunk - 1, end))
                  for start in range(self.position, end + 1, chunk)]
        if len(ranges) == 1:
            data = self.fetch(ranges[0])
        else:
            with ThreadPoolExecutor(max_workers=4) as pool:
                data = b"".join(pool.map(self.fetch, ranges))
        self.position += len(data)
        return data


def main():
    provenance = json.loads(CONFIG.read_text())
    destination = ROOT / "pretrained" / provenance["model"]
    destination.mkdir(parents=True, exist_ok=True)
    needed = [name for name, expected in provenance["sha256"].items()
              if not (destination / name).is_file() or sha256(destination / name) != expected]
    if needed:
        cache = ROOT / "pretrained/.causal_checkpoint_download"
        reader = RemoteArchive(provenance["archive_size_bytes"], cache)
        try:
            with zipfile.ZipFile(reader) as archive:
                for name in needed:
                    print("Retrieving", provenance["model"] + "/" + name, flush=True)
                    # Read only fixed entries, rather than extracting arbitrary archive paths.
                    data = archive.read(provenance["model"] + "/" + name)
                    if hashlib.sha256(data).hexdigest() != provenance["sha256"][name]:
                        raise RuntimeError("Checkpoint hash mismatch; do not use these weights")
                    partial = (destination / name).with_suffix(".part")
                    partial.write_bytes(data)
                    partial.replace(destination / name)
        finally:
            reader.close()
        shutil.rmtree(cache)
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("Verified official checkpoint:", destination)


if __name__ == "__main__":
    main()
