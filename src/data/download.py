"""Download the raw datasets and verify them against their published SHA-256.

Uses only the standard library, so it can run before the environment exists.
Run:  python3 -m src.data.download
"""
import hashlib
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
HF = "https://huggingface.co/datasets"
DFF = f"{HF}/OpenRL/DeepFakeFace/resolve/main"
FACES_140K = f"{HF}/TheKernel01/140k-Real-and-Fake-Faces/resolve/main/data"

# (url, destination relative to RAW_DIR, sha256)
FILES = [
    (f"{DFF}/wiki.zip", "dff/wiki.zip",
     "e83b55d6692d54e5aad38427531fa831bf30d1051ccc4267d4db90f03aaa7136"),
    (f"{DFF}/text2img.zip", "dff/text2img.zip",
     "95e628873d1daea2b539a6bdf5036728a6879470ac37d6a487e091208db28f3b"),
    (f"{DFF}/inpainting.zip", "dff/inpainting.zip",
     "795b751f0967b2d940fbd9825e05c541666ec6f8c634acc7640044542897b7b2"),
    (f"{DFF}/insight.zip", "dff/insight.zip",
     "3265a6f1eed49c55068c88929608d31c38db4588d942b9679b5f5ed1479ba5d7"),
    (f"{FACES_140K}/test-00000-of-00002.parquet", "faces140k/test-0.parquet",
     "0a967c715aad66a5d46cea3f498e0ffd8e2d7ba6316e774b19815556dba76537"),
    (f"{FACES_140K}/test-00001-of-00002.parquet", "faces140k/test-1.parquet",
     "919716bbf3ad227edc5231f22521154495785ebf573fc259ff2d6188b258f8c3"),
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(item):
    """Download one file; it only gets its final name after the hash matches."""
    url, relative, expected = item
    target = RAW_DIR / relative
    if target.exists():
        return f"already present: {relative}"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, 1 << 22)
    if sha256(partial) != expected:
        raise ValueError(f"checksum mismatch: {relative}")
    partial.rename(target)
    return f"downloaded and verified: {relative}"


def main():
    with ThreadPoolExecutor(max_workers=len(FILES)) as pool:
        for message in pool.map(fetch, FILES):
            print(message, flush=True)


if __name__ == "__main__":
    main()
