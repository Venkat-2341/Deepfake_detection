#!/usr/bin/env bash
# Create .venv with uv. Needs only python3 (no pip, no sudo).
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .tools/uv ]; then
  mkdir -p .tools
  python3 - <<'PY'
import hashlib, io, json, os, urllib.request, zipfile
meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/uv/json", timeout=30))
f = next(f for f in meta["urls"] if "manylinux" in f["filename"] and "x86_64" in f["filename"])
data = urllib.request.urlopen(f["url"], timeout=120).read()
assert hashlib.sha256(data).hexdigest() == f["digests"]["sha256"], "uv checksum mismatch"
z = zipfile.ZipFile(io.BytesIO(data))
name = next(n for n in z.namelist() if n.endswith("/scripts/uv"))
open(".tools/uv", "wb").write(z.read(name))
os.chmod(".tools/uv", 0o755)
PY
fi
export UV_CACHE_DIR="$PWD/.tools/cache"
[ -d .venv ] || .tools/uv venv --python python3 .venv
.tools/uv pip install --python .venv/bin/python -r requirements.txt
# facenet-pytorch pins an old torch; we only need its MTCNN, so skip its deps.
.tools/uv pip install --python .venv/bin/python --no-deps facenet-pytorch
