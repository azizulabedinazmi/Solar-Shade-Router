# ---- Solar-Shade-Router Kaggle bootstrap (prepended to every notebook by
# ---- scripts/kaggle_run.py; do not run locally) ----------------------------
# Finds inputs by file name under /kaggle/input (independent of how Kaggle names
# mount folders), unpacks the code snapshot ssr_code.tar to /tmp/ssr
# and installs it. SPEC is written in by the staging tool.
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

W = Path("/kaggle/working")
TMP = Path("/tmp")  # scratch: never saved as notebook output
CODE = TMP / "ssr"


def find_all(pattern: str) -> list[Path]:
    return [Path(p) for p in sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))]


def find(name: str) -> Path:
    hits = find_all(name)
    if not hits:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    return hits[0]


def untar(archive: Path, dest: Path) -> None:
    """Extract a tar we built ourselves. filter="data" needs Python >= 3.11.4."""
    with tarfile.open(archive) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)


def run(cmd, **kw) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


print("inputs:", [str(p) for p in Path("/kaggle/input").iterdir()], flush=True)
# Kaggle unpacks uploaded .tar datasets into folders (seen 2026-11-29: ssr_code.tar
# arrived as ssr/...), and /kaggle/input is read-only. Accept either form and put a
# writable copy in /tmp/ssr
# (not /kaggle/working, which Kaggle saves as the notebook output).
if find_all("ssr_code.tar"):
    untar(find("ssr_code.tar"), TMP)
else:
    shutil.copytree(find("ssr/CODE_VERSION.txt").parent, CODE, dirs_exist_ok=True)
print("code snapshot:", (CODE / "CODE_VERSION.txt").read_text().strip(), flush=True)
# ---- end bootstrap ---------------------------------------------------------
