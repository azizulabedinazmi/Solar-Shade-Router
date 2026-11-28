# ---- solar-shade-router Kaggle bootstrap (prepended to every notebook by
# ---- scripts/kaggle_run.py; do not run locally) ----------------------------
# Finds inputs by file name under /kaggle/input (independent of how Kaggle names
# mount folders), unpacks the code snapshot ssr_code.tar to /kaggle/working/ssr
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
CODE = W / "ssr"


def find(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    return Path(hits[0])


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


untar(find("ssr_code.tar"), W)
print("code snapshot:", (CODE / "CODE_VERSION.txt").read_text().strip(), flush=True)
# ---- end bootstrap ---------------------------------------------------------
