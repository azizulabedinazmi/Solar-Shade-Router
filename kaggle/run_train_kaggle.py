"""Kaggle notebook entry point (script kernel, GPU T4 x2). Pushed from the laptop with
`kaggle kernels push`; never run locally.

1. Unpack ssr_code.tar to /kaggle/working/ssr and pip-install it (Kaggle's own
   CUDA PyTorch and transformers are kept).
2. Locate the tiles dataset under /kaggle/input by searching for norm_stats.json
   (does not rely on how Kaggle names mount folders). Unpack tiles.tar if needed.
3. Write the run config with the real paths.
4. torchrun --nproc_per_node=2 scripts/check_gpus.py   (both GPUs must pass)
5. torchrun --nproc_per_node=2 scripts/train.py ...     (both GPUs train)
Outputs (results/, checkpoints/) stay in /kaggle/working and are saved with the
notebook version.
"""

import glob
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

W = Path("/kaggle/working")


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


def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


code = W / "ssr"
untar(find("ssr_code.tar"), W)
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(code)])
run([sys.executable, "-m", "pip", "install", "-q", "pvlib", "python-dotenv"])

spec = json.loads((code / "kaggle" / "run.json").read_text())
data_root = find("norm_stats.json").parent
tile_dir = data_root / "tiles"
if not tile_dir.is_dir():
    tile_dir = W / "tiles"
    untar(find("tiles.tar"), W)
cfg = yaml.safe_load((code / spec["config"]).read_text())
cfg["data"] = {
    "tile_dir": str(tile_dir),
    "train_split": str(data_root / "train.txt"),
    "val_split": str(data_root / "val.txt"),
    "norm_stats": str(data_root / "norm_stats.json"),
}
cfg["results_dir"] = str(W / "results")
cfg["checkpoint_dir"] = str(W / "checkpoints")
(W / "run_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print(yaml.safe_dump(cfg, sort_keys=False), flush=True)

run(["nvidia-smi"])
tr = ["torchrun", "--standalone", "--nproc_per_node=2"]
run(tr + ["scripts/check_gpus.py"], cwd=code)
args = tr + ["scripts/train.py", "--config", str(W / "run_config.yaml")]
if spec.get("resume"):
    args += ["--resume", spec["resume"]]
run(args, cwd=code)
shutil.rmtree(W / "tiles", ignore_errors=True)  # do not save unpacked tiles as output
