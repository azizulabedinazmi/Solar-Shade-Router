"""Stage (but do not upload) the Kaggle datasets and notebook.

    python scripts/kaggle_stage.py --run configs/segformer_b2_pilot.yaml [--resume RUN_ID]

Creates data/kaggle_upload/:
  ssr-dhaka-tiles/   tiles.tar, train/val/test.txt, norm_stats.json, dataset-metadata.json
  ssr-code/          ssr_code.tar (package, scripts, configs, kaggle/run.json), metadata
Both are flat (no sub-folders), because `kaggle datasets create -r skip` drops folders.
  kernel/            run_train_kaggle.py + kernel-metadata.json (GPU T4 x2, private)
and prints the kaggle CLI commands. Uploading and launching are separate steps that
the author approves each time.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path

USER = "azizulabedinazmi"
ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "data" / "kaggle_upload"


def stage_tiles() -> Path:
    d = UP / "ssr-dhaka-tiles"
    src = ROOT / "data" / "division"
    d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(d / "tiles.tar", "w") as tf:  # npz files are already compressed
        for f in sorted((src / "tiles").glob("*.npz")):
            tf.add(f, arcname=f"tiles/{f.name}")
    for f in (src / "splits").glob("*.txt"):  # flat: `-r skip` would drop folders
        shutil.copy2(f, d / f.name)
    shutil.copy2(src / "norm_stats.json", d / "norm_stats.json")
    meta = {
        "title": "ssr-dhaka-tiles",
        "id": f"{USER}/ssr-dhaka-tiles",
        "subtitle": "Sentinel-2 tiles with automatic land-cover labels, Dhaka Division 2023",
        "description": (
            "Training tiles for solar-shade-router (ThermoWalk). 10 m Sentinel-2 L2A median "
            "composites (Mar-May 2023, Copernicus data via Microsoft Planetary Computer) with "
            "4-class soft labels built from Google Open Buildings 2.5D (CC BY 4.0 / ODbL), "
            "Meta/WRI canopy height (CC BY 4.0) and OpenStreetMap water (ODbL, Geofabrik "
            "snapshot 2026-11-27). Released under ODbL 1.0 because it contains OSM-derived data."
        ),
        "licenses": [{"name": "ODbL-1.0"}],
    }
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    return d


def stage_code(run_config: str, resume: str | None) -> Path:
    d = UP / "ssr-code"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    tmp = UP / "_code_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    for name in ["src", "scripts", "configs"]:
        shutil.copytree(ROOT / name, tmp / name, ignore=skip)
    for name in ["pyproject.toml", "README.md", "LICENSE"]:
        shutil.copy2(ROOT / name, tmp / name)
    (tmp / "kaggle").mkdir()
    (tmp / "kaggle" / "run.json").write_text(json.dumps({"config": run_config, "resume": resume}))
    with tarfile.open(d / "ssr_code.tar", "w") as tf:
        tf.add(tmp, arcname="ssr")
    shutil.rmtree(tmp)
    meta = {
        "title": "ssr-code",
        "id": f"{USER}/ssr-code",
        "subtitle": "Code snapshot of solar-shade-router used by the Kaggle training runs",
        "description": "Code of solar-shade-router (MIT licence, see LICENSE file).",
        "licenses": [{"name": "other"}],
    }
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    return d


def stage_kernel(slug: str) -> Path:
    d = UP / "kernel"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "kaggle" / "run_train_kaggle.py", d / "run_train_kaggle.py")
    meta = {
        "id": f"{USER}/{slug}",
        "title": slug,
        "code_file": "run_train_kaggle.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,  # pretrained nvidia/mit-b2 download, pip installs
        "machine_shape": "NvidiaTeslaT4",  # = GPU T4 x2 (kaggle CLI 2.2.5 help text)
        "dataset_sources": [f"{USER}/ssr-dhaka-tiles", f"{USER}/ssr-code"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="config path relative to the repo")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--skip-tiles", action="store_true", help="tiles already uploaded")
    a = ap.parse_args()
    slug = "ssr-train-" + Path(a.run).stem.replace("_", "-")
    if not a.skip_tiles:
        print("staged", stage_tiles())
    print("staged", stage_code(a.run.replace("\\", "/"), a.resume))
    print("staged", stage_kernel(slug))
    k = ".venv/Scripts/kaggle"
    print("\nCommands (run only after approval):")
    print(f"  {k} datasets create -p data/kaggle_upload/ssr-dhaka-tiles -r skip")
    print(f"  {k} datasets create -p data/kaggle_upload/ssr-code -r skip")
    print(f"  {k} kernels push -p data/kaggle_upload/kernel")
    print(f"  {k} kernels status {USER}/{slug}")


if __name__ == "__main__":
    main()
