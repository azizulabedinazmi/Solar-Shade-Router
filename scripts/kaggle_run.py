"""Stage and push the Kaggle datasets and notebooks from the laptop.

Staging only writes files under data/kaggle_upload/. Commands that contact Kaggle
(push-*, status, output) are run only after the author approves each one.

    python scripts/kaggle_run.py stage-code
    python scripts/kaggle_run.py stage-osm
    python scripts/kaggle_run.py stage data_tiles
    python scripts/kaggle_run.py stage train --config configs/train/segformer_b2.yaml
    python scripts/kaggle_run.py push-dataset ssr-code [--new] [-m "message"]
    python scripts/kaggle_run.py push-notebook <slug>
    python scripts/kaggle_run.py status <slug>
    python scripts/kaggle_run.py output <slug>          # -> results/kaggle/<slug>/

Datasets
  ssr-code                    ssr_code.tar (src, scripts, configs, resources, metadata)
  ssr-osm-bangladesh-261127   the exact Geofabrik snapshot used (ODbL)
Notebooks (kaggle/notebooks/<name>/notebook.yaml + notebook.py, bootstrap prepended)
  ssr-data-tiles              CPU: builds tiles
  ssr-train-<config stem>     GPU T4 x2: trains a model
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

USER = "azizulabedinazmi"
ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "data" / "kaggle_upload"
KAGGLE = str(Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle"))
OSM_FILE = "bangladesh-261127.osm.pbf"
OSM_MD5 = "1a7db75c841aa865a455865a6d88d84b"


def git_version() -> str:
    def g(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    dirty = "-dirty" if g("status", "--porcelain") else ""
    return f"{g('rev-parse', 'HEAD')}{dirty}"


def kaggle_title(slug: str) -> str:
    """Display title for a lowercase slug: ssr-train-unet-r34-h2 -> SSR-Train-UNet-R34-H2.

    Kaggle builds the URL slug by lowercasing the title, so the slug is unchanged.
    """
    special = {"ssr": "SSR", "unet": "UNet", "osm": "OSM"}
    parts = []
    for p in slug.split("-"):
        if p in special:
            parts.append(special[p])
        elif len(p) > 1 and p[0].isalpha() and p[1:].isdigit():
            parts.append(p.upper())
        else:
            parts.append(p[:1].upper() + p[1:])
    return "-".join(parts)


def write_meta(d: Path, slug: str, title: str, subtitle: str, desc: str, lic: str) -> None:
    meta = {
        "title": title,
        "id": f"{USER}/{slug}",
        "subtitle": subtitle,
        "description": desc,
        "licenses": [{"name": lic}],
    }
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))


def stage_code() -> Path:
    d = UP / "datasets" / "ssr-code"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    version = git_version()
    if version.endswith("-dirty"):
        print("WARNING: uncommitted changes; the snapshot will not match a commit.")
    skip = ("__pycache__", ".pyc")
    with tarfile.open(d / "ssr_code.tar", "w") as tf:
        for name in ["src", "scripts", "configs", "resources", "kaggle"]:
            for f in sorted((ROOT / name).rglob("*")):
                if f.is_file() and not any(s in str(f) for s in skip):
                    tf.add(f, arcname=f"ssr/{f.relative_to(ROOT).as_posix()}")
        for name in ["pyproject.toml", "README.md", "LICENSE", "CITATION.cff"]:
            tf.add(ROOT / name, arcname=f"ssr/{name}")
        info = tarfile.TarInfo("ssr/CODE_VERSION.txt")
        data = (version + "\n").encode()
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    write_meta(
        d,
        "ssr-code",
        "ssr-code",
        "Code snapshot of Solar-Shade-Router used by the Kaggle runs",
        f"Solar-Shade-Router code (MIT licence, see LICENSE). Snapshot of commit {version}.",
        "other",
    )
    print(f"staged {d} (commit {version})")
    return d


def stage_osm() -> Path:
    d = UP / "datasets" / "ssr-osm-bangladesh-261127"
    d.mkdir(parents=True, exist_ok=True)
    src = ROOT / "data" / "osm" / OSM_FILE
    dst = d / OSM_FILE
    if not dst.exists():
        try:
            os.link(src, dst)  # no second 356 MB copy
        except OSError:
            shutil.copy2(src, dst)
    (d / f"{OSM_FILE}.md5").write_text(f"{OSM_MD5}  {OSM_FILE}\n")
    write_meta(
        d,
        "ssr-osm-bangladesh-261127",
        "OSM Bangladesh snapshot 2026-11-27",
        "Geofabrik OpenStreetMap extract of Bangladesh, snapshot 2026-11-27",
        "Unmodified Geofabrik extract https://download.geofabrik.de/asia/bangladesh/"
        f"{OSM_FILE} (MD5 {OSM_MD5}). Data (c) OpenStreetMap contributors, ODbL 1.0, "
        "https://www.openstreetmap.org/copyright. Mirrored so the Solar-Shade-Router "
        "runs stay reproducible after Geofabrik removes the dated file.",
        "ODbL-1.0",
    )
    print(f"staged {d}")
    return d


def stage_notebook(
    name: str,
    config: str | list[str] | None,
    resume: str | None,
    run_name: str | None = None,
    seeds: list[int] | None = None,
) -> Path:
    """config: one config path or a list (the train notebook runs them in order in one
    session). run_name: slug suffix, required when several configs are given."""
    nb = ROOT / "kaggle" / "notebooks" / name
    spec = yaml.safe_load((nb / "notebook.yaml").read_text())
    configs = config if isinstance(config, list) else [config or spec["default_config"]]
    configs = [c.replace("\\", "/") for c in configs]
    if len(configs) > 1 and resume:
        raise ValueError("--resume applies to a single config")
    # A config may name the earlier notebooks it needs (e.g. H2 training: ssr-data-h2)
    over = {
        tuple(k)
        for c in configs
        if (k := yaml.safe_load((ROOT / c).read_text()).get("kaggle_kernels")) is not None
    }
    if len(over) > 1:
        raise ValueError("configs in one notebook ask for different kaggle_kernels")
    if over:
        spec["kernels"] = list(over.pop())
    slug = spec["slug"]
    if name == "train":
        if len(configs) > 1 and not run_name:
            raise ValueError("give --name when staging several configs")
        suffix = run_name or Path(configs[0]).stem
        slug = f"{slug}-{suffix.replace('_', '-')}"
    elif run_name:  # other notebooks: a separate Kaggle notebook per named run
        slug = f"{slug}-{run_name.replace('_', '-')}"
    d = UP / "notebooks" / slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    config = configs[0]
    # seeds: run every config once per seed (None = the seed written in each config)
    runs = [{"config": c, "seed": sd} for c in configs for sd in (seeds or [None])]
    run_spec = {
        "config": config,
        "configs": configs,
        "runs": runs,
        "resume": resume,
        "notebook": name,
    }
    code = (
        (ROOT / "kaggle" / "bootstrap.py").read_text()
        # repr(), not json.dumps(): the line is Python, so None must not become null
        + f"\nSPEC = {run_spec!r}\n\n"
        + (nb / "notebook.py").read_text()
    )
    (d / f"{slug}.py").write_text(code)
    gpu = spec["accelerator"] not in (None, "none")
    meta = {
        "id": f"{USER}/{slug}",
        "title": kaggle_title(slug),  # capitalised; Kaggle still derives the lowercase slug from it
        "code_file": f"{slug}.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": bool(spec["internet"]),
        "dataset_sources": [f"{USER}/{s}" for s in spec["datasets"]],
        "competition_sources": [],
        "kernel_sources": [f"{USER}/{s}" for s in spec["kernels"]],
    }
    if gpu:
        meta["machine_shape"] = spec["accelerator"]
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"staged {d}  ({'GPU ' + spec['accelerator'] if gpu else 'CPU'}, configs {configs})")
    return d


def kaggle(*args: str) -> None:
    print("+ kaggle", " ".join(args), flush=True)
    subprocess.run([KAGGLE, *args], cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage-code")
    sub.add_parser("stage-osm")
    s = sub.add_parser("stage")
    s.add_argument(
        "notebook", choices=sorted(p.name for p in (ROOT / "kaggle/notebooks").iterdir())
    )
    s.add_argument("--config", action="append", help="repeat to run several configs")
    s.add_argument("--name", help="slug suffix when several configs are staged")
    s.add_argument("--seeds", type=int, nargs="+", help="run each config once per seed")
    s.add_argument("--resume")
    p = sub.add_parser("push-dataset")
    p.add_argument("name")
    p.add_argument("--new", action="store_true", help="first upload (datasets create)")
    p.add_argument("-m", "--message", default="update")
    for c in ("push-notebook", "status", "output"):
        sub.add_parser(c).add_argument("slug")
    a = ap.parse_args()

    if a.cmd == "stage-code":
        stage_code()
    elif a.cmd == "stage-osm":
        stage_osm()
    elif a.cmd == "stage":
        stage_notebook(a.notebook, a.config, a.resume, a.name, a.seeds)
    elif a.cmd == "push-dataset":
        d = str(UP / "datasets" / a.name)
        if a.new:
            kaggle("datasets", "create", "-p", d, "-r", "skip")
        else:
            kaggle("datasets", "version", "-p", d, "-r", "skip", "-m", a.message)
    elif a.cmd == "push-notebook":
        kaggle("kernels", "push", "-p", str(UP / "notebooks" / a.slug))
    elif a.cmd == "status":
        kaggle("kernels", "status", f"{USER}/{a.slug}")
    elif a.cmd == "output":
        # Everything goes to git-ignored data/kaggle_output/<slug>; only small text
        # files (log, json, split lists, yaml) are copied to results/kaggle/<slug>,
        # which is committed.
        out = ROOT / "data" / "kaggle_output" / a.slug
        out.mkdir(parents=True, exist_ok=True)
        kaggle("kernels", "output", f"{USER}/{a.slug}", "-p", str(out))
        keep = ROOT / "results" / "kaggle" / a.slug
        keep.mkdir(parents=True, exist_ok=True)
        for f in out.rglob("*"):
            small = f.is_file() and f.stat().st_size < 2_000_000
            if small and f.suffix in {".log", ".json", ".txt", ".yaml", ".csv", ".jsonl", ".md"}:
                dst = keep / f.relative_to(out)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
        print(f"downloaded to {out}; small text files copied to {keep}")


if __name__ == "__main__":
    main()
