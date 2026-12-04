"""H2 training lists, normalisation and sampling weights (PLAN.md 6.3).

    python scripts/make_h2_splits.py --strat-dir <ssr-data-splits output>
        --tiles-root <dir with tiles_<year>.tar or tiles/<year>/*.npz> --years 2017 ... 2021
        --val-year 2021 --out <dir>

Writes (prefix "h2_"):
  h2_train.txt        "<year>/<tile>.npz" for every train tile and every year
  h2_val.txt          "<val-year>/<tile>.npz" for the val tiles
  h2_norm_stats.json  per-channel mean/std over the train tile-years
  h2_tile_stats.csv   tile file name, sample_weight (dense tiles x3, density from 2023)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from pathlib import Path

import numpy as np


def iter_year_tiles(root: Path, year: int):
    """(name, bytes) of every tile of one year, from tiles_<year>.tar or a folder."""
    tar = root / f"tiles_{year}.tar"
    if tar.exists():
        with tarfile.open(tar) as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".npz"):
                    yield Path(m.name).name, tf.extractfile(m).read()
    else:
        for f in sorted((root / "tiles" / str(year)).glob("*.npz")):
            yield f.name, f.read_bytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strat-dir", required=True)
    ap.add_argument("--tiles-root", required=True)
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--val-year", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sd, root, out = Path(a.strat_dir), Path(a.tiles_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = set((sd / "strat_train.txt").read_text().split())
    val = set((sd / "strat_val.txt").read_text().split())
    with open(sd / "strat_tile_stats.csv", newline="") as f:
        weight = {r["tile"]: r["sample_weight"] for r in csv.DictReader(f)}

    train_list, s, ss, n, missing = [], None, None, 0, []
    for y in a.years:
        have = set()
        for name, raw in iter_year_tiles(root, y):
            have.add(name)
            if name not in train:
                continue
            train_list.append(f"{y}/{name}")
            z = np.load(io.BytesIO(raw))
            x = z["image"].astype(np.float64)[:, z["valid"]]
            s = x.sum(1) if s is None else s + x.sum(1)
            ss = (x**2).sum(1) if ss is None else ss + (x**2).sum(1)
            n += x.shape[1]
        missing += [f"{y}/{t}" for t in sorted(train - have)]
        if y == a.val_year:
            missing += [f"{y}/{t}" for t in sorted(val - have)]
    if missing:
        raise SystemExit(f"{len(missing)} tile-years missing, e.g. {missing[:5]}")
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean**2, 1e-12))
    (out / "h2_train.txt").write_text("".join(f"{t}\n" for t in sorted(train_list)), newline="\n")
    (out / "h2_val.txt").write_text(
        "".join(f"{a.val_year}/{t}\n" for t in sorted(val)), newline="\n"
    )
    stats = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "n_pixels": int(n),
        "n_tile_years": len(train_list),
        "years": a.years,
    }
    (out / "h2_norm_stats.json").write_text(json.dumps(stats, indent=1), newline="\n")
    # Keyed by tile file name (the sampler matches on the name, not the year folder);
    # a tile's weight is the same in every year.
    with open(out / "h2_tile_stats.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["tile", "sample_weight"])
        for t in sorted(train | val):
            w.writerow([t, weight[t]])
    print(json.dumps({"train_tile_years": len(train_list), "val": len(val), "pixels": n}))


if __name__ == "__main__":
    main()
