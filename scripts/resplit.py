"""Density-stratified train/val split (test unchanged) + norm stats + sampling weights.

    python scripts/resplit.py --tiles-dir <dir with tiles.tar, meta.tar, tiles.gpkg, test.txt>
                              --out <dir> [--config configs/data/resplit.yaml]

Why: in the first split, Dhaka's dense core sat in the routing zones and their buffer
ring (all test), leaving train with 3 and val with 0 tiles of >= 30% building
(docs/experiment_log.md, 2026-11-29). This keeps the test split exactly as built and
reassigns only the other super-blocks so train and val each get their share of dense
tiles.

Assignment: super-blocks (4 x 4 tiles) are visited from most to fewest dense tiles
(ties broken by a seeded shuffle). A block with dense tiles goes to the split (train or
val) furthest below its share of dense tiles; a block without goes to the split
furthest below its share of all selected tiles. Dense = building share >= dense_min.

Writes (flat, prefix "strat_"): strat_{train,val,test}.txt, strat_norm_stats.json
(train only), strat_tile_stats.csv (class shares + sampling weight per tile),
strat_split_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml

CLASSES = ["tree", "building", "impervious_bare", "water_lowveg"]


def iter_members(src: Path, archive: str, folder: str, suffix: str):
    """Yield (name, bytes) from src/<archive> if present, else from src/<folder>/*suffix.

    Kaggle sometimes unpacks uploaded tar files into folders, so accept both forms.
    """
    tar = src / archive
    if tar.exists():
        with tarfile.open(tar) as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(suffix):
                    yield Path(m.name).name, tf.extractfile(m).read()
    else:
        for f in sorted((src / folder).glob(f"*{suffix}")):
            yield f.name, f.read_bytes()


def load_meta(src: Path) -> dict[str, dict]:
    out = {}
    for _, raw in iter_members(src, "meta.tar", "meta", ".json"):
        d = json.loads(raw)
        out[d["tile_id"]] = d
    return out


def assign(tiles, test_ids: set[str], dense: dict[str, bool], cfg: dict, rng) -> dict[str, str]:
    t = tiles[tiles.selected].copy()
    t["dense"] = t.tile_id.map(dense).fillna(False).astype(bool)
    split = {tid: "test" for tid in test_ids}
    free = t[~t.tile_id.isin(test_ids)]
    blocks = free.groupby("superblock").agg(n=("tile_id", "size"), d=("dense", "sum")).reset_index()
    blocks["tie"] = rng.permutation(len(blocks))
    blocks = blocks.sort_values(["d", "n", "tie"], ascending=[False, False, True])
    share = {"train": cfg["train_share"], "val": 1 - cfg["train_share"]}
    tot_n, tot_d = int(blocks.n.sum()), int(blocks.d.sum())
    have = {s: {"n": 0, "d": 0} for s in share}

    def shortfall(s, key):
        target = share[s] * (tot_d if key == "d" else tot_n)
        return (target - have[s][key]) / max(target, 1)

    for b in blocks.itertuples():
        # Blocks with dense tiles balance the dense target; the rest fill the count
        # target. (Summing both let a dense surplus in val block its count shortfall.)
        key = "d" if b.d > 0 else "n"
        s = max(share, key=lambda s: shortfall(s, key))
        have[s]["n"] += int(b.n)
        have[s]["d"] += int(b.d)
        for tid in free.tile_id[free.superblock == b.superblock]:
            split[tid] = s
    return split


def norm_stats(src: Path, train_ids: set[str]) -> dict:
    s = ss = None
    n = 0
    for name, raw in iter_members(src, "tiles.tar", "tiles", ".npz"):
        if Path(name).stem not in train_ids:
            continue
        z = np.load(io.BytesIO(raw))
        x = z["image"].astype(np.float64)[:, z["valid"]]
        s = x.sum(1) if s is None else s + x.sum(1)
        ss = (x**2).sum(1) if ss is None else ss + (x**2).sum(1)
        n += x.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean**2, 1e-12))
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "n_pixels": int(n),
        "n_tiles": len(train_ids),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/data/resplit.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    src, out = Path(a.tiles_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])

    meta = load_meta(src)
    tiles = gpd.read_file(src / "tiles.gpkg")
    test_ids = {Path(n).stem for n in (src / "test.txt").read_text().split()}
    bshare = {t: m["class_share"]["building"] for t, m in meta.items()}
    dense = {t: b >= cfg["dense_min"] for t, b in bshare.items()}
    split = assign(tiles, test_ids, dense, cfg, rng)
    missing = set(meta) - set(split)
    if missing:
        raise RuntimeError(f"{len(missing)} built tiles got no split")

    for s in ("train", "val", "test"):
        ids = sorted(t for t, v in split.items() if v == s)
        (out / f"strat_{s}.txt").write_text("".join(f"{t}.npz\n" for t in ids), newline="\n")

    w = cfg["oversample"]
    with open(out / "strat_tile_stats.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["tile", "split", *CLASSES, "dense", "sample_weight"])
        for t in sorted(split):
            cs = meta[t]["class_share"]
            weight = w["dense_weight"] if dense[t] else 1.0
            wr.writerow(
                [f"{t}.npz", split[t], *[round(cs[c], 6) for c in CLASSES], int(dense[t]), weight]
            )

    train_ids = {t for t, v in split.items() if v == "train"}
    (out / "strat_norm_stats.json").write_text(
        json.dumps(norm_stats(src, train_ids), indent=1), newline="\n"
    )

    summary = {"config": cfg}
    for s in ("train", "val", "test"):
        ids = [t for t, v in split.items() if v == s]
        b = np.array([bshare[t] for t in ids])
        summary[s] = {
            "n": len(ids),
            "dense_tiles": int(sum(dense[t] for t in ids)),
            "tiles_ge_30pct_building": int((b >= 0.30).sum()),
            "building_share_median": float(np.median(b)),
        }
    old = {}
    for s in ("train", "val"):
        for n in (src / f"{s}.txt").read_text().split():
            old[Path(n).stem] = s
    summary["moved_from_previous_split"] = sum(
        old.get(t) != v for t, v in split.items() if v != "test"
    )
    (out / "strat_split_summary.json").write_text(json.dumps(summary, indent=2), newline="\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
