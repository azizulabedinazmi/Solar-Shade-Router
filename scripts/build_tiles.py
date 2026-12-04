"""Build training tiles for the tiles selected by prepare_division.py.

    python scripts/build_tiles.py --config configs/data/tiles_dhaka_division.yaml
        [--limit N] [--workers 3]

Per tile (resumable: finished tiles are skipped):
  tiles/<tile_id>.npz   image float16 (11, 256, 256) = 10 S2 bands + NDVI
                        target float16 (4, 256, 256) soft labels, valid bool (256, 256)
  meta/<tile_id>.json   split, zone, scenes used, timings, class shares
At the end: splits/{train,val,test}.txt and norm_stats.json (per-channel mean/std
over valid pixels of TRAIN tiles only, so val/test never leak into normalisation).
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml
from rasterio.features import rasterize
from shapely.geometry import box

from solar_shade_router.geo import UTM46N, Grid
from solar_shade_router.labels import CLASSES, make_soft_labels
from solar_shade_router.sources import (
    ndvi,
    read_canopy_height,
    read_open_buildings,
    read_sentinel2_composite,
)

_WATER = None  # per-process cache of the division water polygons (UTM)


def _water(out_dir: Path):
    global _WATER
    if _WATER is None:
        _WATER = gpd.read_file(out_dir / "water.gpkg").to_crs(UTM46N)
    return _WATER


def build_one(tile: dict, cfg: dict) -> dict:
    out = Path(cfg["out_dir"])
    t0 = time.time()
    x0, y0, x1, y1 = tile["bounds"]
    g10 = Grid(UTM46N, x0, y1, cfg["res_m"], cfg["tile_px"], cfg["tile_px"])
    g2 = g10.scaled(2.0)
    cache = Path(cfg["cache_dir"])
    s2 = read_sentinel2_composite(
        g10,
        cfg["s2_start"],
        cfg["s2_end"],
        cfg["s2_max_scene_cloud"],
        cfg["s2_min_clear"],
        cfg.get("s2_max_scenes"),
    )
    ob = read_open_buildings(g2, cfg["year"], cache)
    chm = read_canopy_height(g2, cache)
    wat = _water(out)
    hits = wat.iloc[wat.sindex.query(box(x0, y0, x1, y1))]
    water = (
        rasterize(
            ((g, 1) for g in hits.geometry),
            out_shape=(g2.height, g2.width),
            transform=g2.transform,
            fill=0,
            dtype="uint8",
        ).astype(np.float32)
        if len(hits)
        else np.zeros((g2.height, g2.width), np.float32)
    )
    nd = ndvi(s2["reflectance"])
    labels, valid = make_soft_labels(
        ob["presence"], chm["canopy_height"], water, nd, 5, **cfg["labels"]
    )
    image = np.concatenate([s2["reflectance"], nd[None]]).astype(np.float32)
    valid &= np.isfinite(image).all(0)
    image = np.nan_to_num(image, nan=0.0).astype(np.float16)
    np.savez_compressed(
        out / "tiles" / f"{tile['tile_id']}.npz",
        image=image,
        target=labels.astype(np.float16),
        valid=valid,
    )
    v = max(int(valid.sum()), 1)
    meta = {
        "tile_id": tile["tile_id"],
        "split": tile["split"],
        "zone": tile["zone"],
        "road_km": tile["road_km"],
        "bounds_utm46n": tile["bounds"],
        "n_scenes_used": len(s2["scenes"]),
        "scenes_unreadable": s2.get("scenes_unreadable", []),
        "scenes_found": s2["scenes_found"],
        "ob_tiles": len(ob["urls"]),
        "canopy_dates": chm["imagery_dates"],
        "valid_fraction": float(valid.mean()),
        "class_share": {c: float(labels[i][valid].sum() / v) for i, c in enumerate(CLASSES)},
        "seconds": round(time.time() - t0, 1),
    }
    (out / "meta" / f"{tile['tile_id']}.json").write_text(json.dumps(meta, indent=1), newline="\n")
    return meta


def _safe(tile, cfg):
    try:
        return build_one(tile, cfg)
    except Exception as e:  # one bad tile must not stop the batch; it is reported
        return {
            "tile_id": tile["tile_id"],
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc()[-1500:],
        }


def norm_stats(out: Path, train_ids: list[str]) -> dict:
    """Per-channel mean/std over valid pixels of train tiles (float64 accumulation)."""
    s = ss = None
    n = 0
    for tid in train_ids:
        z = np.load(out / "tiles" / f"{tid}.npz")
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
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="build only N tiles (timing test)")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(cfg["out_dir"])
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    tiles = gpd.read_file(out / "tiles.gpkg")
    tiles = tiles[tiles.selected].copy()
    if cfg.get("only_tiles"):  # e.g. H2: a subset of tiles for an earlier year
        keep = set(Path(cfg["only_tiles"]).read_text().split())
        tiles = tiles[tiles.tile_id.isin(keep)].copy()
    todo = [
        {
            "tile_id": r.tile_id,
            "split": r.split,
            "zone": r.zone,
            "road_km": float(r.road_km),
            "bounds": [float(b) for b in r.geometry.bounds],
        }
        for r in tiles.itertuples()
        if not (out / "meta" / f"{r.tile_id}.json").exists()
    ]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(tiles)} selected, {len(todo)} to build", flush=True)
    errors = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_safe, t, cfg) for t in todo]
        for k, f in enumerate(as_completed(futs), 1):
            m = f.result()
            if "error" in m:
                errors.append(m)
                print(f"[{k}/{len(todo)}] {m['tile_id']} ERROR {m['error']}", flush=True)
            else:
                print(
                    f"[{k}/{len(todo)}] {m['tile_id']} {m['split']} {m['seconds']}s "
                    f"valid {m['valid_fraction']:.2f} elapsed {time.time() - t0:.0f}s",
                    flush=True,
                )
    if errors:
        (out / "build_errors.json").write_text(json.dumps(errors, indent=1), newline="\n")

    done = {p.stem: json.loads(p.read_text()) for p in (out / "meta").glob("*.json")}
    (out / "splits").mkdir(exist_ok=True)
    for sp in ("train", "val", "test"):
        ids = sorted(t for t, m in done.items() if m["split"] == sp)
        (out / "splits" / f"{sp}.txt").write_text(
            "\n".join(f"{t}.npz" for t in ids) + "\n", newline="\n"
        )
    train_ids = sorted(t for t, m in done.items() if m["split"] == "train")
    if train_ids and not args.limit:
        (out / "norm_stats.json").write_text(
            json.dumps(norm_stats(out, train_ids), indent=1), newline="\n"
        )
    print(f"done: {len(done)} tiles built, {len(errors)} errors", flush=True)


if __name__ == "__main__":
    main()
