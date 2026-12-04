"""Download open layers for one area and build 10 m soft labels.

    python scripts/build_area.py --config <area config>

Used by scripts/build_zones.py for each routing zone (configs/routing/zones_data.yaml via the
zones notebook); `build(cfg)` is the entry point.

Writes to out_dir:
  s2_10m.tif        10 Sentinel-2 bands + NDVI + clear-observation count
  heights_2m.tif    building presence, building height, canopy height, OSM water
  labels_10m.tif    4 class fractions + valid mask
  summary.json      sources used, scene ids, class shares, timings
  quicklook.png     RGB, labels and heights side by side
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from solar_shade_router.geo import Grid, write_geotiff
from solar_shade_router.labels import CLASSES, make_soft_labels
from solar_shade_router.osm import clip_extract, water_mask_from_xml
from solar_shade_router.sources import (
    S2_BANDS,
    ndvi,
    read_canopy_height,
    read_open_buildings,
    read_sentinel2_composite,
)


def quicklook(path: Path, rgb, labels, valid, bheight, chm) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hard = np.where(valid, labels.argmax(0), -1).astype(float)
    hard[hard < 0] = np.nan
    from matplotlib.colors import ListedColormap

    # Okabe-Ito colours (colourblind-safe): tree green, building vermillion,
    # impervious grey, water/low-veg blue
    cmap = ListedColormap(["#009E73", "#D55E00", "#999999", "#0072B2"])
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.4), constrained_layout=True)
    ax[0].imshow(np.clip(rgb / 0.25, 0, 1))
    ax[0].set_title("Sentinel-2 median RGB (10 m)")
    im = ax[1].imshow(hard, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax[1], ticks=range(4), fraction=0.046)
    cb.ax.set_yticklabels(CLASSES)
    ax[1].set_title("Automatic label, majority class (10 m)")
    for a, data, title in [
        (ax[2], bheight, "Open Buildings height (m, 2 m grid)"),
        (ax[3], chm, "Meta/WRI canopy height (m, 2 m grid)"),
    ]:
        im = a.imshow(data, cmap="viridis", vmin=0, vmax=30)
        fig.colorbar(im, ax=a, fraction=0.046)
        a.set_title(title)
    for a in ax:
        a.set_axis_off()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build(cfg: dict) -> dict:
    """Build all layers for one area (cfg as built per zone by scripts/build_zones.py).
    Also used per routing zone by scripts/build_zones.py. Returns the summary."""
    out = Path(cfg["out_dir"])
    cache = Path(cfg["cache_dir"])
    out.mkdir(parents=True, exist_ok=True)
    g10 = Grid.from_lonlat_bbox(tuple(cfg["bbox"]), res=10.0)
    g2 = g10.scaled(2.0)
    timings: dict[str, float] = {}
    layers = out / "layers"
    layers.mkdir(exist_ok=True)

    def cached(name, fn):
        """Run fn once and keep its result in out_dir/layers, so reruns skip downloads."""
        arr_f, meta_f = layers / f"{name}.npz", layers / f"{name}.json"
        if arr_f.exists() and meta_f.exists():
            print(f"[{name}] cached", flush=True)
            res = json.loads(meta_f.read_text())
            res.update(dict(np.load(arr_f)))
            return res
        t = time.time()
        print(f"[{name}] downloading ...", flush=True)
        res = fn()
        timings[f"{name}_s"] = round(time.time() - t, 1)
        arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(arr_f, **arrays)
        meta_f.write_text(json.dumps({k: v for k, v in res.items() if k not in arrays}))
        print(f"[{name}] done in {timings[f'{name}_s']} s", flush=True)
        return res

    s2 = cached(
        "sentinel2",
        lambda: read_sentinel2_composite(
            g10,
            cfg["s2_start"],
            cfg["s2_end"],
            cfg["s2_max_scene_cloud"],
            cfg["s2_min_clear"],
            cfg.get("s2_max_scenes"),
        ),
    )
    ob = cached("open_buildings", lambda: read_open_buildings(g2, cfg["year"], cache))
    chm = cached("canopy", lambda: read_canopy_height(g2, cache))
    osm_xml = out / "osm_clip.osm"

    def osm_water():
        counts = {}
        if not osm_xml.exists():
            counts = clip_extract(cfg["osm_pbf"], tuple(cfg["bbox"]), osm_xml)
        return {
            "water": water_mask_from_xml(osm_xml, g2),
            "clip_counts": counts,
            "osm_pbf": cfg["osm_pbf"],
        }

    water = cached("osm_water", osm_water)["water"]

    nd = ndvi(s2["reflectance"])
    labels, valid = make_soft_labels(
        ob["presence"], chm["canopy_height"], water, nd, factor=5, **cfg["labels"]
    )

    write_geotiff(
        out / "s2_10m.tif",
        np.concatenate([s2["reflectance"], nd[None], s2["clear_count"][None].astype(np.float32)]),
        g10,
        S2_BANDS + ["NDVI", "clear_count"],
    )
    write_geotiff(
        out / "heights_2m.tif",
        np.stack([ob["presence"], ob["height"], chm["canopy_height"], water]),
        g2,
        ["building_presence", "building_height_m", "canopy_height_m", "osm_water"],
    )
    write_geotiff(
        out / "labels_10m.tif",
        np.concatenate([labels, valid[None].astype(np.float32)]),
        g10,
        [f"frac_{c}" for c in CLASSES] + ["valid"],
    )
    rgb = np.moveaxis(s2["reflectance"][[2, 1, 0]], 0, -1)
    quicklook(out / "quicklook.png", rgb, labels, valid, ob["height"], chm["canopy_height"])

    v = valid.sum()
    summary = {
        "config": cfg,
        "grid_10m": {"crs": g10.crs, "bounds": g10.bounds, "shape": [g10.height, g10.width]},
        "n_scenes": len(s2["scenes"]),
        "scenes": s2["scenes"],
        "clear_count_median": float(np.median(s2["clear_count"])),
        "open_buildings_tiles": ob["urls"],
        "canopy_tiles": chm["tiles"],
        "canopy_imagery_dates": chm["imagery_dates"],
        "valid_fraction": float(v / valid.size),
        "class_share_valid": {
            c: float(labels[i][valid].sum() / max(v, 1)) for i, c in enumerate(CLASSES)
        },
        "osm_water_fraction_2m": float(water.mean()),
        "timings": timings,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), newline="\n")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in [
                    "n_scenes",
                    "valid_fraction",
                    "class_share_valid",
                    "canopy_imagery_dates",
                    "timings",
                ]
            },
            indent=2,
        )
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    build(yaml.safe_load(Path(ap.parse_args().config).read_text()))


if __name__ == "__main__":
    main()
