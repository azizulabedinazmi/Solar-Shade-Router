"""Shade-routing pilot: real heights + real OSM walk network for one area.

    python scripts/route_pilot.py --config configs/routing/pilot_old_dhaka.yaml

Steps
1. Building obstacles = Open Buildings height where presence >= threshold.
   Tree obstacles = canopy height >= tree_min_height, not on buildings.
2. For each time: sun position (pvlib) -> shade fraction on the 2 m grid.
3. Every walk edge gets its sunlit fraction (open-ground pixels only).
4. Random OD pairs: shortest route vs shade-aware route (aversion a, weather w).
5. Writes per-pair CSV, metrics.json and a figure to results/<name>/<run>/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml

from solar_shade_router.geo import Grid
from solar_shade_router.network import attach_sunlit, street_mask
from solar_shade_router.osm import walk_graph_from_xml
from solar_shade_router.routing import path_metrics, shade_route
from solar_shade_router.runlog import RunLogger
from solar_shade_router.shadow import shade_fraction
from solar_shade_router.solar import DHAKA_TZ, sun_position
from solar_shade_router.utils import set_seed


def load_heights(area_dir: Path, presence_min: float, tree_min: float):
    with rasterio.open(area_dir / "heights_2m.tif") as ds:
        names = list(ds.descriptions)
        a = {n: ds.read(i + 1) for i, n in enumerate(names)}
        t = ds.transform
        grid = Grid(ds.crs.to_string(), t.c, t.f, t.a, ds.width, ds.height)
    building = np.nan_to_num(a["building_presence"]) >= presence_min
    b_h = np.where(building, np.nan_to_num(a["building_height_m"]), 0.0).astype(np.float32)
    chm = np.nan_to_num(a["canopy_height_m"])
    t_h = np.where((chm >= tree_min) & ~building, chm, 0.0).astype(np.float32)
    return grid, b_h, t_h, building


def edge_set(path) -> set:
    return {tuple(sorted((u, v), key=str)) for u, v in zip(path[:-1], path[1:], strict=True)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def sample_od(G, grid: Grid, n, dmin, dmax, margin, rng):
    x0, y0, x1, y1 = grid.bounds
    nodes = [
        (k, d["x"], d["y"])
        for k, d in G.nodes(data=True)
        if x0 + margin < d["x"] < x1 - margin and y0 + margin < d["y"] < y1 - margin
    ]
    ids = np.array([k for k, _, _ in nodes])
    xy = np.array([[x, y] for _, x, y in nodes])
    pairs, tries = [], 0
    while len(pairs) < n and tries < 100 * n:
        tries += 1
        i, j = rng.integers(len(ids), size=2)
        d = float(np.hypot(*(xy[i] - xy[j])))
        if dmin <= d <= dmax:
            pairs.append((ids[i].item(), ids[j].item(), d))
    return pairs


def figure(path, shade, grid, G, short, cool, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    x0, y0, x1, y1 = grid.bounds
    ax.imshow(shade, cmap="Greys", vmin=0, vmax=1, extent=(x0, x1, y0, y1), alpha=0.8)
    for p, col, lab in [(short, "#D55E00", "shortest"), (cool, "#0072B2", "shade-aware")]:
        xs = [G.nodes[n]["x"] for n in p]
        ys = [G.nodes[n]["y"] for n in p]
        ax.plot(xs, ys, color=col, lw=2.5, label=lab)
    ax.set_title(title)
    ax.set_xlabel("UTM 46N easting (m)")
    ax.set_ylabel("UTM 46N northing (m)")
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    area = Path(cfg["area_dir"])
    sc, nc, oc = cfg["shadow"], cfg["network"], cfg["od"]

    grid, b_h, t_h, building = load_heights(
        area, sc["building_presence_min"], sc["tree_min_height_m"]
    )
    G = walk_graph_from_xml(area / "osm_clip.osm", grid.crs)
    print(f"graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges", flush=True)
    carve = {}
    if nc.get("carve_streets", False):
        # Lanes narrower than the building data's resolution: make them open ground.
        # Tree canopy over streets is kept (overhanging trees do shade the street).
        street = street_mask(G, grid, nc["street_width_m"])
        carve = {
            "street_pixels_share": float(street.mean()),
            "street_pixels_that_were_building": float((street & building).sum() / street.sum()),
        }
        print(f"carving streets: {carve}", flush=True)
        building = building & ~street
        b_h = np.where(street, 0.0, b_h).astype(np.float32)

    times = pd.DatetimeIndex(
        [pd.Timestamp(f"{cfg['date']} {t}", tz=DHAKA_TZ) for t in cfg["times"]]
    )
    sun = sun_position(times, 23.72, 90.40)  # pilot area centre
    shades, keys = {}, []
    for t, row in sun.iterrows():
        key = f"sun_{t:%H%M}"
        keys.append(key)
        shades[key] = shade_fraction(
            b_h,
            t_h,
            grid.res,
            row.elevation,
            row.azimuth,
            sc["tree_transmissivity"],
            sc["z0_m"],
            sc["max_distance_m"],
        )
        attach_sunlit(G, shades[key], grid, key, nc["spacing_m"], nc["buffer_m"], ~building)
        open_shade = float(shades[key][~building].mean())
        print(
            f"{key}: elev {row.elevation:.1f}, az {row.azimuth:.1f}, "
            f"open-ground shade {open_shade:.3f}",
            flush=True,
        )

    pairs = sample_od(
        G, grid, oc["n_pairs"], oc["min_dist_m"], oc["max_dist_m"], oc["inner_margin_m"], rng
    )
    rows, paths = [], {}
    w, a = cfg["weather_w"], cfg["aversion"]
    for pid, (s, t, d) in enumerate(pairs):
        for key in keys:
            short = shade_route(G, s, t, key, aversion=1.0, w=w)
            cool = shade_route(G, s, t, key, aversion=a, w=w)
            ms, mc = path_metrics(G, short, key), path_metrics(G, cool, key)
            paths[(pid, key)] = (short, cool)
            rows.append(
                {
                    "pair": pid,
                    "time": key,
                    "straight_m": d,
                    "short_len": ms["length_m"],
                    "short_sun": ms["sunlit_m"],
                    "cool_len": mc["length_m"],
                    "cool_sun": mc["sunlit_m"],
                    "sun_reduction_pct": 100 * (1 - mc["sunlit_m"] / ms["sunlit_m"])
                    if ms["sunlit_m"] > 0
                    else 0.0,
                    "detour_pct": 100 * (mc["length_m"] / ms["length_m"] - 1),
                }
            )
    df = pd.DataFrame(rows)

    # H4-style check: does the shade-aware route change between morning and afternoon?
    j = [
        jaccard(edge_set(paths[(p, keys[0])][1]), edge_set(paths[(p, keys[2])][1]))
        for p in range(len(pairs))
    ]

    # Pareto sweep at 15:00
    pareto = []
    k15 = keys[2]
    for av in cfg["aversion_sweep"]:
        red, det = [], []
        for pid, (s, t, _) in enumerate(pairs):
            short = paths[(pid, k15)][0]
            cool = shade_route(G, s, t, k15, aversion=av, w=w)
            ms, mc = path_metrics(G, short, k15), path_metrics(G, cool, k15)
            red.append(100 * (1 - mc["sunlit_m"] / ms["sunlit_m"]) if ms["sunlit_m"] > 0 else 0)
            det.append(100 * (mc["length_m"] / ms["length_m"] - 1))
        pareto.append(
            {
                "aversion": av,
                "median_sun_reduction_pct": float(np.median(red)),
                "median_detour_pct": float(np.median(det)),
            }
        )

    per_time = {
        k: {
            "median_sun_reduction_pct": float(g.sun_reduction_pct.median()),
            "iqr_sun_reduction_pct": [float(g.sun_reduction_pct.quantile(q)) for q in (0.25, 0.75)],
            "median_detour_pct": float(g.detour_pct.median()),
            "median_short_sunlit_share": float((g.short_sun / g.short_len).median()),
        }
        for k, g in df.groupby("time", sort=False)
    }
    metrics = {
        "note": "PILOT ONLY, not paper results",
        "graph_nodes": G.number_of_nodes(),
        "graph_edges": G.number_of_edges(),
        "street_carving": carve,
        "n_pairs": len(pairs),
        "aversion": a,
        "weather_w": w,
        "per_time": per_time,
        "route_change_0900_vs_1500": {
            "median_jaccard": float(np.median(j)),
            "share_pairs_jaccard_below_0.7": float(np.mean(np.array(j) < 0.7)),
        },
        "pareto_1500": pareto,
        "sun": {
            k: {"elevation": float(r.elevation), "azimuth": float(r.azimuth)}
            for k, (_, r) in zip(keys, sun.iterrows(), strict=True)
        },
    }
    logger = RunLogger("results", cfg["name"], cfg, cfg["seed"])
    df.to_csv(logger.dir / "pairs.csv", index=False)
    # Example figure: the pair with the largest 15:00 sun reduction
    best = df[df.time == k15].sort_values("sun_reduction_pct").iloc[-1]
    s_p, c_p = paths[(int(best.pair), k15)]
    figure(
        logger.dir / "example_1500.png",
        shades[k15],
        grid,
        G,
        s_p,
        c_p,
        f"Pilot pair {int(best.pair)} at 15:00: sun -{best.sun_reduction_pct:.0f}%, "
        f"detour +{best.detour_pct:.0f}% (shade shown dark)",
    )
    logger.finish(metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
