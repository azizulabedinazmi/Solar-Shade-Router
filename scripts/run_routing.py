"""Routing experiments for H3 to H6 (PLAN.md section 6.1), one or more zones.

    python scripts/run_routing.py --config configs/routing/experiment.yaml
        --zones-dir <built zones> --weather-dir <weather> --runs <U-Net results dirs ...>
        --checkpoints <roots ...> --norm-stats <strat_norm_stats.json> --out <dir>

Per zone writes <out>/<zone>_routes.csv (one row per pair, day, hour, variant, a),
<out>/<zone>_jaccard.csv (H4) and <out>/<zone>_meta.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import rasterio
import torch
import yaml
from pyproj import Transformer

from solar_shade_router.geo import Grid
from solar_shade_router.infer import ensemble_probs, load_checkpoint_model
from solar_shade_router.network import EdgeSampler, street_mask
from solar_shade_router.osm import walk_graph_from_xml
from solar_shade_router.routing import edge_cost
from solar_shade_router.shadow import shade_fraction
from solar_shade_router.solar import DHAKA_TZ, sun_position
from solar_shade_router.weather import multiplier_at


def read_tif(path: Path):
    with rasterio.open(path) as ds:
        bands = {d: ds.read(i + 1) for i, d in enumerate(ds.descriptions)}
        t = ds.transform
        grid = Grid(ds.crs.to_string(), t.c, t.f, t.a, ds.width, ds.height)
    return bands, grid


def route(G, s, t, attr: str | None, a: float, w: float):
    """Lowest-cost node path and its (length, sunlit length) under attribute `attr`."""
    if attr is None or a == 1.0:

        def wt(u, v, d):
            return min(e["length"] for e in d.values())
    else:

        def wt(u, v, d):
            return min(edge_cost(e["length"], e[attr], a, w) for e in d.values())

    return nx.shortest_path(G, s, t, weight=wt)


def path_stats(G, path, attr):
    length = sunlit = 0.0
    for u, v in zip(path[:-1], path[1:], strict=True):
        e = min(G.get_edge_data(u, v).values(), key=lambda e: e["length"])
        length += e["length"]
        sunlit += e["length"] * e[attr]
    return length, sunlit


def block_max(arr: np.ndarray, f: int) -> np.ndarray:
    """Maximum over f x f blocks (heights for the 10 m shadow ablation)."""
    h, w = arr.shape
    return arr.reshape(h // f, f, w // f, f).max(axis=(1, 3))


def edge_set(path):
    return {frozenset((u, v)) for u, v in zip(path[:-1], path[1:], strict=True)}


def build_buildings(zdir, grid2, cfg, seg_models, norm_stats, device, meta):
    h, _ = read_tif(zdir / "heights_2m.tif")
    presence = np.nan_to_num(h["building_presence"])
    ob_building = presence >= cfg["shadow"]["building_presence_min"]
    b_h = np.where(ob_building, np.nan_to_num(h["building_height_m"]), 0.0).astype(np.float32)
    chm = np.nan_to_num(h["canopy_height_m"])
    out = {"ob": (ob_building, b_h)}
    if seg_models:
        s2, g10 = read_tif(zdir / "s2_10m.tif")
        image = np.stack([s2[k] for k in list(s2)[:11]])  # 10 bands + NDVI, as in tiles
        probs = ensemble_probs(seg_models, image, norm_stats, device)
        seg_bld10 = np.nan_to_num(probs).argmax(0) == 1
        f = int(round(g10.res / grid2.res))
        ob_any10 = ob_building.reshape(g10.height, f, g10.width, f).any(axis=(1, 3))
        new10 = seg_bld10 & ~ob_any10
        new2 = np.repeat(np.repeat(new10, f, 0), f, 1)
        med = float(np.median(b_h[ob_building])) if ob_building.any() else 0.0
        bld = ob_building | new2
        b_h2 = np.where(new2, med, b_h).astype(np.float32)
        out["seg"] = (bld, b_h2)
        meta["seg_update"] = {
            "cells_10m_added": int(new10.sum()),
            "share_of_area_added": float(new2.mean()),
            "median_height_used_m": med,
            "ob_building_share": float(ob_building.mean()),
        }
    return out, chm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--zones-dir", required=True)
    ap.add_argument("--weather-dir", required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="U-Net results dirs for the update")
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--norm-stats", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zones", nargs="*", help="subset (default: all in zones file)")
    ap.add_argument("--max-days", type=int, default=None, help="debug only")
    ap.add_argument("--max-pairs", type=int, default=None, help="debug only")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zones = yaml.safe_load(Path(cfg["zones_file"]).read_text())
    wdir = Path(a.weather_dir)
    weather = pd.read_csv(wdir / "hourly.csv", parse_dates=["time"])
    days = json.loads((wdir / "hot_days.json").read_text())["hot_days"][: a.max_days]
    hours = cfg["hours"]
    sc = cfg["shadow"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_models = [
        load_checkpoint_model(Path(r), [Path(c) for c in a.checkpoints], device) for r in a.runs
    ]
    if cfg["segmentation_update"] and len(seg_models) != cfg["expected_seg_models"]:
        raise SystemExit(f"need {cfg['expected_seg_models']} U-Net runs, got {len(seg_models)}")

    for zname, z in zones.items():
        if a.zones and zname not in a.zones:
            continue
        t0 = time.time()
        zdir = Path(a.zones_dir) / zname
        meta = {"zone": zname, "days": days, "hours": hours}
        _, grid2 = read_tif(zdir / "heights_2m.tif")
        variants_b, chm = build_buildings(
            zdir,
            grid2,
            cfg,
            seg_models if cfg["segmentation_update"] else [],
            a.norm_stats,
            device,
            meta,
        )
        G = walk_graph_from_xml(zdir / "osm_clip.osm", grid2.crs)
        x0, y0, x1, y1 = grid2.bounds
        keep = [
            n
            for n, d in G.nodes(data=True)
            if x0 + 10 < d["x"] < x1 - 10 and y0 + 10 < d["y"] < y1 - 10
        ]
        G = G.subgraph(keep).copy()
        G = G.subgraph(max(nx.weakly_connected_components(G), key=len)).copy()
        meta["graph"] = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges()}

        street = street_mask(G, grid2, sc["street_width_m"])
        main_key = "seg" if cfg["segmentation_update"] else "ob"
        layers = {}
        for key, (bld, bh) in variants_b.items():
            bld_c = bld & ~street
            bh_c = np.where(street, 0.0, bh).astype(np.float32)
            th = np.where((chm >= sc["tree_min_height_m"]) & ~bld, chm, 0.0).astype(np.float32)
            layers[key] = (bld_c, bh_c, th)
        samplers = {
            k: EdgeSampler(G, grid2, ~layers[k][0], sc["sample_spacing_m"], sc["sample_buffer_m"])
            for k in layers
        }
        bld_m, bh_m, th_m = layers[main_key]
        f10 = 5  # 2 m -> 10 m
        bh10, th10 = block_max(bh_m, f10), block_max(th_m, f10)
        static_shade = (th_m > 0).astype(np.float32) * (1 - sc["tree_transmissivity"])

        # OD pairs (PLAN 6.1): seed 2026, nodes >= 300 m inside the zone box
        tr = Transformer.from_crs("EPSG:4326", grid2.crs, always_xy=True)
        zx0, zy0 = tr.transform(z["bbox"][0], z["bbox"][1])
        zx1, zy1 = tr.transform(z["bbox"][2], z["bbox"][3])
        mgn = cfg["od"]["inner_margin_m"]
        cand = [
            (n, d["x"], d["y"])
            for n, d in G.nodes(data=True)
            if zx0 + mgn < d["x"] < zx1 - mgn and zy0 + mgn < d["y"] < zy1 - mgn
        ]
        rng = np.random.default_rng(cfg["od"]["seed"])
        pairs, tries = [], 0
        while len(pairs) < cfg["od"]["n_pairs"] and tries < 200 * cfg["od"]["n_pairs"]:
            tries += 1
            i, j = rng.integers(len(cand), size=2)
            dist = float(np.hypot(cand[i][1] - cand[j][1], cand[i][2] - cand[j][2]))
            if cfg["od"]["min_dist_m"] <= dist <= cfg["od"]["max_dist_m"] and nx.has_path(
                G, cand[i][0], cand[j][0]
            ):
                pairs.append((cand[i][0], cand[j][0], dist))
        pairs = pairs[: a.max_pairs]
        meta["pairs"] = len(pairs)
        shortest = [route(G, s, t, None, 1.0, 0.0) for s, t, _ in pairs]

        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        lon, lat = Transformer.from_crs(grid2.crs, "EPSG:4326", always_xy=True).transform(cx, cy)
        rows, jac = [], []
        for day in days:
            times = pd.DatetimeIndex([pd.Timestamp(f"{day} {h}", tz=DHAKA_TZ) for h in hours])
            sun = sun_position(times, lat, lon)
            routes_full = {}
            for hh, (_, srow) in zip(hours, sun.iterrows(), strict=True):
                el, az = float(srow.elevation), float(srow.azimuth)
                w = multiplier_at(weather, day, hh)
                maps = {
                    "full": (
                        main_key,
                        shade_fraction(
                            bh_m,
                            th_m,
                            2.0,
                            el,
                            az,
                            sc["tree_transmissivity"],
                            sc["z0_m"],
                            sc["max_distance_m"],
                        ),
                    ),
                    "buildings_only": (
                        main_key,
                        shade_fraction(
                            bh_m,
                            np.zeros_like(th_m),
                            2.0,
                            el,
                            az,
                            1.0,
                            sc["z0_m"],
                            sc["max_distance_m"],
                        ),
                    ),
                    "static_canopy": (main_key, static_shade),
                    "coarse_10m": (
                        main_key,
                        np.repeat(
                            np.repeat(
                                shade_fraction(
                                    bh10,
                                    th10,
                                    10.0,
                                    el,
                                    az,
                                    sc["tree_transmissivity"],
                                    sc["z0_m"],
                                    sc["max_distance_m"],
                                ),
                                f10,
                                0,
                            ),
                            f10,
                            1,
                        ),
                    ),
                }
                if "ob" in layers and main_key == "seg":
                    bo, bho, tho = layers["ob"]
                    maps["no_seg_update"] = (
                        "ob",
                        shade_fraction(
                            bho,
                            tho,
                            2.0,
                            el,
                            az,
                            sc["tree_transmissivity"],
                            sc["z0_m"],
                            sc["max_distance_m"],
                        ),
                    )
                # `variants` limits what is routed (e.g. H8: main only); default = all
                wanted = cfg.get("variants")
                if wanted:
                    maps = {k: v for k, v in maps.items() if k in wanted}
                for var, (lk, shade) in maps.items():
                    samplers[lk].attach(G, shade, f"s_{var}")
                runs = [(var, 2.0, w) for var in maps]
                if not wanted or "weather_off" in wanted:
                    runs += [("weather_off", 2.0, 1.0)]
                if hh == cfg.get("pareto_hour"):
                    runs += [("full", av, w) for av in cfg["aversion_sweep"] if av != 2.0]
                for var, av, ww in runs:
                    attr = "s_full" if var == "weather_off" else f"s_{var}"
                    for pid, ((s, t, dist), sp) in enumerate(zip(pairs, shortest, strict=True)):
                        p = sp if av == 1.0 else route(G, s, t, attr, av, ww)
                        sl, ss = path_stats(G, sp, attr)
                        rl, rs = path_stats(G, p, attr)
                        rows.append((zname, pid, day, hh, var, av, ww, el, dist, sl, ss, rl, rs))
                        if var == "full" and av == 2.0 and hh in (cfg.get("h4_hours") or []):
                            routes_full[(pid, hh)] = edge_set(p)
            if cfg.get("h4_hours"):  # H4 needs both hours; H8 runs one hour only
                h_a, h_b = cfg["h4_hours"]
                for pid in range(len(pairs)):
                    ea, eb = routes_full[(pid, h_a)], routes_full[(pid, h_b)]
                    jac.append((zname, pid, day, len(ea & eb) / max(len(ea | eb), 1)))
            print(f"  {zname} {day} done ({time.time() - t0:.0f}s)", flush=True)

        cols = [
            "zone",
            "pair",
            "day",
            "hour",
            "variant",
            "aversion",
            "w",
            "sun_elevation",
            "straight_m",
            "short_len",
            "short_sun",
            "route_len",
            "route_sun",
        ]
        pd.DataFrame(rows, columns=cols).to_csv(
            out / f"{zname}_routes.csv", index=False, lineterminator="\n"
        )
        pd.DataFrame(jac, columns=["zone", "pair", "day", "jaccard_0900_1500"]).to_csv(
            out / f"{zname}_jaccard.csv", index=False, lineterminator="\n"
        )
        meta["seconds"] = round(time.time() - t0, 1)
        (out / f"{zname}_meta.json").write_text(json.dumps(meta, indent=2), newline="\n")
        print(f"==== {zname}: {len(rows)} rows, {meta['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
