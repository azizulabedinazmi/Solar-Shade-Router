"""Synthetic-city demo used by the smoke test and `ssr demo`.

Builds a 400 m x 400 m toy neighbourhood (2 m pixels): a street grid, random
building heights in each block, and a tree row along one street. It then casts
shadows for three hours of a Dhaka hot-season day and compares the shortest
route with the shade-aware route. Nothing here is real data; it exists to check
that the pieces fit together.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .routing import path_metrics, sample_sunlit_fraction, shade_route
from .runlog import RunLogger
from .shadow import shade_fraction
from .solar import DHAKA_TZ, sun_position
from .utils import set_seed

DHAKA_LAT, DHAKA_LON = 23.8103, 90.4125  # central Dhaka, used only to get realistic sun angles


def synthetic_city(seed: int = 0, size: int = 200, block: int = 20, margin: int = 3):
    rng = np.random.default_rng(seed)
    buildings = np.zeros((size, size), dtype=np.float32)
    canopy = np.zeros((size, size), dtype=np.float32)
    for r0 in range(0, size - block + 1, block):
        for c0 in range(0, size - block + 1, block):
            buildings[r0 + margin : r0 + block - margin, c0 + margin : c0 + block - margin] = (
                rng.uniform(6, 40)
            )
    # Tree row (8 m crowns) along the south side of the street at row 100
    canopy[101:103, :] = 8.0
    nodes = list(range(0, size, block))
    G = nx.grid_2d_graph(len(nodes), len(nodes))
    G = nx.relabel_nodes(G, {(i, j): (nodes[i], nodes[j]) for i, j in G.nodes})
    return buildings, canopy, G


def run_demo(
    results_dir: str | Path = "results",
    seed: int = 0,
    date: str = "2025-04-20",
    hours: tuple[int, ...] = (9, 12, 15),
    aversion: float = 3.0,
    tree_transmissivity: float = 0.1,
    log: bool = True,
) -> dict:
    """tree_transmissivity here is a placeholder for the demo only, not a cited value."""
    set_seed(seed)
    pixel = 2.0
    buildings, canopy, G = synthetic_city(seed)
    times = pd.DatetimeIndex([pd.Timestamp(f"{date} {h:02d}:00", tz=DHAKA_TZ) for h in hours])
    sun = sun_position(times, DHAKA_LAT, DHAKA_LON)

    src, dst = (0, 0), (180, 180)
    out: dict = {"hours": {}}
    for t, row in sun.iterrows():
        key = f"sunlit_{t.hour:02d}"
        shade = shade_fraction(
            buildings, canopy, pixel, row.elevation, row.azimuth, tree_transmissivity
        )
        for u, v, d in G.edges(data=True):
            d["length"] = pixel * float(np.hypot(u[0] - v[0], u[1] - v[1]))
            d[key] = sample_sunlit_fraction(np.array([u, v]), shade, spacing_px=2.5)
        short = shade_route(G, src, dst, key, aversion=1.0, w=1.0)
        cool = shade_route(G, src, dst, key, aversion=aversion, w=1.0)
        ms, mc = path_metrics(G, short, key), path_metrics(G, cool, key)
        out["hours"][t.hour] = {
            "sun_elevation_deg": round(float(row.elevation), 2),
            "sun_azimuth_deg": round(float(row.azimuth), 2),
            "shortest": ms,
            "shade_aware": mc,
            "sunlit_reduction_pct": 100 * (1 - mc["sunlit_m"] / ms["sunlit_m"])
            if ms["sunlit_m"] > 0
            else 0.0,
            "detour_pct": 100 * (mc["length_m"] / ms["length_m"] - 1),
        }
    if log:
        cfg = {
            "seed": seed,
            "date": date,
            "hours": list(hours),
            "aversion": aversion,
            "tree_transmissivity": tree_transmissivity,
            "note": "synthetic demo",
        }
        logger = RunLogger(results_dir, "smoke_demo", cfg, seed)
        out["run_dir"] = str(logger.finish(out))
    return out
