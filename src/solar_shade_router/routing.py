"""Shade-aware shortest paths on a walking graph.

Edge cost for hour h:

    cost_e = length_e * (1 + (a - 1) * w * s_e(h))

  s_e(h)  sunlit fraction of the edge at hour h (0 = fully shaded, 1 = fully sunny)
  a >= 1  sun aversion: a sunny metre "feels" a times longer than a shaded one
  w       weather multiplier in [0, 1] (weather.weather_multiplier)

a = 1 or w = 0 gives the plain shortest path. This is the same idea as the
experienced-length model in CoolWalks (Wolf et al. 2025), with w added so the
router relaxes when it is cool or overcast.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import networkx as nx
import numpy as np


def edge_cost(length: float, sunlit: float, aversion: float, w: float) -> float:
    if aversion < 1:
        raise ValueError("aversion must be >= 1")
    return length * (1.0 + (aversion - 1.0) * w * sunlit)


def shade_route(
    G: nx.Graph,
    source: Hashable,
    target: Hashable,
    sunlit_attr: str,
    aversion: float,
    w: float,
    length_attr: str = "length",
) -> list:
    """Lowest-cost path. Edges need `length_attr` (m) and `sunlit_attr` in [0, 1]."""

    def weight(u, v, d):
        # MultiGraph passes a dict of parallel edges; take the cheapest one
        if G.is_multigraph():
            return min(edge_cost(e[length_attr], e[sunlit_attr], aversion, w) for e in d.values())
        return edge_cost(d[length_attr], d[sunlit_attr], aversion, w)

    return nx.shortest_path(G, source, target, weight=weight)


def path_metrics(
    G: nx.Graph, path: Sequence, sunlit_attr: str, length_attr: str = "length"
) -> dict[str, float]:
    """Total length and sunlit length (m) of a node path."""
    length = sunlit = 0.0
    for u, v in zip(path[:-1], path[1:], strict=True):
        d = G.get_edge_data(u, v)
        if G.is_multigraph():
            d = min(d.values(), key=lambda e: e[length_attr])
        length += d[length_attr]
        sunlit += d[length_attr] * d[sunlit_attr]
    return {"length_m": length, "sunlit_m": sunlit}


def sample_sunlit_fraction(
    line_rc: np.ndarray,
    shade: np.ndarray,
    spacing_px: float,
    buffer_px: int = 1,
    open_ground: np.ndarray | None = None,
) -> float:
    """Mean sunlit value (1 - shade) along a polyline in raster (row, col) coordinates.

    Points are placed every `spacing_px` along the line; each point averages a
    (2*buffer_px+1)^2 window so a street is not judged by one pixel.
    If `open_ground` (bool) is given, only those pixels are averaged: a roof next
    to the street is "shaded" at head height but nobody walks there. A window with
    no open ground falls back to its centre pixel.
    """
    line_rc = np.asarray(line_rc, dtype=float)
    seg = np.diff(line_rc, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    total = seg_len.sum()
    if total == 0:
        pts = line_rc[:1]
    else:
        dist = np.arange(0.0, total + 1e-9, spacing_px)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        pts = np.stack([np.interp(dist, cum, line_rc[:, i]) for i in range(2)], axis=1)
    h, w = shade.shape
    vals = []
    for r, c in np.rint(pts).astype(int):
        r0, r1 = max(0, r - buffer_px), min(h, r + buffer_px + 1)
        c0, c1 = max(0, c - buffer_px), min(w, c + buffer_px + 1)
        if r0 < r1 and c0 < c1:
            win = shade[r0:r1, c0:c1]
            if open_ground is not None:
                ok = open_ground[r0:r1, c0:c1]
                if ok.any():
                    win = win[ok]
                elif 0 <= r < h and 0 <= c < w:
                    win = shade[r, c]
            vals.append(1.0 - float(np.mean(win)))
    return float(np.mean(vals)) if vals else 1.0
