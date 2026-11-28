"""OSM walking network with hourly sunlit fractions on every edge."""

from __future__ import annotations

import networkx as nx
import numpy as np

from .geo import Grid
from .routing import sample_sunlit_fraction


def load_walk_graph(lonlat_bbox: tuple[float, float, float, float], crs: str) -> nx.MultiDiGraph:
    """OSM pedestrian network (osmnx network_type='walk'), projected to `crs`.

    bbox is (west, south, east, north), the (left, bottom, right, top) order osmnx 2.x expects.
    """
    import osmnx as ox

    G = ox.graph_from_bbox(lonlat_bbox, network_type="walk", simplify=True)
    return ox.project_graph(G, to_crs=crs)


def _edge_xy(G: nx.MultiDiGraph, u, v, data) -> np.ndarray:
    if "geometry" in data:
        return np.asarray(data["geometry"].coords)
    return np.array([[G.nodes[u]["x"], G.nodes[u]["y"]], [G.nodes[v]["x"], G.nodes[v]["y"]]])


def xy_to_rc(xy: np.ndarray, grid: Grid) -> np.ndarray:
    """Projected (x, y) metres to fractional (row, col) on the grid."""
    col = (xy[:, 0] - grid.left) / grid.res
    row = (grid.top - xy[:, 1]) / grid.res
    return np.stack([row, col], axis=1)


def attach_sunlit(
    G: nx.MultiDiGraph,
    shade: np.ndarray,
    grid: Grid,
    attr: str,
    spacing_m: float = 5.0,
    buffer_m: float = 3.0,
) -> None:
    """Set edge attribute `attr` = mean sunlit fraction (1 - shade) along the edge.

    Points every spacing_m metres; each averages a square window of about
    2 * buffer_m + 1 pixel side, so one shaded pixel does not decide a street.
    """
    spacing_px = spacing_m / grid.res
    buffer_px = max(0, int(round(buffer_m / grid.res)))
    for u, v, d in G.edges(data=True):
        rc = xy_to_rc(_edge_xy(G, u, v, d), grid)
        d[attr] = sample_sunlit_fraction(rc, shade, spacing_px, buffer_px)
