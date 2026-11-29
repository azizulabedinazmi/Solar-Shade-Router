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


def street_mask(G: nx.MultiDiGraph, grid: Grid, width_m: float = 3.0) -> np.ndarray:
    """Boolean raster of walkable street corridors (edges buffered to width_m).

    Building data has about 4 m effective resolution, so narrow lanes in dense
    areas can fall inside building footprints. Carving these corridors out of the
    building layer before shadow casting keeps lanes as open ground, shaded by
    the buildings beside them instead of counted as roof. width_m is an assumption
    (OSM rarely tags street width in Dhaka) and is reported as such.
    """
    from rasterio.features import rasterize
    from shapely.geometry import LineString

    shapes = []
    seen = set()
    for u, v, d in G.edges(data=True):
        key = (min(u, v), max(u, v)) if not isinstance(u, tuple) else (u, v)
        if key in seen:
            continue
        seen.add(key)
        shapes.append((LineString(_edge_xy(G, u, v, d)).buffer(width_m / 2, cap_style="flat"), 1))
    m = rasterize(
        shapes,
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    return m.astype(bool)


def attach_sunlit(
    G: nx.MultiDiGraph,
    shade: np.ndarray,
    grid: Grid,
    attr: str,
    spacing_m: float = 5.0,
    buffer_m: float = 3.0,
    open_ground: np.ndarray | None = None,
) -> None:
    """Set edge attribute `attr` = mean sunlit fraction (1 - shade) along the edge.

    Points every spacing_m metres; each averages a square window of about
    2 * buffer_m + 1 pixel side, so one shaded pixel does not decide a street.
    """
    spacing_px = spacing_m / grid.res
    buffer_px = max(0, int(round(buffer_m / grid.res)))
    for u, v, d in G.edges(data=True):
        rc = xy_to_rc(_edge_xy(G, u, v, d), grid)
        d[attr] = sample_sunlit_fraction(rc, shade, spacing_px, buffer_px, open_ground)


class EdgeSampler:
    """Precomputed pixel samples for every edge, for fast sunlit fractions.

    Per edge: points every spacing_m along its geometry; around each point the
    pixels within buffer_m (a square window) that are open ground (all window
    pixels if none is). The edge's sunlit fraction for a shade map is the mean of
    (1 - shade) over all its samples, so one shade map costs one vectorised
    gather instead of a Python loop over edges. Edges with no sample inside the
    grid get NaN (callers should keep routes inside the data grid).
    """

    def __init__(
        self,
        G: nx.MultiDiGraph,
        grid: Grid,
        open_ground: np.ndarray | None = None,
        spacing_m: float = 5.0,
        buffer_m: float = 3.0,
    ) -> None:
        h, w = grid.height, grid.width
        b = max(0, int(round(buffer_m / grid.res)))
        offs = np.array([(dr, dc) for dr in range(-b, b + 1) for dc in range(-b, b + 1)])
        self.keys, pix, eid = [], [], []
        for u, v, k, d in G.edges(keys=True, data=True):
            rc = xy_to_rc(_edge_xy(G, u, v, d), grid)
            seg = np.diff(rc, axis=0)
            seg_len = np.hypot(seg[:, 0], seg[:, 1])
            total = seg_len.sum()
            if total == 0:
                pts = rc[:1]
            else:
                dist = np.arange(0.0, total + 1e-9, spacing_m / grid.res)
                cum = np.concatenate([[0.0], np.cumsum(seg_len)])
                pts = np.stack([np.interp(dist, cum, rc[:, i]) for i in range(2)], axis=1)
            i = len(self.keys)
            self.keys.append((u, v, k))
            for r, c in np.rint(pts).astype(int):
                win = offs + (r, c)
                win = win[(win[:, 0] >= 0) & (win[:, 0] < h) & (win[:, 1] >= 0) & (win[:, 1] < w)]
                if len(win) == 0:
                    continue
                if open_ground is not None:
                    ok = open_ground[win[:, 0], win[:, 1]]
                    if ok.any():
                        win = win[ok]
                flat = win[:, 0] * w + win[:, 1]
                pix.append(flat)
                eid.append(np.full(len(flat), i))
        self.pix = np.concatenate(pix) if pix else np.zeros(0, int)
        self.eid = np.concatenate(eid) if eid else np.zeros(0, int)
        self.counts = np.bincount(self.eid, minlength=len(self.keys)).astype(float)

    def sunlit(self, shade: np.ndarray) -> np.ndarray:
        s = np.bincount(self.eid, weights=1.0 - shade.ravel()[self.pix], minlength=len(self.keys))
        with np.errstate(invalid="ignore", divide="ignore"):
            return s / self.counts

    def attach(self, G: nx.MultiDiGraph, shade: np.ndarray, attr: str) -> None:
        for (u, v, k), val in zip(self.keys, self.sunlit(shade), strict=True):
            G.edges[u, v, k][attr] = float(val)
