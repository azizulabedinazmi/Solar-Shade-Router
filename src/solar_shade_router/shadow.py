"""Hourly shadow casting on a height raster, evaluated at pedestrian level.

Idea: a ground point is in shade if, walking from it toward the sun, some obstacle
(building or tree) pokes above the sun ray. At horizontal distance d the sun ray
is d * tan(elevation) above the pedestrian, so the point is shaded when

    H(point + d * toward_sun) - d * tan(elevation) > z0      for some d >= 0

where z0 is the height we test at (default 1.5 m, about head height). d = 0
covers standing directly under a tree crown or overhang.

Raster convention: row 0 is north, rows grow southward, columns grow eastward.
Sun azimuth is clockwise from north (pvlib), so the toward-sun step in pixels is
(d_row, d_col) = (-cos(az), sin(az)).
"""

from __future__ import annotations

import numpy as np


def _shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[r, c] = a[r + dr, c + dc], zero outside the raster."""
    out = np.zeros_like(a)
    h, w = a.shape
    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = a[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
    return out


def obstacle_shadow(
    height: np.ndarray,
    pixel_size: float,
    sun_elevation: float,
    sun_azimuth: float,
    z0: float = 1.5,
    max_distance: float = 200.0,
) -> np.ndarray:
    """Boolean mask, True where obstacles in `height` (metres) shade a point at height z0.

    Steps are one pixel long along the sun direction, rounded to the nearest
    pixel, so shadow edges are accurate to about one pixel.
    """
    if sun_elevation <= 0:
        return np.ones(height.shape, dtype=bool)  # sun below horizon: everything is dark
    az = np.deg2rad(sun_azimuth)
    d_row, d_col = -np.cos(az), np.sin(az)
    tan_el = np.tan(np.deg2rad(sun_elevation))
    max_h = float(height.max())
    # No obstacle can shade beyond max_h / tan_el, so stop there
    n_steps = int(min(max_distance, max(0.0, max_h - z0) / tan_el) / pixel_size) + 1
    shaded = height > z0  # d = 0: under a crown or roof
    for k in range(1, n_steps + 1):
        dr, dc = int(round(k * d_row)), int(round(k * d_col))
        dist = k * pixel_size
        shaded |= _shift(height, dr, dc) - dist * tan_el > z0
    return shaded


def shade_fraction(
    building_height: np.ndarray,
    canopy_height: np.ndarray,
    pixel_size: float,
    sun_elevation: float,
    sun_azimuth: float,
    tree_transmissivity: float,
    z0: float = 1.5,
    max_distance: float = 200.0,
) -> np.ndarray:
    """Shade in [0, 1] per pixel: 1 = full shade, 0 = full sun.

    Buildings block all direct sun. Tree crowns let a fraction
    `tree_transmissivity` through, so tree shade counts as (1 - transmissivity).
    The transmissivity value must come from a cited source (set in config).
    """
    if not 0.0 <= tree_transmissivity <= 1.0:
        raise ValueError("tree_transmissivity must be in [0, 1]")
    b = obstacle_shadow(building_height, pixel_size, sun_elevation, sun_azimuth, z0, max_distance)
    t = obstacle_shadow(canopy_height, pixel_size, sun_elevation, sun_azimuth, z0, max_distance)
    return np.maximum(b.astype(np.float32), t.astype(np.float32) * (1.0 - tree_transmissivity))
