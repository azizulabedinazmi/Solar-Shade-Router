"""Automatic 4-class soft labels at 10 m from finer open layers.

Classes (index: meaning):
  0 tree canopy           canopy height >= tree_min_height, not building, not water
  1 building              Open Buildings presence >= building_presence_min
  2 impervious / bare     everything else with low NDVI
  3 water / low vegetation  OSM water, or everything else with NDVI >= ndvi_min

Steps: decide tree / building / water at 2 m, average 5 x 5 blocks to get 10 m
fractions, then split the leftover fraction between classes 2 and 3 using the
10 m NDVI. Each 10 m label is a 4-vector of fractions summing to 1.
The three thresholds are design choices (set in the config, reported in the paper).
"""

from __future__ import annotations

import numpy as np

from .geo import block_mean

CLASSES = ["tree", "building", "impervious_bare", "water_lowveg"]


def make_soft_labels(
    presence_2m: np.ndarray,
    canopy_2m: np.ndarray,
    water_2m: np.ndarray,
    ndvi_10m: np.ndarray,
    factor: int = 5,
    building_presence_min: float = 0.5,
    tree_min_height: float = 3.0,
    ndvi_min: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (fractions (4, H, W) float32, valid (H, W) bool) at 10 m."""
    fine_valid = np.isfinite(presence_2m) & np.isfinite(canopy_2m)
    building = np.nan_to_num(presence_2m) >= building_presence_min
    water = (water_2m > 0) & ~building
    tree = (np.nan_to_num(canopy_2m) >= tree_min_height) & ~building & ~water

    def frac(m):
        return block_mean(np.where(fine_valid, m, np.nan).astype(np.float32), factor)

    f_tree, f_bld, f_wat = frac(tree), frac(building), frac(water)
    rest = np.clip(1.0 - f_tree - f_bld - f_wat, 0.0, 1.0)
    green = np.nan_to_num(ndvi_10m, nan=-1.0) >= ndvi_min
    f_imp = np.where(green, 0.0, rest)
    f_low = f_wat + np.where(green, rest, 0.0)
    out = np.stack([f_tree, f_bld, f_imp, f_low]).astype(np.float32)
    # A 10 m pixel is valid only if all fine pixels and the NDVI are valid
    valid = (block_mean(fine_valid.astype(np.float32), factor) == 1.0) & np.isfinite(ndvi_10m)
    out[:, ~valid] = 0.0
    return out, valid
