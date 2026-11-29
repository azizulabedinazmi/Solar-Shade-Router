"""H1 evaluation helpers: class merging and confusion-matrix metrics.

Three shared classes (PLAN.md, H1 amendment 2): 0 T tree, 1 B built-up or bare,
2 W water or low vegetation. 255 = excluded. Code tables were read from the
Planetary Computer STAC metadata of each collection on 2026-11-29.
"""

from __future__ import annotations

import numpy as np

SHARED = ["tree", "built_or_bare", "water_or_low_veg"]
EXCLUDED = 255

# our 4 classes: 0 tree, 1 building, 2 impervious/bare, 3 water/low vegetation
OURS_TO_SHARED = np.array([0, 1, 1, 2], dtype=np.uint8)


def _lut(mapping: dict[int, int]) -> np.ndarray:
    lut = np.full(256, EXCLUDED, dtype=np.uint8)
    for code, cls in mapping.items():
        lut[code] = cls
    return lut


REF_TO_SHARED = {
    # ESA WorldCover v200
    "worldcover_2021": _lut(
        {10: 0, 95: 0, 50: 1, 60: 1, 20: 2, 30: 2, 40: 2, 80: 2, 90: 2, 100: 2}
    ),  # 0 no data and 70 snow/ice excluded
    # Impact Observatory 10 m Annual LULC v2
    "io_lulc_2023": _lut({2: 0, 7: 1, 8: 1, 1: 2, 4: 2, 5: 2, 11: 2}),
    # 0 no data, 9 snow/ice, 10 clouds excluded
}


def confusion(true: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    """k x k counts, rows = truth, cols = prediction. Inputs already masked (1-D)."""
    return np.bincount(true.astype(np.int64) * k + pred, minlength=k * k).reshape(k, k)


def iou_scores(conf: np.ndarray) -> dict:
    conf = conf.astype(np.float64)
    tp = np.diag(conf)
    denom = conf.sum(0) + conf.sum(1) - tp
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return {
        "per_class_iou": iou.tolist(),
        "miou": float(np.nanmean(iou)),
        "pixel_accuracy": float(tp.sum() / max(conf.sum(), 1)),
        "n_pixels": int(conf.sum()),
    }
