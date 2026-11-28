"""Target grids and resampling. All study grids use UTM zone 46N (EPSG:32646),
which covers Dhaka (about 90.4 E)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

UTM46N = "EPSG:32646"


@dataclass(frozen=True)
class Grid:
    crs: str
    left: float
    top: float
    res: float
    width: int
    height: int

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0, self.left, 0, -self.res, self.top)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            self.left,
            self.top - self.height * self.res,
            self.left + self.width * self.res,
            self.top,
        )

    def scaled(self, res: float) -> Grid:
        """Same extent at another resolution (extent must divide evenly)."""
        f = self.res / res
        w, h = self.width * f, self.height * f
        if abs(w - round(w)) > 1e-6 or abs(h - round(h)) > 1e-6:
            raise ValueError("extent does not divide evenly at this resolution")
        return Grid(self.crs, self.left, self.top, res, round(w), round(h))

    @classmethod
    def from_lonlat_bbox(
        cls, bbox: tuple[float, float, float, float], res: float, crs: str = UTM46N, snap=10.0
    ) -> Grid:
        """bbox = (west, south, east, north) in degrees. Edges snap outward to `snap` metres
        so 10 m and 2 m grids share exact edges."""
        tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        xs, ys = tr.transform(
            [bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]]
        )
        left, right = np.floor(min(xs) / snap) * snap, np.ceil(max(xs) / snap) * snap
        bottom, top = np.floor(min(ys) / snap) * snap, np.ceil(max(ys) / snap) * snap
        return cls(
            crs, float(left), float(top), res, int((right - left) / res), int((top - bottom) / res)
        )


def warp_band(
    ds: rasterio.io.DatasetReader,
    band: int,
    grid: Grid,
    resampling: Resampling,
    nodata: float | None = None,
) -> np.ndarray:
    """Resample one band of an open dataset onto `grid`. Pixels the source does not
    cover are NaN. GDAL reads only the needed blocks (and overviews when shrinking)."""
    out = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
    reproject(
        source=rasterio.band(ds, band),
        destination=out,
        src_nodata=nodata if nodata is not None else ds.nodata,
        dst_transform=grid.transform,
        dst_crs=grid.crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return out


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    """Average f x f blocks (e.g. 2 m -> 10 m with f = 5). NaN-aware."""
    h, w = a.shape
    if h % f or w % f:
        raise ValueError("shape must divide by the block factor")
    b = a.reshape(h // f, f, w // f, f)
    with np.errstate(invalid="ignore"):
        return np.nanmean(b, axis=(1, 3))


def write_geotiff(path, arrays: np.ndarray, grid: Grid, descriptions: list[str]) -> None:
    if arrays.ndim == 2:
        arrays = arrays[None]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=arrays.shape[0],
        dtype="float32",
        crs=grid.crs,
        transform=grid.transform,
        nodata=np.nan,
        compress="deflate",
        tiled=True,
    ) as dst:
        for i, (a, d) in enumerate(zip(arrays, descriptions, strict=True), start=1):
            dst.write(a.astype(np.float32), i)
            dst.set_band_description(i, d)
