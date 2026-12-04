"""Readers for the open data layers. Each returns arrays on a target Grid.

Access paths and formats were checked on 2026-11-29 (see docs/experiment_log.md):
- Open Buildings 2.5D Temporal: public bucket `open-buildings-temporal-data/v1`,
  JSON manifests list 0.5 m GeoTIFF tiles with bands building_fractional_count,
  building_height, building_presence (nodata -99). Tile lookup follows Google's
  notebook building_detection/open_buildings_temporal_download_region_geotiffs.ipynb.
- Meta/WRI canopy height v1: s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/
  with tiles.geojson (quadkey per tile) and chm/<quadkey>.tif. CC BY 4.0.
- Sentinel-2 L2A: Microsoft Planetary Computer STAC, collection sentinel-2-l2a.
  Since processing baseline 04.00 (2022-01-25) DN carry a +1000 offset, so
  reflectance = (DN - 1000) / 10000 for those scenes and DN / 10000 before.
- Scene classification (SCL) classes masked as unusable: 0 no data, 1 saturated or
  defective, 3 cloud shadow, 8 cloud medium probability, 9 cloud high probability,
  10 thin cirrus, 11 snow. Class 2 (dark area / topographic shadow) is kept on
  purpose, because in a city it is mostly building shadow, not bad data.
- OpenStreetMap: read offline from a Geofabrik extract, see osm.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry import box, shape

from .geo import Grid, warp_band

OB_BUCKET = "open-buildings-temporal-data"
OB_HTTP = f"https://storage.googleapis.com/{OB_BUCKET}/"
OB_LIST = f"https://storage.googleapis.com/storage/v1/b/{OB_BUCKET}/o"
CHM_HTTP = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/"
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"

OB_EPSG_ZONES = ("32645", "32646")
_MANIFESTS: dict[str, dict] = {}  # parsed manifests, kept in memory per process

S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
SCL_BAD = (0, 1, 3, 8, 9, 10, 11)

GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")


def _cached_json(url: str, cache: Path, params: dict | None = None) -> dict:
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return json.loads(cache.read_text())
    r = requests.get(url, params=params, timeout=300)
    r.raise_for_status()
    cache.write_text(r.text)
    return r.json()


def _grid_lonlat_box(grid: Grid):
    tr = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    x0, y0, x1, y1 = grid.bounds
    xs, ys = tr.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    return box(min(xs), min(ys), max(xs), max(ys))


# ---------------------------------------------------------------- Open Buildings
def open_buildings_urls(grid: Grid, year: int, cache_dir: Path) -> list[str]:
    """GeoTIFF URLs of Open Buildings tiles that overlap the grid, for one year."""
    names, token = [], None
    listing = cache_dir / "ob_manifest_list.json"
    if listing.exists():
        names = json.loads(listing.read_text())
    else:
        while True:
            p = {"prefix": "v1/manifests/", "fields": "items(name),nextPageToken"}
            if token:
                p["pageToken"] = token
            d = requests.get(OB_LIST, params=p, timeout=120).json()
            names += [i["name"] for i in d.get("items", [])]
            token = d.get("nextPageToken")
            if not token:
                break
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text(json.dumps(names))
    # Dhaka Division straddles UTM zones 45N (west of 90 E) and 46N, and Open
    # Buildings stores tiles in their local zone, so scan both zones' manifests and
    # test overlap in each manifest's own CRS.
    wanted = [n for n in names if any(f"_EPSG_{e}_{year}_06_30" in n for e in OB_EPSG_ZONES)]
    urls = []
    for name in wanted:
        m = _MANIFESTS.get(name)
        if m is None:
            m = _MANIFESTS[name] = _cached_json(OB_HTTP + name, cache_dir / Path(name).name)
        prefix = m["uriPrefix"].replace(f"gs://{OB_BUCKET}/", OB_HTTP)
        for ts in m["tilesets"]:
            x0, y0, x1, y1 = transform_bounds(grid.crs, ts["crs"], *grid.bounds)
            for s in ts["sources"]:
                a, dim = s["affineTransform"], s["dimensions"]
                xa, ya = a["translateX"], a["translateY"]
                xb, yb = xa + a["scaleX"] * dim["width"], ya + a["scaleY"] * dim["height"]
                if min(xa, xb) < x1 and max(xa, xb) > x0 and min(ya, yb) < y1 and max(ya, yb) > y0:
                    urls.append(prefix + s["uris"][0])
    return urls


def read_open_buildings(grid: Grid, year: int, cache_dir: Path) -> dict[str, np.ndarray]:
    """Building presence (average) and height (max) on the grid. NaN where no tile."""
    urls = open_buildings_urls(grid, year, cache_dir)
    if not urls:
        raise RuntimeError(f"No Open Buildings tiles for {year} over this grid")
    presence = np.full((grid.height, grid.width), np.nan, np.float32)
    height = presence.copy()
    with rasterio.Env(**GDAL_ENV):
        for u in urls:
            with rasterio.open("/vsicurl/" + u) as ds:
                names = list(ds.descriptions)
                p = warp_band(
                    ds, names.index("building_presence") + 1, grid, Resampling.average, -99
                )
                h = warp_band(ds, names.index("building_height") + 1, grid, Resampling.max, -99)
            presence = np.where(np.isnan(presence), p, presence)
            height = np.where(np.isnan(height), h, height)
    return {"presence": presence, "height": height, "urls": urls}


# ---------------------------------------------------------------- Meta/WRI canopy height
def read_canopy_height(grid: Grid, cache_dir: Path) -> dict[str, np.ndarray]:
    tiles = _cached_json(CHM_HTTP + "tiles.geojson", cache_dir / "chm_tiles.geojson")
    aoi = _grid_lonlat_box(grid)
    keys = [
        f["properties"]["tile"] for f in tiles["features"] if shape(f["geometry"]).intersects(aoi)
    ]
    if not keys:
        raise RuntimeError("No canopy height tile over this grid")
    chm = np.full((grid.height, grid.width), np.nan, np.float32)
    dates = set()
    with rasterio.Env(**{**GDAL_ENV, "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.msk"}):
        for k in keys:
            with rasterio.open(f"/vsicurl/{CHM_HTTP}chm/{k}.tif") as ds:
                # Window of the tile covering the grid (plus a small margin), in tile pixels
                gx0, gy0, gx1, gy1 = transform_bounds(grid.crs, ds.crs, *grid.bounds)
                win = (
                    from_bounds(gx0, gy0, gx1, gy1, ds.transform)
                    .round_offsets()
                    .round_lengths()
                    .intersection(Window(0, 0, ds.width, ds.height))
                )
                win = Window(win.col_off - 2, win.row_off - 2, win.width + 4, win.height + 4)
                win = win.intersection(Window(0, 0, ds.width, ds.height))
                height = ds.read(1, window=win).astype(np.float32)
                if ds.nodata is not None:
                    height[height == ds.nodata] = np.nan
                win_tf, src_crs = ds.window_transform(win), ds.crs
            # Cloud mask: same pixel grid as the tile but stored without georeferencing,
            # so we read the same window. The readme says False = no data, but on tile
            # 132022202 (Dhaka) we measured (2026-11-29): where mask = 255 only 0.8% of
            # heights are > 0 (mean 0.01 m), where mask = 0, 17.9% (mean 1.23 m), and
            # 99.8% of pixels are 0. So 255 marks the unusable (cloud-filled) pixels.
            # See docs/experiment_log.md.
            with rasterio.open(f"/vsicurl/{CHM_HTTP}msk/{k}.tif.msk") as ms:
                bad = ms.read(1, window=win) == 255
            height[bad] = np.nan
            c = np.full((grid.height, grid.width), np.nan, np.float32)
            reproject(
                height,
                c,
                src_transform=win_tf,
                src_crs=src_crs,
                src_nodata=np.nan,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=np.nan,
                resampling=Resampling.max,
            )
            chm = np.where(np.isnan(chm), c, chm)
            # Source-imagery dates of the polygons overlapping the grid (lon/lat coords)
            md = _cached_json(CHM_HTTP + f"metadata/{k}.geojson", cache_dir / f"chm_md_{k}.geojson")
            dates |= {
                f["properties"]["acq_date"]
                for f in md["features"]
                if shape(f["geometry"]).intersects(aoi)
            }
    return {"canopy_height": chm, "tiles": keys, "imagery_dates": sorted(dates)}


# ---------------------------------------------------------------- Sentinel-2
def read_sentinel2_composite(
    grid: Grid,
    start: str,
    end: str,
    max_scene_cloud: float = 30.0,
    min_clear: int = 3,
    max_scenes: int | None = None,
) -> dict:
    """Per-pixel median of clear observations, reflectance in [0, ~1], shape (10, H, W).

    Also returns the clear-observation count per pixel and the scene ids used.
    """
    import planetary_computer
    import pystac_client

    cat = pystac_client.Client.open(PC_STAC, modifier=planetary_computer.sign_inplace)
    aoi = _grid_lonlat_box(grid)
    items = list(
        cat.search(
            collections=["sentinel-2-l2a"],
            intersects=aoi.__geo_interface__,
            datetime=f"{start}/{end}",
            query={"eo:cloud_cover": {"lt": max_scene_cloud}},
        ).items()
    )
    if not items:
        raise RuntimeError("No Sentinel-2 scenes found")
    n_found = len(items)
    if max_scenes is not None and len(items) > max_scenes:
        # Keep the least cloudy scenes (ties broken by id for determinism).
        items = sorted(items, key=lambda it: (it.properties["eo:cloud_cover"], it.id))[:max_scenes]
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    def read_band(href, resamp_fn, nodata):
        """One remote band on the grid, retried: a read can fail transiently
        (seen 2026-12-04: 'not recognized as being in a supported file format')."""
        for attempt in range(3):
            try:
                with rasterio.open(href) as ds:
                    return warp_band(ds, 1, grid, resamp_fn(ds), nodata)
            except rasterio.errors.RasterioIOError:
                if attempt == 2:
                    raise
                _time.sleep(5 * (attempt + 1))

    unreadable: list[str] = []

    def one_scene(it):
        """Cloud-masked reflectance (10, H, W) for one scene; None if nearly all cloud or
        if a band stays unreadable after retries (then the scene is left out and listed)."""
        try:
            with rasterio.Env(**GDAL_ENV):
                baseline = float(it.properties.get("s2:processing_baseline", "0"))
                offset = 1000.0 if baseline >= 4.0 else 0.0
                scl = read_band(it.assets["SCL"].href, lambda ds: Resampling.nearest, 0)
                bad = np.isnan(scl) | np.isin(scl, SCL_BAD)
                if bad.mean() > 0.95:  # skip the 10 band reads for a cloudy scene
                    return None
                bands = []
                for b in S2_BANDS:
                    dn = read_band(
                        it.assets[b].href,
                        lambda ds: Resampling.bilinear if ds.res[0] > 10 else Resampling.nearest,
                        0,
                    )
                    bands.append((dn - offset) / 10000.0)
                arr = np.stack(bands)
                arr[:, bad] = np.nan
                return arr
        except rasterio.errors.RasterioIOError:
            unreadable.append(it.id)
            return None

    print(f"  {len(items)} Sentinel-2 scenes to read", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:  # remote reads are I/O bound
        results = list(pool.map(one_scene, items))
    used = [it.id for it, r in zip(items, results, strict=True) if r is not None]
    if not used:
        raise RuntimeError(f"no readable Sentinel-2 scene (unreadable: {unreadable})")
    stack = np.stack([r for r in results if r is not None])  # (T, 10, H, W)
    clear = np.isfinite(stack[:, 0]).sum(0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(stack, axis=0).astype(np.float32)
    med[:, clear < min_clear] = np.nan
    return {
        "reflectance": med,
        "clear_count": clear.astype(np.int16),
        "scenes": used,
        "scenes_found": n_found,
        "scenes_unreadable": sorted(unreadable),
    }


def ndvi(reflectance: np.ndarray) -> np.ndarray:
    red, nir = reflectance[S2_BANDS.index("B04")], reflectance[S2_BANDS.index("B08")]
    with np.errstate(all="ignore"):
        return (nir - red) / (nir + red)


# ---------------------------------------------------------------- reference land-cover maps
# Collections and asset keys on Planetary Computer, read from their STAC metadata
# (2026-11-29). Both store class codes as uint8 with 0 = no data.
REFERENCE_MAPS = {
    "worldcover_2021": {"collection": "esa-worldcover", "asset": "map", "datetime": "2021"},
    "io_lulc_2023": {"collection": "io-lulc-annual-v02", "asset": "data", "datetime": "2023"},
}


def read_reference_map(grid: Grid, name: str) -> np.ndarray:
    """Class codes of a reference map on `grid` (nearest neighbour), 0 where no data."""
    import planetary_computer
    import pystac_client

    spec = REFERENCE_MAPS[name]
    cat = pystac_client.Client.open(PC_STAC, modifier=planetary_computer.sign_inplace)
    items = list(
        cat.search(
            collections=[spec["collection"]],
            intersects=_grid_lonlat_box(grid).__geo_interface__,
            datetime=spec["datetime"],
        ).items()
    )
    if not items:
        raise RuntimeError(f"no {name} items over this grid")
    out = np.zeros((grid.height, grid.width), np.uint8)
    with rasterio.Env(**GDAL_ENV):
        for it in sorted(items, key=lambda i: i.id):
            with rasterio.open(it.assets[spec["asset"]].href) as ds:
                v = warp_band(ds, 1, grid, Resampling.nearest, 0)
            v = np.nan_to_num(v, nan=0).astype(np.uint8)
            out = np.where(out == 0, v, out)
    return out
