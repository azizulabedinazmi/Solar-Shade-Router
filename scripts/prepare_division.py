"""Tile grid, urban score, water polygons, tile selection and splits for Dhaka Division.

    python scripts/prepare_division.py --config configs/data/tiles_dhaka_division.yaml

1. Grid of 2.56 km tiles (256 x 256 px at 10 m, UTM 46N) whose centre lies in
   Dhaka Division (geoBoundaries ADM1, CC0).
2. One pass over the Geofabrik extract:
   - walkable street length per tile (osmnx 'walk' tag test) = urban score
   - water areas (multipolygons assembled by pyosmium) -> water.gpkg
3. Selection: every tile touching a routing zone, the most urban tiles, and a
   random sample of the rest so the model also sees rural land.
4. Splits by 4 x 4-tile super-blocks (about 10 km), so neighbouring tiles never
   end up in different splits. Super-blocks touching a routing zone go to test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import yaml
from pyproj import Transformer
from shapely import wkb
from shapely.geometry import box

from solar_shade_router.geo import UTM46N, Grid
from solar_shade_router.osm import _is_water, is_walkable


def osm_pass(pbf: str, lonlat_bounds, to_tile):
    """Return (street metres per tile id, list of water geometries in lon/lat)."""
    import osmium

    w, s, e, n = lonlat_bounds
    fab = osmium.geom.WKBFactory()
    road_m: dict[str, float] = {}
    water = []
    fp = osmium.FileProcessor(pbf).with_areas()
    for obj in fp:
        if obj.is_way():
            tags = obj.tags
            if "highway" not in tags:
                continue
            nodes = obj.nodes
            mid = nodes[len(nodes) // 2].location
            if not (mid.valid() and w <= mid.lon <= e and s <= mid.lat <= n):
                continue
            if not is_walkable({t.k: t.v for t in tags}):
                continue
            tid = to_tile(mid.lon, mid.lat)
            if tid is not None:
                road_m[tid] = road_m.get(tid, 0.0) + osmium.geom.haversine_distance(nodes)
        elif obj.is_area() and _is_water(obj.tags):
            try:
                g = wkb.loads(fab.create_multipolygon(obj), hex=True)
            except Exception:  # broken OSM geometry; skip it, counted below
                water.append(None)
                continue
            if g.intersects(box(w, s, e, n)):
                water.append(g)
    return road_m, water


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])

    adm = gpd.read_file(cfg["boundary_file"])
    div = adm[adm.shapeName == cfg["division_name"]].to_crs(UTM46N).geometry.union_all()
    div_ll = gpd.GeoSeries([div], crs=UTM46N).to_crs(4326).iloc[0]
    tile_m = cfg["tile_px"] * cfg["res_m"]
    full = Grid.from_lonlat_bbox(tuple(div_ll.bounds), res=cfg["res_m"], snap=tile_m)
    n_rows, n_cols = full.height // cfg["tile_px"], full.width // cfg["tile_px"]

    rows = []
    for r in range(n_rows):
        for c in range(n_cols):
            x0 = full.left + c * tile_m
            y1 = full.top - r * tile_m
            geom = box(x0, y1 - tile_m, x0 + tile_m, y1)
            if div.contains(geom.centroid):
                rows.append({"tile_id": f"r{r:03d}_c{c:03d}", "row": r, "col": c, "geometry": geom})
    tiles = gpd.GeoDataFrame(rows, crs=UTM46N)
    print(f"{len(tiles)} tiles with centre in {cfg['division_name']} division", flush=True)

    tr = Transformer.from_crs("EPSG:4326", UTM46N, always_xy=True)
    valid_ids = set(tiles.tile_id)

    def to_tile(lon, lat):
        x, y = tr.transform(lon, lat)
        c, r = int((x - full.left) // tile_m), int((full.top - y) // tile_m)
        tid = f"r{r:03d}_c{c:03d}"
        return tid if tid in valid_ids else None

    road_file = out / "road_km.json"
    if road_file.exists() and (out / "water.gpkg").exists():
        # The OSM pass takes about 10 minutes; reuse its outputs when re-splitting.
        osm_info = json.loads(road_file.read_text())
        road_m = osm_info["road_m"]
        print("OSM pass: reusing road_km.json and water.gpkg", flush=True)
    else:
        road_m, water = osm_pass(cfg["osm_pbf"], div_ll.bounds, to_tile)
        n_broken = sum(g is None for g in water)
        water = [g for g in water if g is not None]
        gpd.GeoDataFrame(geometry=water, crs=4326).to_file(out / "water.gpkg", driver="GPKG")
        osm_info = {"road_m": road_m, "water_areas": len(water), "water_broken": n_broken}
        road_file.write_text(json.dumps(osm_info), newline="\n")
    print(
        f"OSM: {len(road_m)} tiles with streets, {osm_info['water_areas']} water areas "
        f"({osm_info['water_broken']} broken geometries skipped)",
        flush=True,
    )
    tiles["road_km"] = tiles.tile_id.map(road_m).fillna(0.0) / 1000.0

    # Routing zones -> test
    zones = yaml.safe_load(Path(cfg["zones_file"]).read_text())
    tiles["zone"] = ""
    for name, z in zones.items():
        zg = gpd.GeoSeries([box(*z["bbox"])], crs=4326).to_crs(UTM46N).iloc[0]
        tiles.loc[tiles.intersects(zg), "zone"] = name

    # Selection
    sel = cfg["selection"]
    chosen = set(tiles.loc[tiles.zone != "", "tile_id"])
    rest = tiles[~tiles.tile_id.isin(chosen)].sort_values("road_km", ascending=False)
    chosen |= set(rest.head(sel["n_most_urban"]).tile_id)
    rural = tiles[~tiles.tile_id.isin(chosen)]
    chosen |= set(
        rural.sample(n=min(sel["n_random_other"], len(rural)), random_state=cfg["seed"]).tile_id
    )
    tiles["selected"] = tiles.tile_id.isin(chosen)

    # Splits.
    # (a) Zone tiles and a one-tile (2.56 km) buffer ring around them are test, so no
    #     training tile touches a routing zone.
    # (b) Every other tile follows its 4 x 4-tile super-block (about 10 km), so
    #     neighbouring tiles share a split. Super-blocks are visited in random order
    #     and each goes to the split furthest below its target share of SELECTED
    #     tiles, which keeps train/val/test near 70/15/15 even though urban tiles
    #     cluster in a few super-blocks.
    zone_rc = set(zip(tiles.row[tiles.zone != ""], tiles.col[tiles.zone != ""], strict=True))
    near_zone = tiles.apply(
        lambda t: any(abs(t.row - r) <= 1 and abs(t.col - c) <= 1 for r, c in zone_rc), axis=1
    )
    sb = cfg["superblock_tiles"]
    tiles["superblock"] = (tiles.row // sb).astype(str) + "_" + (tiles.col // sb).astype(str)
    tiles["split"] = ""
    tiles.loc[near_zone, "split"] = "test"
    target = {"train": cfg["split"]["train"], "val": cfg["split"]["val"]}
    target["test"] = 1.0 - target["train"] - target["val"]
    n_sel = int(tiles.selected.sum())
    have = {k: 0 for k in target}
    have["test"] = have_forced = int((tiles.selected & near_zone).sum())
    blocks = sorted(tiles.loc[~near_zone, "superblock"].unique())
    for i in rng.permutation(len(blocks)):
        b = blocks[i]
        m = (tiles.superblock == b) & ~near_zone
        k = int((m & tiles.selected).sum())
        split = max(target, key=lambda s: target[s] * n_sel - have[s])
        tiles.loc[m, "split"] = split
        have[split] += k

    tiles.to_file(out / "tiles.gpkg", driver="GPKG")
    s = tiles[tiles.selected]
    summary = {
        "grid": {"left": full.left, "top": full.top, "tile_m": tile_m, "crs": UTM46N},
        "n_tiles_in_division": len(tiles),
        "n_selected": int(len(s)),
        "selected_by_split": s.split.value_counts().to_dict(),
        "zone_tiles": s[s.zone != ""].groupby("zone").size().to_dict(),
        "road_km_selected_median": float(s.road_km.median()),
        "road_km_all_median": float(tiles.road_km.median()),
        "water_areas": osm_info["water_areas"],
        "water_broken_skipped": osm_info["water_broken"],
        "test_forced_zone_and_buffer_selected": have_forced,
    }
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=2), newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
