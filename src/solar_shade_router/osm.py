"""OpenStreetMap from a dated Geofabrik extract (no Overpass server needed).

Source: https://download.geofabrik.de/asia/bangladesh/bangladesh-261127.osm.pbf
(snapshot 2026-11-27, MD5 checked on download). OSM data is ODbL.

clip_extract() streams the national .pbf once with pyosmium and writes an
OSM XML file holding only the streets and water features that touch the area,
plus every node, way and relation member they reference (BackReferenceWriter).
osmnx then reads that small XML file for the water polygons and walk network.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

WATER_KEYS = {
    "natural": {"water"},
    "waterway": {"riverbank"},
    "landuse": {"reservoir", "basin"},
}


def _is_water(tags) -> bool:
    if "water" in tags:
        return True
    return any(tags.get(k) in v for k, v in WATER_KEYS.items())


def clip_extract(
    pbf: str | Path,
    lonlat_bbox: tuple[float, float, float, float],
    out_osm: str | Path,
    margin_deg: float = 0.005,
) -> dict:
    """Write streets (any `highway` way) and water features touching the bbox to XML.

    margin_deg (about 500 m) keeps streets that leave and re-enter the area connected.
    """
    import osmium

    w, s, e, n = lonlat_bbox
    w, s, e, n = w - margin_deg, s - margin_deg, e + margin_deg, n + margin_deg

    def inside(loc) -> bool:
        return loc.valid() and w <= loc.lon <= e and s <= loc.lat <= n

    # Every way touching the area, tagged or not. Large water bodies such as a
    # river are often multipolygon relations whose outline ways carry no tags,
    # so relations are matched against this set, not only against kept ways.
    touching_ways: set[int] = set()
    counts = {"highway_ways": 0, "water_ways": 0, "water_relations": 0}
    out_osm = Path(out_osm)
    out_osm.parent.mkdir(parents=True, exist_ok=True)
    fp = osmium.FileProcessor(str(pbf)).with_locations()
    with osmium.BackReferenceWriter(
        str(out_osm), ref_src=str(pbf), overwrite=True, remove_tags=True
    ) as writer:
        for obj in fp:
            if obj.is_way():
                if not any(inside(nd.location) for nd in obj.nodes):
                    continue
                touching_ways.add(obj.id)
                tags = obj.tags
                hw = "highway" in tags and is_walkable({t.k: t.v for t in tags})
                wat = _is_water(tags)
                if hw or wat:
                    writer.add_way(obj)
                    counts["highway_ways"] += hw
                    counts["water_ways"] += wat
            elif obj.is_relation():
                tags = obj.tags
                touches = any(m.type == "w" and m.ref in touching_ways for m in obj.members)
                if tags.get("type") == "multipolygon" and _is_water(tags) and touches:
                    writer.add_relation(obj)
                    counts["water_relations"] += 1
    return counts


def water_mask_from_xml(osm_xml: str | Path, grid) -> np.ndarray:
    """Rasterize water polygons from the clipped XML onto `grid` (1 = water)."""
    import osmnx as ox
    from rasterio.features import rasterize

    tags = {
        "natural": ["water"],
        "water": True,
        "waterway": ["riverbank"],
        "landuse": ["reservoir", "basin"],
    }
    try:
        gdf = ox.features_from_xml(osm_xml, tags=tags)
    except ox._errors.InsufficientResponseError:
        return np.zeros((grid.height, grid.width), np.float32)
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].to_crs(grid.crs)
    if gdf.empty:
        return np.zeros((grid.height, grid.width), np.float32)
    return rasterize(
        ((g, 1) for g in gdf.geometry),
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype="uint8",
    ).astype(np.float32)


def walk_graph_from_xml(osm_xml: str | Path, crs: str):
    """Pedestrian graph from the clipped XML, projected to `crs`.

    clip_extract() already kept only ways that pass osmnx's own 'walk' filter, so
    every highway way in the file is walkable.
    """
    import osmnx as ox

    G = ox.graph_from_xml(osm_xml, bidirectional=True, simplify=True, retain_all=False)
    return ox.project_graph(G, to_crs=crs)


def is_walkable(tags: dict[str, str]) -> bool:
    """osmnx's own network_type='walk' tag test (osmnx 2.2.0,
    osmnx._overpass._network_filter_matches), so our offline network matches
    what ox.graph_from_bbox(network_type='walk') would download."""
    from osmnx._overpass import _network_filter_matches

    return _network_filter_matches("walk", tags)
