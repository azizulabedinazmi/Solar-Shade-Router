import pytest

pytest.importorskip("osmnx")

from solar_shade_router.osm import _is_water, is_walkable  # noqa: E402


@pytest.mark.parametrize(
    "tags,ok",
    [
        ({"highway": "residential"}, True),
        ({"highway": "footway"}, True),
        ({"highway": "steps"}, True),
        ({"highway": "motorway"}, False),  # osmnx pattern "motor" matches it
        ({"highway": "cycleway"}, False),
        ({"highway": "service", "service": "private"}, False),
        ({"highway": "primary", "foot": "no"}, False),
        ({"highway": "primary", "access": "private"}, False),
        ({"highway": "primary", "sidewalk": "separate"}, False),  # mapped as its own footway
        ({"building": "yes"}, False),
    ],
)
def test_is_walkable_matches_osmnx_walk_filter(tags, ok):
    assert is_walkable(tags) is ok


@pytest.mark.parametrize(
    "tags,ok",
    [
        ({"natural": "water"}, True),
        ({"water": "river"}, True),
        ({"waterway": "riverbank"}, True),
        ({"landuse": "reservoir"}, True),
        ({"waterway": "river"}, False),  # a centre line, not an area
        ({"natural": "wood"}, False),
    ],
)
def test_is_water(tags, ok):
    assert _is_water(tags) is ok
