import numpy as np
import pandas as pd
import pytest

from solar_shade_router.shadow import obstacle_shadow, shade_fraction
from solar_shade_router.solar import DHAKA_TZ, sun_position


def box(size=201, h=20.0, half=2):
    a = np.zeros((size, size), dtype=np.float32)
    c = size // 2
    a[c - half : c + half + 1, c - half : c + half + 1] = h
    return a, c, half


@pytest.mark.parametrize("elev", [20.0, 30.0, 45.0, 60.0])
def test_shadow_length_matches_h_over_tan(elev):
    """Sun due south: the shadow falls north with length (H - z0) / tan(elevation)."""
    h, z0, px = 20.0, 1.5, 1.0
    a, c, half = box(h=h)
    mask = obstacle_shadow(a, px, elev, 180.0, z0=z0)
    north_col = mask[: c - half, c]  # pixels north of the building on its centre column
    length_px = int(north_col[::-1].cumprod().sum())  # contiguous shadow from the wall
    expected = (h - z0) / np.tan(np.deg2rad(elev)) / px
    assert abs(length_px - expected) <= 1.0
    assert not mask[c + half + 1 :, c].any()  # nothing shaded on the sunny (south) side


def test_morning_shadow_points_west():
    a, c, half = box()
    mask = obstacle_shadow(a, 1.0, 30.0, 90.0)  # sun due east
    assert mask[c, : c - half].any() and not mask[c, c + half + 1 :].any()


def test_night_is_all_shade():
    a, _, _ = box()
    assert obstacle_shadow(a, 1.0, -5.0, 180.0).all()


def test_tree_transmissivity():
    zero = np.zeros((21, 21), dtype=np.float32)
    canopy = zero.copy()
    canopy[10, 10] = 8.0
    s = shade_fraction(zero, canopy, 1.0, 60.0, 180.0, tree_transmissivity=0.25)
    assert s[10, 10] == pytest.approx(0.75)  # under the crown
    assert s[20, 0] == 0.0  # open ground


def test_sun_position_dhaka_june_noon_near_zenith():
    """Dhaka (23.8 N) is just north of the Tropic of Cancer (about 23.4 N), so the
    June-solstice noon sun is within about 1 degree of overhead."""
    t = pd.date_range("2025-06-21 11:00", "2025-06-21 13:00", freq="1min", tz=DHAKA_TZ)
    sun = sun_position(t, 23.8103, 90.4125)
    assert sun.elevation.max() > 88.0
    morning = sun_position(
        pd.DatetimeIndex([pd.Timestamp("2025-06-21 08:00", tz=DHAKA_TZ)]), 23.8103, 90.4125
    )
    assert 45 < morning.azimuth.iloc[0] < 135  # morning sun is in the east


def test_sun_position_requires_timezone():
    with pytest.raises(ValueError):
        sun_position(pd.DatetimeIndex([pd.Timestamp("2025-06-21 12:00")]), 23.8, 90.4)
