"""Sun position via pvlib (Holmgren et al. 2018, JOSS, doi:10.21105/joss.00884)."""

from __future__ import annotations

import pandas as pd
import pvlib

DHAKA_TZ = "Asia/Dhaka"


def sun_position(times: pd.DatetimeIndex, lat: float, lon: float) -> pd.DataFrame:
    """Return apparent solar elevation and azimuth in degrees for each time.

    times must be timezone-aware. Azimuth follows pvlib's convention:
    degrees clockwise from north (90 = east, 180 = south).
    """
    if times.tz is None:
        raise ValueError("times must be timezone-aware, e.g. tz='Asia/Dhaka'")
    pos = pvlib.solarposition.get_solarposition(times, latitude=lat, longitude=lon)
    return pd.DataFrame(
        {"elevation": pos["apparent_elevation"], "azimuth": pos["azimuth"]}, index=times
    )
