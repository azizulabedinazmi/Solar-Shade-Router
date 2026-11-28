"""Heat index and the weather multiplier w(t) used by the router.

Heat index: NWS / Rothfusz (1990) procedure, NWS Technical Attachment SR 90-23,
as given at https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml
(read 2026-11-29). Works in Fahrenheit internally.
"""

from __future__ import annotations

import numpy as np


def _c_to_f(t):
    return np.asarray(t, dtype=float) * 9.0 / 5.0 + 32.0


def _f_to_c(t):
    return (np.asarray(t, dtype=float) - 32.0) * 5.0 / 9.0


def heat_index_c(temp_c, rh):
    """Heat index in deg C from air temperature (deg C) and relative humidity (%)."""
    t = _c_to_f(temp_c)
    rh = np.asarray(rh, dtype=float)
    # Step 1: simple Steadman-consistent formula, averaged with the temperature
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    hi = (simple + t) / 2.0
    # Step 2: full Rothfusz regression where that average is >= 80 F
    reg = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * rh
        - 0.22475541 * t * rh
        - 0.00683783 * t * t
        - 0.05481717 * rh * rh
        + 0.00122874 * t * t * rh
        + 0.00085282 * t * rh * rh
        - 0.00000199 * t * t * rh * rh
    )
    low = (rh < 13) & (t >= 80) & (t <= 112)
    reg = np.where(
        low, reg - ((13 - rh) / 4) * np.sqrt(np.clip(17 - np.abs(t - 95.0), 0, None) / 17), reg
    )
    high = (rh > 85) & (t >= 80) & (t <= 87)
    reg = np.where(high, reg + ((rh - 85) / 10) * ((87 - t) / 5), reg)
    hi = np.where(hi >= 80.0, reg, hi)
    return _f_to_c(hi)


def weather_multiplier(temp_c, rh, cloud_cover_pct, hi_start_c=27.0, hi_span_c=15.0, cloud_k=0.6):
    """w(t) in [0, 1]: how much the router should care about sun right now.

    w = clip((HI - hi_start) / hi_span, 0, 1) * (1 - cloud_k * cloud_cover / 100)

    hi_start, hi_span and cloud_k are design parameters from our own blueprint,
    not values from the literature, and are reported as such in the paper.
    w = 0 when it is cool, so the router returns the shortest path.
    """
    hi = heat_index_c(temp_c, rh)
    heat = np.clip((hi - hi_start_c) / hi_span_c, 0.0, 1.0)
    cloud = 1.0 - cloud_k * np.clip(np.asarray(cloud_cover_pct, dtype=float), 0, 100) / 100.0
    return heat * cloud
