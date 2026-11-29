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


# ---------------------------------------------------------------- Open-Meteo archive
# Endpoint and variable names from https://open-meteo.com/en/docs/historical-weather-api
# (read 2026-11-29). Data: CC BY 4.0, "Weather data by Open-Meteo.com"; free for
# non-commercial use (< 10,000 calls per day).
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = ("temperature_2m", "relative_humidity_2m", "cloud_cover")


def fetch_hourly(lat: float, lon: float, start: str, end: str, tz: str = "Asia/Dhaka"):
    """Hourly temperature (deg C), relative humidity (%) and cloud cover (%), local time."""
    import pandas as pd
    import requests

    r = requests.get(
        OPEN_METEO_ARCHIVE,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "hourly": ",".join(HOURLY_VARS),
            "timezone": tz,
        },
        timeout=120,
    )
    r.raise_for_status()
    d = r.json()
    df = pd.DataFrame(d["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df.attrs["grid_lat"], df.attrs["grid_lon"] = d["latitude"], d["longitude"]
    return df


def hottest_days(df, n: int) -> list:
    """The n dates with the highest daily maximum heat index (ties: earlier date)."""
    hi = heat_index_c(df["temperature_2m"].to_numpy(), df["relative_humidity_2m"].to_numpy())
    daily = df.assign(hi=hi, date=df["time"].dt.date).groupby("date")["hi"].max()
    daily = daily.sort_index()  # earlier first, so a stable sort keeps earlier on ties
    return sorted(daily.sort_values(ascending=False, kind="stable").index[:n].tolist())


def multiplier_at(df, date, hhmm: str, **kw) -> float:
    """w(t) at a local time; between two whole hours the inputs are averaged (17:30)."""
    import pandas as pd

    t = pd.Timestamp(f"{date} {hhmm}")
    lo, hi = t.floor("h"), t.ceil("h")
    rows = df[df["time"].isin([lo, hi])]
    if rows.empty:
        raise KeyError(f"no weather at {t}")
    m = rows[list(HOURLY_VARS)].mean()
    return float(
        weather_multiplier(m["temperature_2m"], m["relative_humidity_2m"], m["cloud_cover"], **kw)
    )
