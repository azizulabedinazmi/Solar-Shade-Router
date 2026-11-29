"""Data for the routing experiments: every routing zone plus the hot-day weather.

    python scripts/build_zones.py --config configs/routing/zones_data.yaml [--zones old_dhaka]

Per zone (out_dir/<zone>/, via scripts/build_area.py): Sentinel-2 10 m composite,
Open Buildings + canopy heights and OSM water on a 2 m grid, OSM clip with the walk
network, labels. The data grid is the zone box plus margin_deg, so routes between
pairs drawn inside the zone stay on data.
Weather (out_dir/weather/): hourly Open-Meteo series for the hot seasons and the
selected hottest days (PLAN.md 6.1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_area import build  # noqa: E402

from solar_shade_router.weather import fetch_hourly, hottest_days  # noqa: E402


def build_weather(cfg: dict, out: Path) -> dict:
    w = cfg["weather"]
    out.mkdir(parents=True, exist_ok=True)
    frames, days = [], []
    for y in w["years"]:
        df = fetch_hourly(w["lat"], w["lon"], f"{y}-{w['season'][0]}", f"{y}-{w['season'][1]}")
        frames.append(df)
        days += [str(d) for d in hottest_days(df, w["n_hottest_per_year"])]
        grid_point = (df.attrs["grid_lat"], df.attrs["grid_lon"])
    hourly = pd.concat(frames, ignore_index=True)
    hourly.to_csv(out / "hourly.csv", index=False, lineterminator="\n")
    info = {
        "source": "Open-Meteo archive API, best match (CC BY 4.0, Weather data by Open-Meteo.com)",
        "requested_point": [w["lat"], w["lon"]],
        "grid_point_used": list(grid_point),
        "hot_days": days,
    }
    (out / "hot_days.json").write_text(json.dumps(info, indent=2), newline="\n")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--zones", nargs="*", help="subset of zones (default: all)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(cfg["out_dir"])
    zones = yaml.safe_load(Path(cfg["zones_file"]).read_text())
    m = cfg["margin_deg"]
    summaries = {}
    for name, z in zones.items():
        if a.zones and name not in a.zones:
            continue
        w0, s0, e0, n0 = z["bbox"]
        zcfg = {k: v for k, v in cfg.items() if k not in ("weather", "zones_file", "margin_deg")}
        zcfg.update(
            name=name,
            bbox=[w0 - m, s0 - m, e0 + m, n0 + m],
            zone_bbox=z["bbox"],
            out_dir=str(out / name),
        )
        print(f"==== zone {name}", flush=True)
        s = build(zcfg)
        summaries[name] = {k: s[k] for k in ("n_scenes", "valid_fraction", "class_share_valid")}
    info = build_weather(cfg, out / "weather")
    print(json.dumps({"zones": summaries, "hot_days": info["hot_days"]}, indent=2))


if __name__ == "__main__":
    main()
