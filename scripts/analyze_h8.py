"""H8 verdict (PLAN.md section 6.2): late-afternoon gain on new OD pairs.

    python scripts/analyze_h8.py --in <dir with *_routes.csv> --out <dir>

Pair-level means over the hot days at 17:30 (main shade, a = 2), pooled over all
zones: supported if median reduction >= 10% and median detour <= 10%. Secondary:
per-zone medians and one-sided Wilcoxon tests, Holm-corrected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_routing import holm, median_ci, pair_level  # noqa: E402

HOUR, THRESH_RED, THRESH_DET = "17:30", 10.0, 10.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.concat([pd.read_csv(f) for f in sorted(Path(a.inp).glob("*_routes.csv"))])
    P = pair_level(raw)
    d = P[(P.variant == "full") & (P.aversion == 2.0) & (P.hour == HOUR)]
    red, det = median_ci(d.reduction), median_ci(d.detour)
    res = {
        "hypothesis": "H8 (PLAN.md 6.2)",
        "hour": HOUR,
        "n_pairs": int(len(d)),
        "n_days": int(raw.day.nunique()),
        "reduction": red,
        "detour": det,
        "supported": bool(red["median"] >= THRESH_RED and det["median"] <= THRESH_DET),
        "by_zone": {},
    }
    tests = []
    for z, dz in d.groupby("zone"):
        diff = dz.route_sun.to_numpy() - dz.short_sun.to_numpy()
        p = (
            stats.wilcoxon(diff, alternative="less", zero_method="zsplit").pvalue
            if np.any(diff)
            else 1.0
        )
        tests.append(float(p))
        res["by_zone"][z] = {"reduction": median_ci(dz.reduction), "detour": median_ci(dz.detour)}
    for (z, _), padj in zip(d.groupby("zone"), holm(tests), strict=True):
        res["by_zone"][z]["wilcoxon_p_holm"] = padj
    (out / "h8_results.json").write_text(json.dumps(res, indent=2), newline="\n")

    def fm(x):
        return f"{x['median']:.1f}% [{x['ci95'][0]:.1f}, {x['ci95'][1]:.1f}]"

    lines = [
        "## H8: late-afternoon confirmatory test (PLAN.md 6.2)",
        "",
        f"{res['n_pairs']} new OD pairs (seed 2027), {res['n_days']} hot days, {HOUR}, a = 2.",
        "",
        "| | Reduction | Detour | Supported |",
        "|---|---|---|---|",
        f"| Pooled (all zones) | {fm(red)} | {fm(det)} | {'yes' if res['supported'] else 'no'} |",
    ]
    for z, v in res["by_zone"].items():
        lines.append(
            f"| {z} | {fm(v['reduction'])} | {fm(v['detour'])} | "
            f"Wilcoxon p (Holm) = {v['wilcoxon_p_holm']:.2g} |"
        )
    lines += ["", f"Threshold: median reduction >= {THRESH_RED:g}% and detour <= {THRESH_DET:g}%."]
    (out / "h8_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
