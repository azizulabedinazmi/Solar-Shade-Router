"""Hypothesis tests H3 to H6 from the routing experiment outputs (PLAN.md 6.1).

    python scripts/analyze_routing.py --in <dir with *_routes.csv, *_jaccard.csv> --out <dir>

Writes routing_results.json, routing_results.md and figures (Pareto curve, reduction
by zone and hour). Every number in the paper's routing section comes from here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ZONES_H5 = ("uttara", "old_dhaka")  # (planned grid, irregular)


def pair_level(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["reduction"] = np.where(df.short_sun > 0, 100 * (1 - df.route_sun / df.short_sun), 0.0)
    df["detour"] = 100 * (df.route_len / df.short_len - 1)
    keys = ["zone", "pair", "hour", "variant", "aversion"]
    return df.groupby(keys, as_index=False)[
        ["reduction", "detour", "short_sun", "route_sun"]
    ].mean()


def median_ci(x: np.ndarray, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    res = stats.bootstrap(
        (x,), np.median, n_resamples=10_000, method="percentile", rng=np.random.default_rng(seed)
    )
    ci = res.confidence_interval
    return {"median": float(np.median(x)), "ci95": [float(ci.low), float(ci.high)], "n": len(x)}


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    inp, out = Path(a.inp), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.concat([pd.read_csv(f) for f in sorted(inp.glob("*_routes.csv"))], ignore_index=True)
    jac = pd.concat([pd.read_csv(f) for f in sorted(inp.glob("*_jaccard.csv"))], ignore_index=True)
    P = pair_level(raw)
    main_ = P[(P.variant == "full") & (P.aversion == 2.0)]
    res: dict = {
        "n_pairs_per_zone": main_.groupby("zone").pair.nunique().to_dict(),
        "n_days": int(raw.day.nunique()),
    }

    # H3
    h3 = {}
    for hh in ("12:00", "15:00"):
        d = main_[main_.hour == hh]
        h3[hh] = {"reduction": median_ci(d.reduction), "detour": median_ci(d.detour)}
        h3[hh]["passes"] = h3[hh]["reduction"]["median"] >= 10 and h3[hh]["detour"]["median"] <= 10
    tests = []
    for (z, hh), d in main_.groupby(["zone", "hour"]):
        diff = d.route_sun.to_numpy() - d.short_sun.to_numpy()
        p = (
            stats.wilcoxon(diff, alternative="less", zero_method="zsplit").pvalue
            if np.any(diff)
            else 1.0
        )
        tests.append(
            {"zone": z, "hour": hh, "p": float(p), "median_reduction": float(d.reduction.median())}
        )
    for t, padj in zip(tests, holm([t["p"] for t in tests]), strict=True):
        t["p_holm"] = padj
    res["H3"] = {
        "by_hour": h3,
        "supported": all(v["passes"] for v in h3.values()),
        "wilcoxon_per_zone_hour": tests,
    }

    # H4
    pj = jac.groupby(["zone", "pair"]).jaccard_0900_1500.median()
    share = float((pj < 0.7).mean())
    res["H4"] = {
        "share_pairs_jaccard_below_0.7": share,
        "n_pairs": int(len(pj)),
        "by_zone": (pj < 0.7).groupby(level=0).mean().to_dict(),
        "supported": share >= 0.20,
    }

    # H5 and H6 use the reduction averaged over 12:00 and 15:00
    def avg_1215(variant):
        d = P[(P.variant == variant) & (P.aversion == 2.0) & P.hour.isin(["12:00", "15:00"])]
        return d.groupby(["zone", "pair"]).reduction.mean()

    full = avg_1215("full")
    grid_z, irr_z = ZONES_H5
    present = set(full.index.get_level_values(0))
    res["H5"] = {"all_zones": {z: median_ci(full.loc[z].to_numpy()) for z in sorted(present)}}
    if {grid_z, irr_z} <= present:
        u, o = full.loc[grid_z].to_numpy(), full.loc[irr_z].to_numpy()
        mw = stats.mannwhitneyu(u, o, alternative="less")
        res["H5"].update(
            {
                grid_z: median_ci(u),
                irr_z: median_ci(o),
                "mann_whitney_p_one_sided": float(mw.pvalue),
                "supported": bool(mw.pvalue < 0.05 and np.median(u) < np.median(o)),
            }
        )
    else:  # only in partial (debug) runs
        res["H5"]["supported"] = None
        res["H5"]["note"] = f"not computed: needs zones {grid_z} and {irr_z}"
    bonly = avg_1215("buildings_only")
    mf, mb = float(full.median()), float(bonly.median())
    rel = abs(mf - mb) / mb if mb > 0 else float("inf")
    res["H6"] = {
        "full": median_ci(full.to_numpy()),
        "buildings_only": median_ci(bonly.to_numpy()),
        "relative_change": rel,
        "supported": rel >= 0.25,
    }

    # Descriptive: every variant and hour at a = 2; Pareto at 15:00
    desc = (
        P[P.aversion == 2.0]
        .groupby(["variant", "hour"])
        .agg(reduction_median=("reduction", "median"), detour_median=("detour", "median"))
        .reset_index()
    )
    res["by_variant_hour"] = desc.to_dict(orient="records")
    par = (
        P[(P.variant == "full") & (P.hour == "15:00")]
        .groupby("aversion")
        .agg(reduction_median=("reduction", "median"), detour_median=("detour", "median"))
        .reset_index()
    )
    res["pareto_1500"] = par.to_dict(orient="records")
    (out / "routing_results.json").write_text(json.dumps(res, indent=2), newline="\n")

    def fm(d):
        return f"{d['median']:.1f}% [{d['ci95'][0]:.1f}, {d['ci95'][1]:.1f}]"

    L = [
        "## Routing results (PLAN.md 6.1)",
        "",
        f"{sum(res['n_pairs_per_zone'].values())} OD pairs, {res['n_days']} hot days. "
        "Medians of pair-level means, bootstrap 95% CI.",
        "",
        "| Hypothesis | Result | Threshold | Supported |",
        "|---|---|---|---|",
    ]
    for hh, v in h3.items():
        L.append(
            f"| H3 {hh} | reduction {fm(v['reduction'])}, detour {fm(v['detour'])} | "
            f">= 10% / <= 10% | {'yes' if v['passes'] else 'no'} |"
        )
    L.append(
        f"| H4 | {100 * share:.0f}% of pairs change route (Jaccard < 0.7) | >= 20% | "
        f"{'yes' if res['H4']['supported'] else 'no'} |"
    )
    if res["H5"]["supported"] is None:
        L.append(f"| H5 | {res['H5']['note']} | Uttara lower, p < 0.05 | n/a |")
    else:
        L.append(
            f"| H5 | Uttara {fm(res['H5'][grid_z])} vs Old Dhaka {fm(res['H5'][irr_z])}, "
            f"p = {res['H5']['mann_whitney_p_one_sided']:.3g} | Uttara lower, p < 0.05 | "
            f"{'yes' if res['H5']['supported'] else 'no'} |"
        )
    L.append(
        f"| H6 | full {fm(res['H6']['full'])} vs buildings-only "
        f"{fm(res['H6']['buildings_only'])}, change {100 * rel:.0f}% | >= 25% | "
        f"{'yes' if res['H6']['supported'] else 'no'} |"
    )
    L += [
        "",
        "### Median reduction / detour (%) by variant and hour (a = 2)",
        "",
        "| Variant | " + " | ".join(sorted(desc.hour.unique())) + " |",
        "|---|" + "---|" * desc.hour.nunique(),
    ]
    for var, d in desc.groupby("variant"):
        d = d.set_index("hour")
        L.append(
            f"| {var} | "
            + " | ".join(
                f"{d.loc[h, 'reduction_median']:.1f} / {d.loc[h, 'detour_median']:.1f}"
                for h in sorted(desc.hour.unique())
            )
            + " |"
        )
    (out / "routing_results.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    ax[0].plot(par.detour_median, par.reduction_median, "o-", color="#0072B2")
    for _, r in par.iterrows():
        ax[0].annotate(
            f"a={r.aversion:g}",
            (r.detour_median, r.reduction_median),
            textcoords="offset points",
            xytext=(5, -10),
            fontsize=8,
        )
    ax[0].set(
        xlabel="median detour (%)",
        ylabel="median sunlit-distance reduction (%)",
        title="Trade-off at 15:00 (all zones)",
    )
    hrs = sorted(main_.hour.unique())
    zones = sorted(main_.zone.unique())
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    for i, z in enumerate(zones):
        med = [main_[(main_.zone == z) & (main_.hour == h)].reduction.median() for h in hrs]
        ax[1].plot(hrs, med, "o-", color=colors[i % 4], label=z)
    ax[1].axhline(10, color="grey", ls=":", lw=1)
    ax[1].set(
        xlabel="local time",
        ylabel="median sunlit-distance reduction (%)",
        title="Shade-aware (a = 2) vs shortest, by zone",
    )
    ax[1].legend(frameon=False, fontsize=8)
    for x in ax:
        x.grid(alpha=0.3)
    fig.savefig(out / "routing_results.png", dpi=150)
    fig.savefig(out / "routing_results.pdf")
    print("\n".join(L))


if __name__ == "__main__":
    main()
