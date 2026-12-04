"""Paper and README figures from committed Kaggle results (no new computation of results).

    python scripts/make_figures.py [--out figures] [--readme README.md]

Inputs (all in the repo, written by Kaggle notebooks):
  results/kaggle/ssr-routing/      routing H3 to H6 (routes as *_routes.csv.gz, analysis JSON)
  results/kaggle/ssr-routing-h8/   H8 confirmatory 17:30 test
  results/kaggle/ssr-eval-h1/      H1 test evaluation
  results/kaggle/ssr-eval-h2/      H2 temporal update
  results/kaggle/ssr-zones-data/   hourly weather of the study period
  results/kaggle/ssr-train-*/      training events.jsonl (curves via scripts/plot_curves.py)

Every median recomputed here from the per-trip tables is checked against the reported
JSON (same definition as scripts/analyze_routing.py) and the script stops on a mismatch.
Outputs: figures/fig_*.pdf and .png (Okabe-Ito colours, colour-blind safe), a dark
variant of the README key figure, and figures/results_table.md, which is also written
into README.md between the results markers.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "kaggle"
# Okabe-Ito palette
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
    "grey": "#999999",
}
ZONES = {  # zone id -> (label, colour, marker)
    "old_dhaka": ("Old Dhaka", OI["vermillion"], "o"),
    "gulshan_banani": ("Gulshan-Banani", OI["blue"], "s"),
    "uttara": ("Uttara", OI["green"], "^"),
    "gazipur": ("Gazipur", OI["purple"], "D"),
}
HOURS = ["09:00", "12:00", "15:00", "17:30"]
MARK_START, MARK_END = "<!-- results:start -->", "<!-- results:end -->"


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AR = _load_module("analyze_routing")  # pair_level, median_ci: the reported definitions


def _style(dark: bool = False) -> None:
    plt.rcdefaults()
    if dark:
        plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )
    if dark:
        plt.rcParams.update({"figure.facecolor": "#0d1117", "axes.facecolor": "#0d1117"})


def _bboxes_overlap(a, b, pad: float = 1.0) -> bool:
    return a.x0 < b.x1 - pad and b.x0 < a.x1 - pad and a.y0 < b.y1 - pad and b.y0 < a.y1 - pad


def check_no_overlap(fig, name: str) -> None:
    """Stop if any two texts overlap, a text leaves the figure, or a legend or annotation
    covers plotted data (bars, markers, line vertices, error bars), in display pixels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    texts, legends, data = [], [], []
    for ax in fig.axes:
        leg = ax.get_legend()
        leg_texts = set(leg.get_texts()) | {leg.get_title()} if leg else set()
        if leg:
            legends.append(("legend", leg.get_window_extent(r)))
        cands = [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts]
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        cands += [t for t in ax.get_xticklabels() if x0 <= t.get_position()[0] <= x1]
        cands += [t for t in ax.get_yticklabels() if y0 <= t.get_position()[1] <= y1]
        for t in cands:
            if t.get_visible() and t.get_text().strip() and t not in leg_texts:
                texts.append((repr(t.get_text()), t.get_window_extent(r)))
        for t in ax.texts:  # annotations and labels must not sit on data either
            if t.get_text().strip():
                legends.append((repr(t.get_text()), t.get_window_extent(r)))
        for pch in ax.patches:  # bars
            data.append(pch.get_window_extent(r))
        for ln in ax.lines:
            if ln.get_gid() == "guide":  # reference lines (thresholds, hour marks)
                continue
            xy = ln.get_xydata()
            if len(xy) and ln.get_visible():
                pts = ax.transData.transform(np.asarray(xy, float))
                ms = max(ln.get_markersize(), 2.0)
                for px, py in pts[np.isfinite(pts).all(1)]:
                    data.append(
                        matplotlib.transforms.Bbox.from_extents(px - ms, py - ms, px + ms, py + ms)
                    )
        for col in ax.collections:  # error bar segments and scatter points
            for path in col.get_paths():
                v = col.get_transform().transform(path.vertices) if path.vertices.size else []
                for px, py in np.asarray(v).reshape(-1, 2) if len(v) else []:
                    if np.isfinite(px) and np.isfinite(py):
                        data.append(
                            matplotlib.transforms.Bbox.from_extents(px - 1, py - 1, px + 1, py + 1)
                        )
            if hasattr(col, "get_offsets") and len(col.get_offsets()):
                for px, py in col.get_offset_transform().transform(col.get_offsets()):
                    data.append(
                        matplotlib.transforms.Bbox.from_extents(px - 3, py - 3, px + 3, py + 3)
                    )
    problems = []
    for i, (na, a) in enumerate(texts):
        if a.x0 < fb.x0 - 1 or a.x1 > fb.x1 + 1 or a.y0 < fb.y0 - 1 or a.y1 > fb.y1 + 1:
            problems.append(f"{na} outside the figure")
        for nb, b in texts[i + 1 :]:
            if _bboxes_overlap(a, b):
                problems.append(f"{na} overlaps {nb}")
    for nl, lb in legends:
        for nt, tb in texts:
            if nt != nl and _bboxes_overlap(lb, tb):
                problems.append(f"{nl} overlaps {nt}")
        if any(_bboxes_overlap(lb, d) for d in data):
            problems.append(f"{nl} covers plotted data")
    if problems:
        raise SystemExit(f"{name}: " + "; ".join(sorted(set(problems))))


def _save(fig, out: Path, name: str, pdf: bool = True) -> None:
    fig.tight_layout()
    check_no_overlap(fig, name)
    fig.savefig(out / f"{name}.png", dpi=200)
    if pdf:
        fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def _check(label: str, got: float, reported: float, tol: float = 1e-6) -> None:
    if abs(got - reported) > tol:
        raise SystemExit(f"{label}: recomputed {got} != reported {reported}")


def load_routes(slug: str) -> pd.DataFrame:
    files = sorted((RES / slug / "routing").glob("*_routes.csv.gz"))
    if not files:
        raise SystemExit(f"no route tables in {RES / slug / 'routing'}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# ---------------------------------------------------------------- routing figures
def fig_diurnal(P: pd.DataFrame, rr: dict, h8: dict, out: Path, dark: bool = False) -> None:
    """Main finding: the gain depends on the hour. Medians of pair-level means, 95% CI."""
    _style(dark)
    fg = "white" if dark else "black"
    m = P[(P.variant == "full") & (P.aversion == 2.0)]
    pooled = {h: AR.median_ci(m[m.hour == h].reduction.to_numpy()) for h in HOURS}
    for h in ("12:00", "15:00"):  # consistency with the reported H3 numbers
        _check(f"H3 {h}", pooled[h]["median"], rr["H3"]["by_hour"][h]["reduction"]["median"])
    det = {h: AR.median_ci(m[m.hour == h].detour.to_numpy()) for h in HOURS}
    x = np.arange(len(HOURS))
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1.6, 1]})
    for z, (lab, c, mk) in ZONES.items():
        d = m[m.zone == z]
        ax[0].plot(
            x,
            [d[d.hour == h].reduction.median() for h in HOURS],
            mk + "-",
            color=c,
            ms=4,
            lw=1.1,
            alpha=0.85,
            label=lab,
        )
    med = [pooled[h]["median"] for h in HOURS]
    lo = [pooled[h]["median"] - pooled[h]["ci95"][0] for h in HOURS]
    hi = [pooled[h]["ci95"][1] - pooled[h]["median"] for h in HOURS]
    ax[0].errorbar(
        x,
        med,
        yerr=[lo, hi],
        fmt="o-",
        color=fg,
        lw=2,
        ms=5,
        capsize=3,
        label="All zones (H3 trips)",
        zorder=5,
    )
    r8 = h8["reduction"]
    ax[0].errorbar(
        [x[-1] + 0.18],
        [r8["median"]],
        yerr=[[r8["median"] - r8["ci95"][0]], [r8["ci95"][1] - r8["median"]]],
        fmt="D",
        mfc="none",
        color=fg,
        ms=6,
        capsize=3,
        mew=1.5,
        label="All zones, new trips (H8)",
        zorder=6,
    )
    ax[0].axhline(10, color=OI["grey"], ls=":", lw=1, gid="guide")
    ax[0].text(1.5, 10.6, "10% threshold", fontsize=7, color=OI["grey"], ha="center")
    ax[0].set(
        xticks=x,
        xticklabels=HOURS,
        xlabel="local time (hot days, Apr-May)",
        ylabel="sunlit distance avoided (%)",
        title="(a) Reduction vs shortest route",
    )
    ax[0].legend(fontsize=7, loc="upper left")
    dm = [det[h]["median"] for h in HOURS]
    dl = [det[h]["median"] - det[h]["ci95"][0] for h in HOURS]
    dh = [det[h]["ci95"][1] - det[h]["median"] for h in HOURS]
    ax[1].errorbar(x, dm, yerr=[dl, dh], fmt="o-", color=fg, lw=2, ms=5, capsize=3)
    d8 = h8["detour"]
    ax[1].errorbar(
        [x[-1] + 0.18],
        [d8["median"]],
        yerr=[[d8["median"] - d8["ci95"][0]], [d8["ci95"][1] - d8["median"]]],
        fmt="D",
        mfc="none",
        color=fg,
        ms=6,
        capsize=3,
        mew=1.5,
    )
    ax[1].set(
        xticks=x,
        xticklabels=HOURS,
        xlabel="local time",
        ylabel="extra walking (%)",
        title="(b) Detour",
        ylim=(0, None),
    )
    fig.tight_layout()
    _save(fig, out, "fig_diurnal_dark" if dark else "fig_diurnal", pdf=not dark)


def fig_sun_elevation(raw: pd.DataFrame, out: Path) -> None:
    """Descriptive: per zone, day and hour, median trip reduction vs sun elevation."""
    _style()
    d = raw[(raw.variant == "full") & (raw.aversion == 2.0)].copy()
    d["reduction"] = np.where(d.short_sun > 0, 100 * (1 - d.route_sun / d.short_sun), 0.0)
    g = (
        d.groupby(["zone", "day", "hour"])
        .agg(elev=("sun_elevation", "mean"), red=("reduction", "median"))
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for z, (lab, c, mk) in ZONES.items():
        s = g[g.zone == z]
        ax.scatter(s.elev, s.red, s=12, color=c, marker=mk, alpha=0.7, label=lab, lw=0)
    ax.set(
        xlabel="sun elevation (degrees)",
        ylabel="median sunlit distance avoided (%)",
        title="One point per zone, day and hour",
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out, "fig_sun_elevation")


def fig_pareto(rr: dict, out: Path) -> None:
    _style()
    par = pd.DataFrame(rr["pareto_1500"])
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot(par.detour_median, par.reduction_median, "o-", color=OI["blue"])
    for _, r in par.iterrows():  # labels up-left of each point, inside the axes
        ax.annotate(
            f"a = {r.aversion:g}",
            (r.detour_median, r.reduction_median),
            textcoords="offset points",
            xytext=(-6, 5),
            ha="right",
            fontsize=7,
        )
    ax.set_xlim(-0.35, par.detour_median.max() * 1.08)
    ax.set_ylim(-0.6, par.reduction_median.max() * 1.15)
    ax.set(
        xlabel="median detour (%)",
        ylabel="median sunlit distance avoided (%)",
        title="Sun aversion trade-off, 15:00",
    )
    fig.tight_layout()
    _save(fig, out, "fig_pareto")


VARIANTS = {  # id -> label, in plotting order
    "full": "Full model",
    "buildings_only": "Buildings only (no trees)",
    "static_canopy": "Canopy only, no sun geometry",
    "no_seg_update": "No segmentation update",
    "weather_off": "Weather multiplier off",
    "coarse_10m": "10 m shadows",
}


def fig_ablation(rr: dict, out: Path) -> None:
    _style()
    t = pd.DataFrame(rr["by_variant_hour"])
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    y = np.arange(len(VARIANTS))
    for k, (h, c) in enumerate([("15:00", OI["orange"]), ("17:30", OI["blue"])]):
        vals = [
            float(t[(t.variant == v) & (t.hour == h)].reduction_median.iloc[0]) for v in VARIANTS
        ]
        ax.barh(y + (k - 0.5) * 0.38, vals, height=0.36, color=c, label=h)
    ax.set(
        yticks=y,
        yticklabels=list(VARIANTS.values()),
    )
    ax.set_xlabel("sunlit distance avoided (%)", loc="right")  # centred would overflow
    ax.invert_yaxis()
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.2)
    fig.tight_layout()
    _save(fig, out, "fig_ablation")


# ---------------------------------------------------------------- segmentation figures
H1_METHODS = {  # id -> label, colour
    "unet_r34": ("U-Net R34 (ours)", OI["blue"]),
    "segformer_b2": ("SegFormer-B2", OI["sky"]),
    "deeplabv3plus_r50": ("DeepLabV3+ R50", OI["green"]),
    "worldcover_2021": ("ESA WorldCover 2021", OI["orange"]),
    "io_lulc_2023": ("Impact Observatory 2023", OI["vermillion"]),
}
H1_CLASSES = ["Tree", "Built-up or bare", "Water or low veg.", "mIoU"]


def h1_table(h1: dict) -> dict:
    rows = {}
    for mid in H1_METHODS:
        if mid in h1["references"]:
            r = h1["references"][mid]
            rows[mid] = (np.array(r["per_class_iou"] + [r["miou"]]), None)
        else:
            a = np.array(
                [
                    r["shared3"]["per_class_iou"] + [r["shared3"]["miou"]]
                    for r in h1["runs"]
                    if r["model"] == mid
                ]
            )
            if len(a) != 3:
                raise SystemExit(f"{mid}: expected 3 seeds, found {len(a)}")
            rows[mid] = (a.mean(0), a.std(0, ddof=1))
    return rows


def fig_h1(h1: dict, out: Path) -> dict:
    _style()
    rows = h1_table(h1)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    x = np.arange(len(H1_CLASSES))
    w = 0.16
    for k, (mid, (lab, c)) in enumerate(H1_METHODS.items()):
        mean, sd = rows[mid]
        ax.bar(
            x + (k - 2) * w, mean, w, yerr=sd, color=c, label=lab, capsize=2, error_kw={"lw": 0.8}
        )
    ax.set(
        xticks=x,
        xticklabels=H1_CLASSES,
        ylabel="IoU (test split)",
        ylim=(0, 1),
        title="Land cover vs automatic labels, 67 test tiles (3 shared classes)",
    )
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    _save(fig, out, "fig_h1")
    return rows


def fig_h2(h2: dict, out: Path) -> None:
    _style()
    labels = ["U-Net trained\n2017-2021", "Copy 2021\nbuilding map", "U-Net trained\n2023 (ref.)"]
    vals = [
        h2["model_h2"]["iou_mean"],
        h2["copy_2021"]["iou"],
        h2["reference_unet_2023_trained"]["iou_mean"],
    ]
    ref = [r["iou"] for r in h2["reference_unet_2023_trained"]["per_seed"]]
    sds = [h2["model_h2"]["iou_std"], np.nan, float(np.std(ref, ddof=1))]  # copy: no seeds
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.bar(labels, vals, yerr=sds, capsize=3, color=[OI["blue"], OI["orange"], OI["grey"]])
    for i, v in enumerate(vals):
        top = v + (0.0 if np.isnan(sds[i]) else sds[i])
        ax.text(i, top + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set(
        ylabel="building IoU vs 2023 labels", ylim=(0, 0.7), title="H2: updating the building layer"
    )
    fig.tight_layout()
    _save(fig, out, "fig_h2")


# ---------------------------------------------------------------- weather
def fig_weather(out: Path) -> None:
    from solar_shade_router.weather import heat_index_c

    _style()
    w = pd.read_csv(RES / "ssr-zones-data" / "weather" / "hourly.csv", parse_dates=["time"])
    days = json.loads((RES / "ssr-zones-data" / "weather" / "hot_days.json").read_text())
    w = w[w.time.dt.strftime("%Y-%m-%d").isin(days["hot_days"])].copy()
    w["hi"] = heat_index_c(w.temperature_2m.to_numpy(), w.relative_humidity_2m.to_numpy())
    w["hour"] = w.time.dt.hour
    g = w.groupby("hour")
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for col, lab, c in [
        ("temperature_2m", "air temperature", OI["orange"]),
        ("hi", "heat index (NWS)", OI["vermillion"]),
    ]:
        q = g[col].quantile([0.1, 0.5, 0.9]).unstack()
        ax.fill_between(q.index, q[0.1], q[0.9], color=c, alpha=0.2, lw=0)
        ax.plot(q.index, q[0.5], color=c, label=lab)
    for h in (9, 12, 15, 17.5):
        ax.axvline(h, color=OI["grey"], ls=":", lw=0.8, gid="guide")
    ax.set(
        xlabel="local hour (Asia/Dhaka)",
        ylabel="degrees C",
        xlim=(0, 23),
        ylim=(w[["temperature_2m", "hi"]].min().min() - 1, w["hi"].max() + 6),  # legend headroom
        title=f"{len(days['hot_days'])} hottest days (median, 10-90%)",
    )
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    _save(fig, out, "fig_weather")


# ---------------------------------------------------------------- README table
def results_table(rr: dict, h8: dict, h1rows: dict, h2: dict) -> str:
    def ci(d):
        return f"{d['median']:.1f}% [{d['ci95'][0]:.1f}, {d['ci95'][1]:.1f}]"

    yn = {True: "yes", False: "no"}
    u, wc = h1rows["unet_r34"], h1rows["worldcover_2021"]
    h3 = rr["H3"]["by_hour"]
    h5 = rr["H5"]
    h4share = rr["H4"]["share_pairs_jaccard_below_0.7"]
    lines = [
        "| Hypothesis | Result (test split or 200 trips x 20 hot days) | Supported |",
        "|---|---|---|",
        f"| H1 segmentation beats open land-cover maps | 3-class mIoU U-Net {u[0][3]:.3f} "
        f"± {u[1][3]:.3f} vs WorldCover {wc[0][3]:.3f}, Impact Observatory "
        f"{h1rows['io_lulc_2023'][0][3]:.3f} | yes |",
        f"| H2 temporal training beats copying the 2021 map | building IoU "
        f"{h2['model_h2']['iou_mean']:.3f} vs {h2['copy_2021']['iou']:.3f} "
        f"(difference {h2['difference_model_minus_copy']['value']:+.3f}) | "
        f"{yn[h2['supported']]} |",
        f"| H3 >= 10% less sun at 12:00 and 15:00 | 12:00 {ci(h3['12:00']['reduction'])}, "
        f"15:00 {ci(h3['15:00']['reduction'])} | {yn[rr['H3']['supported']]} |",
        f"| H4 routes change during the day | {100 * h4share:.0f}% of trips change route "
        f"09:00 vs 15:00 | {yn[rr['H4']['supported']]} |",
        f"| H5 smaller gain in planned Uttara than Old Dhaka | Uttara {ci(h5['uttara'])} vs "
        f"Old Dhaka {ci(h5['old_dhaka'])} | {yn[h5['supported']]} |",
        f"| H6 trees matter | {ci(rr['H6']['full'])} with trees vs "
        f"{ci(rr['H6']['buildings_only'])} buildings only | {yn[rr['H6']['supported']]} |",
        f"| H8 >= 10% less sun at 17:30 (new trips) | {ci(h8['reduction'])}, detour "
        f"{ci(h8['detour'])} | {yn[h8['supported']]} |",
        "| H7 comparison with Google routes | not run (see PLAN.md) | n/a |",
    ]
    src = (
        "Generated by `scripts/make_figures.py` from `results/kaggle/ssr-eval-h1`, "
        "`ssr-eval-h2`, `ssr-routing` and `ssr-routing-h8`. Segmentation: mean ± SD over 3 "
        "seeds. Routing: median trip reduction of sunlit distance vs the shortest route, "
        "bootstrap 95% CI."
    )
    return "\n".join(lines) + "\n\n" + src + "\n"


def write_readme_table(readme: Path, table: str) -> None:
    text = readme.read_text(encoding="utf-8")
    if MARK_START not in text or MARK_END not in text:
        print(f"{readme}: no results markers, table not inserted")
        return
    a, rest = text.split(MARK_START, 1)
    _, b = rest.split(MARK_END, 1)
    readme.write_text(a + MARK_START + "\n" + table + MARK_END + b, encoding="utf-8", newline="\n")
    print("updated results table in", readme)


def training_curves(out: Path) -> None:
    """Training curves (scripts/plot_curves.py) from the committed Kaggle events.jsonl."""
    conv = sorted((RES / "ssr-train-convergence" / "results").glob("*/*_seed0"))
    more = sorted((RES / "ssr-train-seeds-1-2" / "results").glob("*/*_seed[12]"))
    if len(conv) != 3 or len(more) != 6:
        raise SystemExit(f"expected 3 + 6 training runs, found {len(conv)} + {len(more)}")
    for runs, name in [(conv, "convergence_seed0"), (sorted(conv + more), "curves_all_seeds")]:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "plot_curves.py"),
                "--runs",
                *map(str, runs),
                "--out",
                str(out / name),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        print("wrote", out / f"{name}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--readme", default=str(ROOT / "README.md"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rr = json.loads((RES / "ssr-routing" / "analysis" / "routing_results.json").read_text())
    h8 = json.loads((RES / "ssr-routing-h8" / "analysis" / "h8_results.json").read_text())
    h1 = json.loads((RES / "ssr-eval-h1" / "h1_test.json").read_text())
    h2 = json.loads((RES / "ssr-eval-h2" / "h2_results.json").read_text())

    raw = load_routes("ssr-routing")
    P = AR.pair_level(raw)
    raw8 = load_routes("ssr-routing-h8")
    P8 = AR.pair_level(raw8)
    _check("H8 pooled", float(P8[P8.hour == "17:30"].reduction.median()), h8["reduction"]["median"])

    fig_diurnal(P, rr, h8, out)
    fig_diurnal(P, rr, h8, out, dark=True)
    fig_sun_elevation(raw, out)
    fig_pareto(rr, out)
    fig_ablation(rr, out)
    h1rows = fig_h1(h1, out)
    fig_h2(h2, out)
    fig_weather(out)
    training_curves(out)
    table = results_table(rr, h8, h1rows, h2)
    (out / "results_table.md").write_text(table, encoding="utf-8", newline="\n")
    write_readme_table(Path(a.readme), table)


if __name__ == "__main__":
    main()
