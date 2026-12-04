"""Export every number and figure the paper uses (no number is typed into the .tex by hand).

    python scripts/export_paper.py [--paper ../thermowalk-paper]

Writes <paper>/generated/numbers.tex (one \\newcommand per number, with the source file
in a comment) and copies the figure PDFs to <paper>/figures/. Inputs are the committed
Kaggle outputs in results/kaggle/ and figures/ (run scripts/make_figures.py first).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "kaggle"
ZONES = {
    "old_dhaka": "OldDhaka",
    "gulshan_banani": "Gulshan",
    "uttara": "Uttara",
    "gazipur": "Gazipur",
}
HOURS = {"09:00": "Nine", "12:00": "Noon", "15:00": "Three", "17:30": "FiveThirty"}
VARIANTS = {
    "full": "Full",
    "buildings_only": "BldgOnly",
    "static_canopy": "StaticCanopy",
    "no_seg_update": "NoSegUpdate",
    "weather_off": "WeatherOff",
    "coarse_10m": "CoarseTen",
}
FIGURES = [
    "fig_diurnal",
    "fig_sun_elevation",
    "fig_pareto",
    "fig_ablation",
    "fig_h1",
    "fig_h2",
    "fig_weather",
    "curves_all_seeds",
]


class Macros:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.names: set[str] = set()

    def add(self, name: str, value, src: str, fmt: str = "") -> None:
        if not name.isalpha():
            raise ValueError(f"LaTeX macro names must be letters only: {name}")
        if name in self.names:
            raise ValueError(f"duplicate macro {name}")
        self.names.add(name)
        text = format(value, fmt) if fmt else str(value)
        if fmt and text.startswith("-"):  # typographic minus in text and math mode
            text = r"\ensuremath{-}" + text[1:]
        self.lines.append(f"\\newcommand{{\\{name}}}{{{text}}} % {src}")

    def pct(self, name: str, d: dict, src: str) -> None:
        """Median with bootstrap CI: \\name, \\nameLo, \\nameHi (one decimal, no % sign)."""
        self.add(name, d["median"], src, ".1f")
        self.add(name + "Lo", d["ci95"][0], src, ".1f")
        self.add(name + "Hi", d["ci95"][1], src, ".1f")


def build(m: Macros) -> None:
    # ---------------- data and splits
    sp = json.loads((RES / "ssr-data-splits" / "strat_split_summary.json").read_text())
    src = "results/kaggle/ssr-data-splits/strat_split_summary.json"
    for k, n in [("train", "Train"), ("val", "Val"), ("test", "Test")]:
        m.add(f"NTiles{n}", sp[k]["n"], src)
    m.add("NTiles", sum(sp[k]["n"] for k in ("train", "val", "test")), src)
    m.add("DenseWeight", sp["config"]["oversample"]["dense_weight"], src, "g")

    # ---------------- validation (model selection)
    val = json.loads((ROOT / "figures" / "seeds_val_summary.json").read_text())
    src = "figures/seeds_val_summary.json"
    for mid, n in [
        ("unet_r34", "Unet"),
        ("segformer_b2", "Segformer"),
        ("deeplabv3plus_r50", "Deeplab"),
    ]:
        v = np.array([r["miou"] for r in val[mid]["per_seed"]])
        m.add(f"Val{n}", v.mean(), src, ".3f")
        m.add(f"Val{n}Sd", v.std(ddof=1), src, ".3f")

    # ---------------- H1
    h1 = json.loads((RES / "ssr-eval-h1" / "h1_test.json").read_text())
    src = "results/kaggle/ssr-eval-h1/h1_test.json"
    m.add("HOneTiles", h1["n_tiles"], src)
    m.add(
        "HOnePixels",
        f"{h1['references']['worldcover_2021']['n_pixels']:,}".replace(",", "{,}"),
        src,
    )
    cls = ["Tree", "Built", "Water"]
    for mid, n in [
        ("unet_r34", "Unet"),
        ("segformer_b2", "Segformer"),
        ("deeplabv3plus_r50", "Deeplab"),
    ]:
        a = np.array(
            [
                r["shared3"]["per_class_iou"] + [r["shared3"]["miou"]]
                for r in h1["runs"]
                if r["model"] == mid
            ]
        )
        assert len(a) == 3, mid
        for i, c in enumerate(cls + ["MIoU"]):
            m.add(f"HOne{n}{c}", a[:, i].mean(), src, ".3f")
            m.add(f"HOne{n}{c}Sd", a[:, i].std(ddof=1), src, ".3f")
    for rid, n in [("worldcover_2021", "WorldCover"), ("io_lulc_2023", "ImpactObs")]:
        r = h1["references"][rid]
        for i, c in enumerate(cls):
            m.add(f"HOne{n}{c}", r["per_class_iou"][i], src, ".3f")
        m.add(f"HOne{n}MIoU", r["miou"], src, ".3f")

    # ---------------- H2
    h2 = json.loads((RES / "ssr-eval-h2" / "h2_results.json").read_text())
    src = "results/kaggle/ssr-eval-h2/h2_results.json"
    m.add("HTwoTiles", h2["n_test_tiles"], src)
    m.add("HTwoModel", h2["model_h2"]["iou_mean"], src, ".3f")
    m.add("HTwoModelSd", h2["model_h2"]["iou_std"], src, ".3f")
    m.add(
        "HTwoModelPrec", np.mean([r["precision"] for r in h2["model_h2"]["per_seed"]]), src, ".3f"
    )
    m.add("HTwoModelRec", np.mean([r["recall"] for r in h2["model_h2"]["per_seed"]]), src, ".3f")
    m.add("HTwoCopy", h2["copy_2021"]["iou"], src, ".3f")
    m.add("HTwoCopyPrec", h2["copy_2021"]["precision"], src, ".3f")
    m.add("HTwoCopyRec", h2["copy_2021"]["recall"], src, ".3f")
    d = h2["difference_model_minus_copy"]
    m.add("HTwoDiff", d["value"], src, ".3f")
    m.add("HTwoDiffLo", d["ci95"][0], src, ".3f")
    m.add("HTwoDiffHi", d["ci95"][1], src, ".3f")
    m.add("HTwoRef", h2["reference_unet_2023_trained"]["iou_mean"], src, ".3f")
    lst = (RES / "ssr-data-h2" / "h2_train.txt").read_text().split()
    m.add("HTwoTrainTileYears", len(lst), "results/kaggle/ssr-data-h2/h2_train.txt")

    # ---------------- routing H3 to H6
    rr = json.loads((RES / "ssr-routing" / "analysis" / "routing_results.json").read_text())
    src = "results/kaggle/ssr-routing/analysis/routing_results.json"
    m.add("NPairs", sum(rr["n_pairs_per_zone"].values()), src)
    m.add("NPairsZone", rr["n_pairs_per_zone"]["old_dhaka"], src)
    m.add("NDays", rr["n_days"], src)
    for hh in ("12:00", "15:00"):
        v = rr["H3"]["by_hour"][hh]
        m.pct(f"HThree{HOURS[hh]}Red", v["reduction"], src)
        m.pct(f"HThree{HOURS[hh]}Det", v["detour"], src)
    ps = [t["p_holm"] for t in rr["H3"]["wilcoxon_per_zone_hour"]]
    exp = int(np.floor(np.log10(max(ps))))  # upper bound, rounded UP, so "p <= bound" holds
    mant = int(np.ceil(max(ps) / 10.0**exp - 1e-12))
    m.add(
        "HThreeMaxPHolm",
        rf"{mant}\times 10^{{{int(exp)}}}",
        src + " (all 16 zone-hours; use in math mode)",
    )
    for t in rr["H3"]["wilcoxon_per_zone_hour"]:
        m.add(f"Red{ZONES[t['zone']]}{HOURS[t['hour']]}", t["median_reduction"], src, ".1f")
    m.add("HFourShare", 100 * rr["H4"]["share_pairs_jaccard_below_0.7"], src, ".0f")
    for z, v in rr["H4"]["by_zone"].items():
        m.add(f"HFour{ZONES[z]}", 100 * v, src, ".0f")
    m.pct("HFiveUttara", rr["H5"]["uttara"], src)
    m.pct("HFiveOldDhaka", rr["H5"]["old_dhaka"], src)
    m.add("HFiveP", rr["H5"]["mann_whitney_p_one_sided"], src, ".2f")
    m.pct("HSixFull", rr["H6"]["full"], src)
    m.pct("HSixBldg", rr["H6"]["buildings_only"], src)
    m.add("HSixRel", 100 * rr["H6"]["relative_change"], src, ".0f")
    for r in rr["by_variant_hour"]:
        n = f"{VARIANTS[r['variant']]}{HOURS[r['hour']]}"
        m.add(f"Red{n}", r["reduction_median"], src, ".1f")
        m.add(f"Det{n}", r["detour_median"], src, ".1f")
    for r in rr["pareto_1500"]:
        a = {1.0: "One", 1.5: "OneHalf", 2.0: "Two", 3.0: "Three", 5.0: "Five"}[r["aversion"]]
        m.add(f"ParetoRed{a}", r["reduction_median"], src, ".1f")
        m.add(f"ParetoDet{a}", r["detour_median"], src, ".1f")

    # ---------------- H8
    h8 = json.loads((RES / "ssr-routing-h8" / "analysis" / "h8_results.json").read_text())
    src = "results/kaggle/ssr-routing-h8/analysis/h8_results.json"
    m.add("HEightPairs", h8["n_pairs"], src)
    m.pct("HEightRed", h8["reduction"], src)
    m.pct("HEightDet", h8["detour"], src)
    for z, v in h8["by_zone"].items():
        m.pct(f"HEight{ZONES[z]}Red", v["reduction"], src)
        m.add(f"HEight{ZONES[z]}Det", v["detour"]["median"], src, ".1f")

    # ---------------- zones and weather
    for z, n in ZONES.items():
        meta = json.loads((RES / "ssr-routing" / "routing" / f"{z}_meta.json").read_text())
        m.add(
            f"Nodes{n}",
            f"{meta['graph']['nodes']:,}".replace(",", "{,}"),
            f"results/kaggle/ssr-routing/routing/{z}_meta.json",
        )
    hd = json.loads((RES / "ssr-zones-data" / "weather" / "hot_days.json").read_text())
    m.add("NHotDays", len(hd["hot_days"]), "results/kaggle/ssr-zones-data/weather/hot_days.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=str(ROOT.parent / "thermowalk-paper"))
    a = ap.parse_args()
    paper = Path(a.paper)
    (paper / "generated").mkdir(parents=True, exist_ok=True)
    (paper / "figures").mkdir(exist_ok=True)
    m = Macros()
    build(m)
    head = (
        "% Generated by solar-shade-router/scripts/export_paper.py. Do not edit by hand.\n"
        "% Percentages are medians (one decimal, no % sign); Lo/Hi = bootstrap 95% CI.\n"
    )
    (paper / "generated" / "numbers.tex").write_text(
        head + "\n".join(m.lines) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {len(m.lines)} macros to {paper / 'generated' / 'numbers.tex'}")
    for f in FIGURES:
        src = ROOT / "figures" / f"{f}.pdf"
        shutil.copy2(src, paper / "figures" / src.name)
    print(f"copied {len(FIGURES)} figures to {paper / 'figures'}")


if __name__ == "__main__":
    main()
