"""Training / validation curves for one or more runs, plus a summary table.

    python scripts/plot_curves.py --runs <results dir> [<results dir> ...] --out figures/<name>

Each results dir is results/<model>/<run_id>/ containing events.jsonl (one line per
epoch, written by scripts/train.py). Writes <out>.png, <out>.pdf and <out>.json
(best epoch, best val mIoU, per-class IoU at best, plateau epoch, seconds per epoch,
samples per GPU check).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASSES = ["tree", "building", "impervious/bare", "water/low veg"]
# Okabe-Ito, colourblind-safe
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def summarise(run_dir: Path) -> dict:
    ev = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()]
    cfg_name = run_dir.parent.name
    miou = [e["val_miou"] for e in ev]
    best_i = max(range(len(ev)), key=lambda i: miou[i])
    best = miou[best_i]
    plateau = next(i for i, m in enumerate(miou) if m >= 0.99 * best)
    hours = ev[-1]["elapsed_h"]
    spr = [tuple(e["samples_per_rank"]) for e in ev]
    return {
        "name": cfg_name,
        "run": run_dir.name,
        "epochs": len(ev),
        "best_epoch": ev[best_i]["epoch"],
        "best_val_miou": best,
        "best_val_per_class_iou": dict(zip(CLASSES, ev[best_i]["val_per_class_iou"], strict=True)),
        "last_val_miou": miou[-1],
        "first_epoch_reaching_99pct_of_best": ev[plateau]["epoch"],
        "seconds_per_epoch": round(hours * 3600 / len(ev), 2),
        "samples_per_rank_constant": len(set(spr)) == 1,
        "samples_per_rank": list(spr[0]),
        "peak_mem_gib_rank0": max(e["rank0_peak_mem_gib"] for e in ev),
        "_curves": {
            "epoch": [e["epoch"] for e in ev],
            "train_loss": [e["train_loss"] for e in ev],
            "val_miou": miou,
        },
    }


def _overlap_check():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_figures", Path(__file__).with_name("make_figures.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.check_no_overlap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [summarise(Path(r)) for r in a.runs]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    # Colour = model, line style = run (seed). Every run is drawn; one legend entry
    # per model. (An earlier version zipped runs with 6 colours and dropped runs 7+.)
    names = list(dict.fromkeys(r["name"] for r in runs))
    if len(names) > len(COLORS):
        raise ValueError(f"more models ({len(names)}) than colours ({len(COLORS)})")
    styles = ["-", "--", ":", "-."]
    seen: dict[str, int] = {}
    for r in runs:
        c = COLORS[names.index(r["name"])]
        k = seen[r["name"]] = seen.get(r["name"], -1) + 1
        ls = styles[k % len(styles)]
        label = r["name"] if k == 0 else None
        cur = r["_curves"]
        ax1.plot(cur["epoch"], cur["train_loss"], color=c, ls=ls, lw=1.2, label=label)
        ax2.plot(cur["epoch"], cur["val_miou"], color=c, ls=ls, lw=1.2, label=label)
        ax2.plot(r["best_epoch"], r["best_val_miou"], "o", color=c, ms=4)
    ax1.set(xlabel="epoch", ylabel="training loss (soft CE + Dice)", title="Training loss")
    ax2.set(xlabel="epoch", ylabel="validation mIoU", title="Validation mIoU (dot = best)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    _overlap_check()(fig, out.name)  # same no-overlap rule as scripts/make_figures.py
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    table = [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]
    out.with_suffix(".json").write_text(json.dumps(table, indent=2), newline="\n")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
