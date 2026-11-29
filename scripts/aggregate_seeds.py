"""Mean and std of best validation scores over seeds, per model.

    python scripts/aggregate_seeds.py --runs <results/<model>/<run_id> ...> --out figures/<name>

Reads each run's events.jsonl (and config.yaml for model name and seed), takes the
best-val-mIoU epoch per run, then groups runs by model. Std is the sample std
(ddof = 1). Writes <out>.json and <out>.md (a table ready for the paper).
Validation only: the test split is never read here.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

CLASSES = ["tree", "building", "impervious_bare", "water_lowveg"]


def best_of(run: Path) -> dict:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ev = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()]
    b = max(ev, key=lambda e: e["val_miou"])
    return {
        "model": cfg["name"],
        "seed": cfg["seed"],
        "run": run.name,
        "epochs": len(ev),
        "best_epoch": b["epoch"],
        "miou": b["val_miou"],
        **dict(zip(CLASSES, b["val_per_class_iou"], strict=True)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [best_of(Path(r)) for r in a.runs]
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    summary = {}
    for m, rs in by.items():
        rs.sort(key=lambda r: r["seed"])
        seeds = [r["seed"] for r in rs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"duplicate seeds for {m}: {seeds}")
        s = {"seeds": seeds, "n": len(rs), "per_seed": rs}
        for k in ["miou", *CLASSES]:
            v = np.array([r[k] for r in rs])
            s[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None}
        summary[m] = s
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), newline="\n")

    def fmt(d):
        return f"{d['mean']:.3f} ± {d['std']:.3f}" if d["std"] is not None else f"{d['mean']:.3f}"

    lines = [
        "| Model | Seeds | Val mIoU | Tree | Building | Impervious/bare | Water/low veg |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, s in sorted(summary.items(), key=lambda kv: -kv[1]["miou"]["mean"]):
        cells = [fmt(s[k]) for k in ["miou", *CLASSES]]
        lines.append(f"| {m} | {','.join(map(str, s['seeds']))} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Best-epoch validation IoU, mean ± sample std over seeds. Test split not used.")
    # explicit UTF-8: the table contains "±", and Windows' default code page (cp1252)
    # would otherwise store it as a single non-UTF-8 byte
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    for m, s in summary.items():
        print(
            m,
            "per seed mIoU:",
            [round(r["miou"], 4) for r in s["per_seed"]],
            "best epochs:",
            [r["best_epoch"] for r in s["per_seed"]],
        )


if __name__ == "__main__":
    main()
