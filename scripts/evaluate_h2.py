"""H2 evaluation (PLAN.md 6.3): do models trained on 2017-2021 predict 2023 buildings
better than copying the 2021 building map?

    python scripts/evaluate_h2.py --tiles-2023 <tiles.tar|dir> --tiles-2021 <tiles_2021.tar|dir>
        --test-list strat_test.txt --h2-runs <results/unet_r34_h2/* ...>
        --h2-norm h2_norm_stats.json
        [--ref-runs <results/unet_r34/* ...> --ref-norm strat_norm_stats.json]
        --checkpoints <roots ...> --out <dir>

Truth: building class (argmax of soft labels) of the 2023 test tiles. Baseline: building
class of the 2021 labels of the same tiles. Pixels valid in both years only.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch

from solar_shade_router.infer import ensemble_probs, load_checkpoint_model

BUILDING = 1


def load(src: Path, names: set[str]) -> dict[str, dict]:
    """Tiles by file name from a tar (any folder inside) or a folder (searched recursively)."""
    out = {}
    if src.is_file():
        with tarfile.open(src) as tf:
            for m in tf:
                n = Path(m.name).name
                if m.isfile() and n in names:
                    z = np.load(io.BytesIO(tf.extractfile(m).read()))
                    out[n] = {k: z[k] for k in ("image", "target", "valid")}
    else:
        for f in src.rglob("*.npz"):
            if f.name in names:
                z = np.load(f)
                out[f.name] = {k: z[k] for k in ("image", "target", "valid")}
    if missing := names - set(out):
        raise FileNotFoundError(
            f"{len(missing)} tiles missing in {src}, e.g. {sorted(missing)[:3]}"
        )
    return out


def counts(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    p, t = pred[mask], truth[mask]
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum()], dtype=np.int64)  # tp fp fn


def scores(c: np.ndarray) -> dict:
    tp, fp, fn = (float(x) for x in c)
    return {
        "iou": tp / max(tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
    }


def model_counts(runs, norm, ckpts, tiles, device) -> list[np.ndarray]:
    """Per run: array (n_tiles, 3) of building tp/fp/fn on the 2023 images."""
    out = []
    for r in runs:
        m = load_checkpoint_model(Path(r), ckpts, device)
        per = []
        for t in tiles:
            img = t["image23"].astype(np.float32)
            img[:, ~t["valid23"]] = np.nan  # same preparation as training tiles
            probs = ensemble_probs([m], img, norm, device)
            per.append(counts(np.nan_to_num(probs).argmax(0) == BUILDING, t["truth"], t["mask"]))
        out.append(np.array(per))
        print(Path(r).name, scores(out[-1].sum(0)), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-2023", required=True)
    ap.add_argument("--tiles-2021", required=True)
    ap.add_argument("--test-list", required=True)
    ap.add_argument("--h2-runs", nargs="+", required=True)
    ap.add_argument("--h2-norm", required=True)
    ap.add_argument("--ref-runs", nargs="*", default=[])
    ap.add_argument("--ref-norm", default=None)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = set(Path(a.test_list).read_text().split())
    t23, t21 = load(Path(a.tiles_2023), names), load(Path(a.tiles_2021), names)
    tiles = []
    for n in sorted(names):
        x, y = t23[n], t21[n]
        mask = x["valid"] & y["valid"]
        tiles.append(
            {
                "name": n,
                "image23": x["image"],
                "valid23": x["valid"],
                "mask": mask,
                "truth": x["target"].astype(np.float32).argmax(0) == BUILDING,
                "copy21": y["target"].astype(np.float32).argmax(0) == BUILDING,
            }
        )
    base = np.array([counts(t["copy21"], t["truth"], t["mask"]) for t in tiles])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = [Path(c) for c in a.checkpoints]
    h2 = model_counts(a.h2_runs, a.h2_norm, ckpts, tiles, device)
    ref = model_counts(a.ref_runs, a.ref_norm, ckpts, tiles, device) if a.ref_runs else []

    def mean_iou(per_run, idx):
        return float(np.mean([scores(c[idx].sum(0))["iou"] for c in per_run]))

    idx = np.arange(len(tiles))
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(10_000):
        s = rng.choice(idx, len(idx), replace=True)
        diffs.append(mean_iou(h2, s) - scores(base[s].sum(0))["iou"])
    m_iou, b_iou = mean_iou(h2, idx), scores(base.sum(0))["iou"]
    seed_ious = [scores(c.sum(0))["iou"] for c in h2]
    res = {
        "hypothesis": "H2 (PLAN.md 6.3)",
        "n_test_tiles": len(tiles),
        "pixels_scored": int(sum(t["mask"].sum() for t in tiles)),
        "model_h2": {
            "iou_mean": m_iou,
            "iou_std": float(np.std(seed_ious, ddof=1)) if len(seed_ious) > 1 else None,
            "per_seed": [
                {"run": Path(r).name, **scores(c.sum(0))}
                for r, c in zip(a.h2_runs, h2, strict=True)
            ],
        },
        "copy_2021": scores(base.sum(0)),
        "difference_model_minus_copy": {
            "value": m_iou - b_iou,
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        },
        "supported": bool(m_iou > b_iou),
        "reference_unet_2023_trained": (
            {"iou_mean": mean_iou(ref, idx), "per_seed": [scores(c.sum(0)) for c in ref]}
            if ref
            else None
        ),
    }
    (out / "h2_results.json").write_text(json.dumps(res, indent=2), newline="\n")
    d = res["difference_model_minus_copy"]
    ps = res["model_h2"]["per_seed"]
    std = res["model_h2"]["iou_std"] or 0.0
    prec, rec = np.mean([s["precision"] for s in ps]), np.mean([s["recall"] for s in ps])
    cp = res["copy_2021"]
    verdict = "supported" if res["supported"] else "not supported"
    lines = [
        "## H2: temporal update (PLAN.md 6.3)",
        "",
        f"{len(tiles)} test tiles, {res['pixels_scored']:,} pixels valid in 2021 and 2023. "
        "Truth: 2023 building class (Open Buildings 2023 based labels).",
        "",
        "| Method | Building IoU | Precision | Recall |",
        "|---|---|---|---|",
        f"| U-Net trained on 2017-2021 (3 seeds, mean) | {m_iou:.3f} ± {std:.3f} | "
        f"{prec:.3f} | {rec:.3f} |",
        f"| Copy 2021 building map | {b_iou:.3f} | {cp['precision']:.3f} | {cp['recall']:.3f} |",
    ]
    if ref:
        r_iou = res["reference_unet_2023_trained"]["iou_mean"]
        lines.append(f"| Reference: U-Net trained on 2023 (not part of H2) | {r_iou:.3f} | | |")
    lines += [
        "",
        f"Difference (model minus copy-2021): {d['value']:+.3f}, bootstrap 95% CI over tiles "
        f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]. **H2 {verdict}.**",
    ]
    (out / "h2_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
