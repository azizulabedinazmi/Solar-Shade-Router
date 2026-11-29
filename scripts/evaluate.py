"""H1 evaluation: trained models and reference maps against our labels, on one split.

    python scripts/evaluate.py --split val|test --tiles <tiles.tar or tiles dir>
        --splits-dir <dir with strat_*.txt, strat_norm_stats.json>
        --tiles-gpkg <tiles.gpkg> --checkpoints <roots with <name>/<run_id>/best.pt>
        --runs <results/<name>/<run_id> ...> --out <dir>

Scoring (PLAN.md H1, amendment 2):
- 3 shared classes for everything (models and reference maps), on exactly the same
  pixels: our label valid AND every reference map has a valid class there.
- 4-class scores for the models as well (same pixels).
- Truth = argmax of our soft labels; model prediction = argmax of logits.
Use --split val while developing; the reported test run happens once, on Kaggle.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from solar_shade_router.evaluation import (
    EXCLUDED,
    OURS_TO_SHARED,
    REF_TO_SHARED,
    SHARED,
    confusion,
    iou_scores,
)
from solar_shade_router.geo import UTM46N, Grid
from solar_shade_router.models import build_model
from solar_shade_router.sources import REFERENCE_MAPS, read_reference_map

OURS4 = ["tree", "building", "impervious_bare", "water_lowveg"]


def load_tiles(src: Path, names: set[str]) -> dict[str, dict]:
    out = {}
    if src.is_file():
        with tarfile.open(src) as tf:
            for m in tf:
                n = Path(m.name).name
                if m.isfile() and n in names:
                    z = np.load(io.BytesIO(tf.extractfile(m).read()))
                    out[n] = {k: z[k] for k in ("image", "target", "valid")}
    else:
        for n in names:
            z = np.load(src / n)
            out[n] = {k: z[k] for k in ("image", "target", "valid")}
    missing = names - set(out)
    if missing:
        raise FileNotFoundError(f"{len(missing)} tiles missing, e.g. {sorted(missing)[:3]}")
    return out


@torch.no_grad()
def predict(model, image: np.ndarray, mean, std, device) -> np.ndarray:
    x = torch.from_numpy(image.astype(np.float32))
    x = ((x - mean) / std).unsqueeze(0).to(device)
    logits = model(pixel_values=x).logits
    if logits.shape[-2:] != x.shape[-2:]:
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--tiles-gpkg", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True, help="roots to search")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-cache", default=None, help="npz cache of reference maps per tile")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sd = Path(a.splits_dir)
    names = set((sd / f"strat_{a.split}.txt").read_text().split())
    st = json.loads((sd / "strat_norm_stats.json").read_text())
    mean = torch.tensor(st["mean"], dtype=torch.float32)[:, None, None]
    std = torch.tensor(st["std"], dtype=torch.float32)[:, None, None]
    t0 = time.time()
    tiles = load_tiles(Path(a.tiles), names)
    gp = gpd.read_file(a.tiles_gpkg).set_index("tile_id")
    print(f"{len(tiles)} {a.split} tiles loaded in {time.time() - t0:.0f}s", flush=True)

    # Reference maps on each tile's grid (cached: they are downloads)
    cache_f = Path(a.ref_cache) if a.ref_cache else out / f"refs_{a.split}.npz"
    cache = dict(np.load(cache_f)) if cache_f.exists() else {}
    for n in sorted(tiles):
        tid = n[:-4]
        x0, y0, x1, y1 = gp.loc[tid].geometry.bounds
        g = Grid(UTM46N, x0, y1, 10.0, 256, 256)
        for ref in REFERENCE_MAPS:
            key = f"{tid}__{ref}"
            if key not in cache:
                cache[key] = read_reference_map(g, ref)
        tiles[n]["zone"] = gp.loc[tid].get("zone", "") or ""
    np.savez_compressed(cache_f, **cache)
    print(f"reference maps ready ({time.time() - t0:.0f}s)", flush=True)

    # Common mask and shared-class truth
    for n, t in tiles.items():
        tid = n[:-4]
        truth4 = t["target"].astype(np.float32).argmax(0).astype(np.uint8)
        mask = t["valid"].copy()
        t["refs3"] = {}
        for ref in REFERENCE_MAPS:
            r3 = REF_TO_SHARED[ref][cache[f"{tid}__{ref}"]]
            t["refs3"][ref] = r3
            mask &= r3 != EXCLUDED
        t["mask"], t["truth4"], t["truth3"] = mask, truth4, OURS_TO_SHARED[truth4]

    results = {"split": a.split, "n_tiles": len(tiles), "references": {}, "runs": []}
    n_px = int(sum(t["mask"].sum() for t in tiles.values()))
    n_valid = int(sum(t["valid"].sum() for t in tiles.values()))
    results["pixels_scored"] = n_px
    results["pixels_excluded_by_references"] = n_valid - n_px

    def scores3(pred_key):
        conf, by_zone = np.zeros((3, 3), np.int64), defaultdict(lambda: np.zeros((3, 3), np.int64))
        for t in tiles.values():
            m = t["mask"]
            c = confusion(t["truth3"][m], pred_key(t)[m], 3)
            conf += c
            by_zone[t["zone"] or "non_zone"] += c
        s = iou_scores(conf)
        s["confusion"] = conf.tolist()
        s["by_zone"] = {z: iou_scores(c)["miou"] for z, c in sorted(by_zone.items())}
        return s

    for ref in REFERENCE_MAPS:
        results["references"][ref] = scores3(lambda t, r=ref: t["refs3"][r])
        print(ref, round(results["references"][ref]["miou"], 4), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = mean.to(device), std.to(device)
    for rd in map(Path, a.runs):
        cfg = yaml.safe_load((rd / "config.yaml").read_text())
        hits = [Path(r) / cfg["name"] / rd.name / "best.pt" for r in a.checkpoints]
        hits = [h for h in hits if h.exists()]
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one best.pt for {rd.name}, found {hits}")
        ckpt = hits[0]
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = build_model(cfg["model"], load_weights=False)  # weights from checkpoint
        model.load_state_dict(state["model"])
        model.to(device).eval()
        for t in tiles.values():
            t["pred4"] = predict(model, t["image"], mean, std, device)
        conf4 = np.zeros((4, 4), np.int64)
        for t in tiles.values():
            conf4 += confusion(t["truth4"][t["mask"]], t["pred4"][t["mask"]], 4)
        s4 = iou_scores(conf4)
        s3 = scores3(lambda t: OURS_TO_SHARED[t["pred4"]])
        results["runs"].append(
            {
                "model": cfg["name"],
                "seed": cfg["seed"],
                "run": rd.name,
                "checkpoint_epoch": state["epoch"],
                "shared3": s3,
                "ours4": {**s4, "confusion": conf4.tolist()},
            }
        )
        print(
            cfg["name"],
            cfg["seed"],
            "3-class",
            round(s3["miou"], 4),
            "4-class",
            round(s4["miou"], 4),
            flush=True,
        )

    # Aggregate over seeds
    agg = defaultdict(lambda: defaultdict(list))
    for r in results["runs"]:
        agg[r["model"]]["shared3_miou"].append(r["shared3"]["miou"])
        agg[r["model"]]["ours4_miou"].append(r["ours4"]["miou"])
        for i, c in enumerate(SHARED):
            agg[r["model"]][f"shared3_{c}"].append(r["shared3"]["per_class_iou"][i])
        for i, c in enumerate(OURS4):
            agg[r["model"]][f"ours4_{c}"].append(r["ours4"]["per_class_iou"][i])
    results["models"] = {
        m: {
            k: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                "n": len(v),
            }
            for k, v in d.items()
        }
        for m, d in agg.items()
    }
    (out / f"h1_{a.split}.json").write_text(json.dumps(results, indent=2), newline="\n")

    def f(d):
        return (
            f"{d['mean']:.3f} ± {d['std']:.3f}" if d.get("std") is not None else f"{d['mean']:.3f}"
        )

    lines = [
        f"### H1 evaluation, {a.split} split ({len(tiles)} tiles, {n_px:,} pixels scored)",
        "",
        "| Method | 3-class mIoU | Tree | Built-up or bare | Water or low veg |",
        "|---|---|---|---|---|",
    ]
    for m, d in sorted(results["models"].items(), key=lambda kv: -kv[1]["shared3_miou"]["mean"]):
        lines.append(
            f"| {m} (n={d['shared3_miou']['n']} seeds) | {f(d['shared3_miou'])} | "
            + " | ".join(f(d[f"shared3_{c}"]) for c in SHARED)
            + " |"
        )
    for ref, s in results["references"].items():
        lines.append(
            f"| {ref} | {s['miou']:.3f} | "
            + " | ".join(f"{v:.3f}" for v in s["per_class_iou"])
            + " |"
        )
    lines += ["", "Truth: our automatic labels (argmax). Same pixels for every row.", ""]
    (out / f"h1_{a.split}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
