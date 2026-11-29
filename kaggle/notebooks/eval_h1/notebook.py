# Body of the ssr-eval-h1 notebook (Kaggle CPU). Runs after kaggle/bootstrap.py.
import yaml

run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-e",
        f"{CODE}[geo]",
        "segmentation-models-pytorch==0.6.0",
    ]
)

split = yaml.safe_load((CODE / SPEC["config"]).read_text())["split"]
runs = sorted({str(p.parent) for p in find_all("results/*/*/events.jsonl")})
ckpt_roots = sorted({str(p.parent.parent.parent) for p in find_all("checkpoints/*/*/best.pt")})
print(f"split={split}; {len(runs)} runs; checkpoint roots: {ckpt_roots}", flush=True)
if len(runs) != 9:
    raise SystemExit(f"expected 9 runs (3 models x 3 seeds), found {len(runs)}: {runs}")
tiles = find_all("tiles.tar")
tiles = tiles[0] if tiles else find("tiles/*.npz").parent
run(
    [
        sys.executable,
        "scripts/evaluate.py",
        "--split",
        split,
        "--tiles",
        tiles,
        "--splits-dir",
        find("strat_norm_stats.json").parent,
        "--tiles-gpkg",
        find("tiles.gpkg"),
        "--checkpoints",
        *ckpt_roots,
        "--runs",
        *runs,
        "--out",
        W,
    ],
    cwd=CODE,
)
shutil.rmtree(CODE)
print(sorted(p.name for p in W.iterdir()), flush=True)
