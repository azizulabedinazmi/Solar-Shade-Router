# Body of the ssr-eval-h2 notebook (Kaggle CPU). Runs after kaggle/bootstrap.py.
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

h2_runs = sorted({str(p.parent) for p in find_all("results/unet_r34_h2/*/events.jsonl")})
ref_runs = sorted({str(p.parent) for p in find_all("results/unet_r34/*/events.jsonl")})
ckpts = sorted({str(p.parent.parent.parent) for p in find_all("checkpoints/*/*/best.pt")})
print("H2 runs", h2_runs, "| reference runs", ref_runs, "| checkpoint roots", ckpts, flush=True)
if len(h2_runs) != 3 or len(ref_runs) != 3:
    raise SystemExit(f"expected 3 + 3 runs, found {len(h2_runs)} + {len(ref_runs)}")
t23 = find_all("tiles.tar")
t23 = t23[0] if t23 else find("tiles/r000_c000.npz").parent  # unpacked fallback
t21 = find_all("tiles_2021.tar")
t21 = t21[0] if t21 else find("tiles/2021/*.npz").parent
run(
    [
        sys.executable,
        "scripts/evaluate_h2.py",
        "--tiles-2023",
        t23,
        "--tiles-2021",
        t21,
        "--test-list",
        find("strat_test.txt"),
        "--h2-runs",
        *h2_runs,
        "--h2-norm",
        find("h2_norm_stats.json"),
        "--ref-runs",
        *ref_runs,
        "--ref-norm",
        find("strat_norm_stats.json"),
        "--checkpoints",
        *ckpts,
        "--out",
        W,
    ],
    cwd=CODE,
)
shutil.rmtree(CODE)
