# Body of the ssr-train-* notebooks (Kaggle GPU T4 x2). Runs after kaggle/bootstrap.py.
import yaml  # noqa: E402

# Keep Kaggle's CUDA builds of torch and transformers: install our package without deps.
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(CODE)])
run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "pvlib",
        "python-dotenv",
        "segmentation-models-pytorch==0.6.0",
    ]
)

# Tiles from ssr-data-tiles; the reported split, norm stats and oversampling
# weights from ssr-data-splits (density-stratified, test unchanged).
if find_all("tiles.tar"):
    untar(find("tiles.tar"), TMP)  # -> /tmp/tiles/*.npz
    tile_dir = TMP / "tiles"
else:  # Kaggle may have unpacked the archive already
    tile_dir = find("tiles/*.npz").parent
data_cfg = {
    "tile_dir": str(tile_dir),
    "train_split": str(find("strat_train.txt")),
    "val_split": str(find("strat_val.txt")),
    "norm_stats": str(find("strat_norm_stats.json")),
    "sample_weights": str(find("strat_tile_stats.csv")),
}
run(["nvidia-smi"])
tr = ["torchrun", "--standalone", "--nproc_per_node=2"]
run(tr + ["scripts/check_gpus.py"], cwd=CODE)  # both GPUs must pass first

# One session, several configs in order (one queue wait, one GPU check)
for i, cfg_path in enumerate(SPEC.get("configs") or [SPEC["config"]]):
    cfg = yaml.safe_load((CODE / cfg_path).read_text())
    cfg["data"] = data_cfg
    cfg["results_dir"] = str(W / "results")
    cfg["checkpoint_dir"] = str(W / "checkpoints")
    run_cfg = W / f"run_config_{i}_{cfg['name']}.yaml"
    run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"==== run {i}: {cfg_path}", flush=True)
    print(run_cfg.read_text(), flush=True)
    args = tr + ["scripts/train.py", "--config", run_cfg]
    if SPEC.get("resume"):
        args += ["--resume", SPEC["resume"]]
    run(args, cwd=CODE)
shutil.rmtree(TMP / "tiles", ignore_errors=True)
shutil.rmtree(CODE)
