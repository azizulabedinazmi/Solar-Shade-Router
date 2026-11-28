# Body of the ssr-train-* notebooks (Kaggle GPU T4 x2). Runs after kaggle/bootstrap.py.
import yaml  # noqa: E402

# Keep Kaggle's CUDA builds of torch and transformers: install our package without deps.
run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(CODE)])
run([sys.executable, "-m", "pip", "install", "-q", "pvlib", "python-dotenv"])

data_root = find("norm_stats.json").parent
if find_all("tiles.tar"):
    untar(find("tiles.tar"), W)  # -> /kaggle/working/tiles/*.npz
    tile_dir = W / "tiles"
else:  # Kaggle may have unpacked the archive already
    tile_dir = find("tiles/*.npz").parent
cfg = yaml.safe_load((CODE / SPEC["config"]).read_text())
cfg["data"] = {
    "tile_dir": str(tile_dir),
    "train_split": str(data_root / "train.txt"),
    "val_split": str(data_root / "val.txt"),
    "norm_stats": str(data_root / "norm_stats.json"),
}
cfg["results_dir"] = str(W / "results")
cfg["checkpoint_dir"] = str(W / "checkpoints")
run_cfg = W / "run_config.yaml"
run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(run_cfg.read_text(), flush=True)

run(["nvidia-smi"])
tr = ["torchrun", "--standalone", "--nproc_per_node=2"]
run(tr + ["scripts/check_gpus.py"], cwd=CODE)  # both GPUs must pass first
args = tr + ["scripts/train.py", "--config", run_cfg]
if SPEC.get("resume"):
    args += ["--resume", SPEC["resume"]]
run(args, cwd=CODE)
shutil.rmtree(W / "tiles", ignore_errors=True)  # do not keep unpacked inputs as output
shutil.rmtree(CODE)
