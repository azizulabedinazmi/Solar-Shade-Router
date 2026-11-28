# Body of the ssr-data-tiles notebook (Kaggle CPU). Runs after kaggle/bootstrap.py.
import yaml  # noqa: E402

# Geo extras (osmium, osmnx, rasterio, pystac-client, ...) with their dependencies.
run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{CODE}[geo]"])

cfg = yaml.safe_load((CODE / SPEC["config"]).read_text())
pbf = find(Path(cfg["osm_pbf"]).name)
got = md5(pbf)
if got != cfg["osm_pbf_md5"]:
    raise SystemExit(f"OSM snapshot MD5 mismatch: {got} != {cfg['osm_pbf_md5']}")
out = TMP / "division"  # scratch; only the flat results below go to W
cfg.update(
    osm_pbf=str(pbf),
    out_dir=str(out),
    cache_dir=str(TMP / "cache"),
    boundary_file=str(CODE / cfg["boundary_file"]),
    zones_file=str(CODE / cfg["zones_file"]),
)
run_cfg = W / "run_config.yaml"
run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(run_cfg.read_text(), flush=True)

workers = max(2, 2 * (os.cpu_count() or 2))  # downloads are I/O bound
run([sys.executable, "scripts/prepare_division.py", "--config", run_cfg], cwd=CODE)
run([sys.executable, "scripts/build_tiles.py", "--config", run_cfg, "--workers", workers], cwd=CODE)

# Flat outputs (Kaggle input mounts are easiest to use without sub-folders)
with tarfile.open(W / "tiles.tar", "w") as tf:
    for f in sorted((out / "tiles").glob("*.npz")):
        tf.add(f, arcname=f"tiles/{f.name}")
with tarfile.open(W / "meta.tar", "w") as tf:
    tf.add(out / "meta", arcname="meta")
for f in list((out / "splits").glob("*.txt")) + [
    out / "norm_stats.json",
    out / "tiles.gpkg",
    out / "prepare_summary.json",
    out / "build_errors.json",
]:
    if f.exists():
        shutil.copy2(f, W / f.name)
shutil.rmtree(out)
shutil.rmtree(TMP / "cache", ignore_errors=True)
shutil.rmtree(CODE)
print(sorted(p.name for p in W.iterdir()), flush=True)
