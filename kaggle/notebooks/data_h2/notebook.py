# Body of the ssr-data-h2 notebook (Kaggle CPU). Runs after kaggle/bootstrap.py.
import yaml

run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{CODE}[geo]"])

h2 = yaml.safe_load((CODE / SPEC["config"]).read_text())
base = yaml.safe_load((CODE / h2["base_config"]).read_text())
pbf = find(Path(base["osm_pbf"]).name)
if md5(pbf) != base["osm_pbf_md5"]:
    raise SystemExit("OSM snapshot MD5 mismatch")
strat = find("strat_train.txt").parent
ids = {
    s: {n[:-4] for n in (strat / f"strat_{s}.txt").read_text().split()}
    for s in ("train", "val", "test")
}

# 1. Same grid, selection and water layer as the 2023 run (deterministic)
grid_dir = TMP / "division"
base.update(
    osm_pbf=str(pbf),
    out_dir=str(grid_dir),
    cache_dir=str(TMP / "cache"),
    boundary_file=str(CODE / base["boundary_file"]),
    zones_file=str(CODE / base["zones_file"]),
)
grid_cfg = W / "grid_config.yaml"
grid_cfg.write_text(yaml.safe_dump(base, sort_keys=False))
run([sys.executable, "scripts/prepare_division.py", "--config", grid_cfg], cwd=CODE)

# 2. Tiles per year
workers = max(2, 2 * (os.cpu_count() or 2))
for y in h2["years"]:
    keep = set(ids["train"])
    if y == h2["val_year"]:
        keep |= ids["val"]
    if y in h2["test_years"]:
        keep |= ids["test"]
    out = TMP / f"division_{y}"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("tiles.gpkg", "water.gpkg"):
        shutil.copy2(grid_dir / f, out / f)
    (out / "only_tiles.txt").write_text("".join(f"{t}\n" for t in sorted(keep)))
    cfg = dict(
        base,
        year=y,
        s2_start=f"{y}-03-01",
        s2_end=f"{y}-05-31",
        out_dir=str(out),
        only_tiles=str(out / "only_tiles.txt"),
    )
    ycfg = W / f"config_{y}.yaml"
    ycfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"==== {y}: {len(keep)} tiles", flush=True)
    run(
        [sys.executable, "scripts/build_tiles.py", "--config", ycfg, "--workers", workers],
        cwd=CODE,
    )
    with tarfile.open(W / f"tiles_{y}.tar", "w") as tf:
        for f in sorted((out / "tiles").glob("*.npz")):
            tf.add(f, arcname=f"tiles/{y}/{f.name}")
    with tarfile.open(W / f"meta_{y}.tar", "w") as tf:
        tf.add(out / "meta", arcname=f"meta/{y}")
    if (out / "build_errors.json").exists():
        shutil.copy2(out / "build_errors.json", W / f"build_errors_{y}.json")
    shutil.rmtree(out)

# 3. H2 training lists, normalisation, weights
run(
    [
        sys.executable,
        "scripts/make_h2_splits.py",
        "--strat-dir",
        strat,
        "--tiles-root",
        W,
        "--years",
        *h2["years"],
        "--val-year",
        h2["val_year"],
        "--out",
        W,
    ],
    cwd=CODE,
)
shutil.rmtree(TMP / "cache", ignore_errors=True)
shutil.rmtree(CODE)
print(sorted(p.name for p in W.iterdir()), flush=True)
