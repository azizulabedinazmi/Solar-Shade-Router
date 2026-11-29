# Body of the ssr-data-splits notebook (Kaggle CPU). Runs after kaggle/bootstrap.py.
run([sys.executable, "-m", "pip", "install", "-q", "-e", str(CODE), "geopandas"])

src = find("tiles.gpkg").parent  # the ssr-data-tiles output folder
print("tile source:", src, sorted(p.name for p in src.iterdir()), flush=True)
run(
    [
        sys.executable,
        "scripts/resplit.py",
        "--tiles-dir",
        src,
        "--out",
        W,
        "--config",
        SPEC["config"],
    ],
    cwd=CODE,
)
shutil.rmtree(CODE)
print(sorted(p.name for p in W.iterdir()), flush=True)
