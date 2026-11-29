# Body of the ssr-zones-data notebook (Kaggle CPU). Runs after kaggle/bootstrap.py.
import yaml

run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{CODE}[geo]"])

cfg = yaml.safe_load((CODE / SPEC["config"]).read_text())
pbf = find(Path(cfg["osm_pbf"]).name)
if md5(pbf) != cfg["osm_pbf_md5"]:
    raise SystemExit("OSM snapshot MD5 mismatch")
work = TMP / "zones"
cfg.update(
    osm_pbf=str(pbf),
    out_dir=str(work),
    cache_dir=str(TMP / "cache"),
    zones_file=str(CODE / cfg["zones_file"]),
)
run_cfg = W / "run_config.yaml"
run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
run([sys.executable, "scripts/build_zones.py", "--config", run_cfg], cwd=CODE)

keep = ["heights_2m.tif", "s2_10m.tif", "osm_clip.osm", "summary.json", "quicklook.png"]
for zdir in sorted(p for p in work.iterdir() if p.is_dir() and p.name != "weather"):
    dst = W / "zones" / zdir.name
    dst.mkdir(parents=True, exist_ok=True)
    for f in keep:
        shutil.copy2(zdir / f, dst / f)
shutil.copytree(work / "weather", W / "weather", dirs_exist_ok=True)
shutil.rmtree(CODE)
print(sorted(str(p.relative_to(W)) for p in W.rglob("*") if p.is_file()), flush=True)
