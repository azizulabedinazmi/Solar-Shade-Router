# Body of the ssr-routing notebook (Kaggle CPU). Runs after kaggle/bootstrap.py.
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

cfg_path = CODE / SPEC["config"]
weather_dir = find("weather/hot_days.json").parent
zones_dir = weather_dir.parent / "zones"
unet_runs = sorted({str(p.parent) for p in find_all("results/unet_r34/*/events.jsonl")})
ckpt_roots = sorted({str(p.parent.parent.parent) for p in find_all("checkpoints/*/*/best.pt")})
if len(unet_runs) != 3:
    raise SystemExit(f"expected 3 U-Net runs, found {unet_runs}")
zones = sorted(yaml.safe_load((CODE / "configs/data/zones.yaml").read_text()))
print("zones", zones, "| U-Net runs", unet_runs, flush=True)

# One process per zone (Kaggle CPU sessions have several cores)
base = [
    sys.executable,
    "scripts/run_routing.py",
    "--config",
    str(cfg_path),
    "--zones-dir",
    str(zones_dir),
    "--weather-dir",
    str(weather_dir),
    "--runs",
    *unet_runs,
    "--checkpoints",
    *ckpt_roots,
    "--norm-stats",
    str(find("strat_norm_stats.json")),
    "--out",
    str(W / "routing"),
]
procs = []
for z in zones:
    log = open(W / f"routing_{z}.log", "w")  # noqa: SIM115 (closed after the process ends)
    print("+ start", z, flush=True)
    procs.append(
        (
            z,
            subprocess.Popen(base + ["--zones", z], cwd=CODE, stdout=log, stderr=subprocess.STDOUT),
            log,
        )
    )
failed = []
for z, p, log in procs:
    p.wait()
    log.close()
    print(z, "exit", p.returncode, flush=True)
    print((W / f"routing_{z}.log").read_text()[-1500:], flush=True)
    if p.returncode != 0:
        failed.append(z)
if failed:
    raise SystemExit(f"routing failed for {failed}")
analysis = yaml.safe_load(cfg_path.read_text()).get("analysis_script", "scripts/analyze_routing.py")
run([sys.executable, analysis, "--in", W / "routing", "--out", W / "analysis"], cwd=CODE)
shutil.rmtree(CODE)
