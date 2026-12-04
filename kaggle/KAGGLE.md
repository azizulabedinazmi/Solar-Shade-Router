# Running on Kaggle

**Rule:** every step whose output the paper reports runs on Kaggle. Data preparation, evaluation and routing experiments run in CPU notebooks; model training runs on **GPU T4 x2**, using both GPUs. The laptop only develops and debugs small pieces, then drives Kaggle with the Kaggle CLI (`.venv/Scripts/kaggle`).

Quota (checked 2026-11-29): 30 GPU hours per week, refreshed weekly. Run `.venv/Scripts/kaggle quota` to see what is left. One session runs at most 11 hours, so `train.py` stops itself at `max_wall_hours` and can resume.

## Layout

```
kaggle/
├── bootstrap.py            shared start of every notebook: finds inputs, unpacks code
└── notebooks/<name>/       notebook.yaml (slug, accelerator, inputs) + notebook.py (body)
    ├── data_tiles/         CPU: Dhaka Division tiles (2023)
    ├── data_splits/        CPU: density-stratified split
    ├── train/              GPU T4 x2: one run per config and seed
    ├── eval_h1/            CPU: H1 test evaluation
    ├── zones_data/         CPU: routing zones, OSM walk networks, hot-day weather
    ├── routing/            CPU: H3 to H6 (and H8 with --name h8)
    ├── data_h2/            CPU: 2017 to 2021 tiles and H2 lists
    └── eval_h2/            CPU: H2 evaluation
```

`scripts/kaggle_run.py` joins `bootstrap.py` and a notebook body into one script, writes `kernel-metadata.json`, and stages everything under `data/kaggle_upload/` (git-ignored).

## Kaggle datasets and notebooks

| Name | Kind | Contents | Licence |
|---|---|---|---|
| `ssr-code` | dataset | `ssr_code.tar`: package, scripts, configs, resources, commit hash | MIT code (Kaggle label "other") |
| `ssr-osm-bangladesh-261127` | dataset | the exact Geofabrik OSM snapshot used (MD5 checked) | ODbL 1.0 |
| `ssr-data-tiles` | CPU notebook | `tiles.tar`, `train/val/test.txt`, `norm_stats.json`, `tiles.gpkg`, `meta.tar` | ODbL 1.0 (contains OSM data) |
| `ssr-train-<config>` | GPU notebook | `results/`, `checkpoints/` | - |
| `ssr-data-splits` | CPU notebook | `strat_{train,val,test}.txt`, `strat_norm_stats.json`, tile weights | - |
| `ssr-eval-h1` | CPU notebook | `h1_test.{json,md}` | - |
| `ssr-zones-data` | CPU notebook | zone graphs and rasters, `weather/hourly.csv`, `hot_days.json` | ODbL 1.0 (OSM), CC BY 4.0 (Open-Meteo) |
| `ssr-routing`, `ssr-routing-h8` | CPU notebooks | per-trip route tables, analysis JSON/MD | ODbL 1.0 |
| `ssr-data-h2` | CPU notebook | `tiles_<year>.tar` 2017 to 2021, `h2_*` lists and stats | ODbL 1.0 |
| `ssr-eval-h2` | CPU notebook | `h2_results.{json,md}` | - |

The full run order is in the README ("Reproducing the paper").

Public: the main notebook `ssr-routing` (SSR-Routing) and the code dataset `ssr-code` (SSR-Code). Everything else stays private; its source is in `kaggle/notebooks/` and its results in `results/kaggle/`. The training notebook reads the data notebook's output directly, so tiles never travel through the laptop.

## Commands (each push is approved first)

```bash
# once
python scripts/kaggle_run.py stage-osm
python scripts/kaggle_run.py push-dataset ssr-osm-bangladesh-261127 --new

# after every code change that a run should use (commit first)
python scripts/kaggle_run.py stage-code
python scripts/kaggle_run.py push-dataset ssr-code [--new] -m "commit <hash>"

# data (CPU)
python scripts/kaggle_run.py stage data_tiles
python scripts/kaggle_run.py push-notebook ssr-data-tiles
python scripts/kaggle_run.py status ssr-data-tiles

# training (GPU T4 x2)
python scripts/kaggle_run.py stage train --config configs/train/segformer_b2.yaml
python scripts/kaggle_run.py push-notebook ssr-train-segformer-b2
python scripts/kaggle_run.py status ssr-train-segformer-b2
python scripts/kaggle_run.py output ssr-train-segformer-b2   # -> results/kaggle/<slug>/
```

## How both GPUs are used

The training notebook runs `torchrun --standalone --nproc_per_node=2`, one process per T4:
1. `scripts/check_gpus.py` first checks that 2 GPUs exist, each computes, and they communicate over NCCL. The run stops here if not.
2. `scripts/train.py` uses DistributedDataParallel. Each GPU gets a different half of every epoch, and gradients are averaged after every step. Each epoch logs `samples_per_rank`, e.g. `[N, N]`, in `results/<name>/<run>/events.jsonl`, and training aborts if a GPU processed nothing.

## Resuming after the 11-hour limit

If a run stops at `max_wall_hours`, its log says `Resume with --resume <RUN_ID>`. To continue:
1. Add the previous notebook version's output as an input.
2. Stage with `--resume <RUN_ID>` and push.

An epoch that was cut off is redone from its start.

## Secrets

Training needs no API key. If a notebook ever needs the Google key, it goes in Kaggle *Add-ons > Secrets*, never in code.
