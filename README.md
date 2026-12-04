<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" width="100%" alt="Animated banner: the sun crosses the sky over a street with buildings and trees while their shadows swing from one side to the other and a dashed walking route runs along the street.">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue" alt="Code licence: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11 or newer">
  <a href="https://github.com/azizulabedinazmi/Solar-Shade-Router/actions/workflows/ci.yml"><img src="https://github.com/azizulabedinazmi/Solar-Shade-Router/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="https://www.kaggle.com/code/azizulabedinazmi/ssr-routing"><img src="https://img.shields.io/badge/Kaggle-SSR--Routing%20notebook-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle notebook SSR-Routing"></a>
  <a href="https://www.kaggle.com/datasets/azizulabedinazmi/ssr-code"><img src="https://img.shields.io/badge/Kaggle-SSR--Code%20dataset-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle dataset SSR-Code"></a>
  <a href="https://orcid.org/0009-0003-5269-6900"><img src="https://img.shields.io/badge/ORCID-0009--0003--5269--6900-A6CE39?logo=orcid&logoColor=white" alt="Author ORCID 0009-0003-5269-6900"></a>
  <a href="paper/ThermoWalk_preprint.pdf"><img src="https://img.shields.io/badge/paper-PDF%20(draft)-lightgrey" alt="Paper PDF (draft)"></a>
</p>

# Solar-Shade-Router

Open-data shade-aware pedestrian routing for Dhaka Division, Bangladesh. The tool maps trees, buildings and open ground from Sentinel-2, casts hourly shadows from open building and canopy heights, and finds walking routes on OpenStreetMap that avoid direct sun, weighted by the heat index.

It is the code behind the paper *ThermoWalk: When Does Shade-Aware Pedestrian Routing Help? Open-Data Evidence from Dhaka* ([PDF, draft](paper/ThermoWalk_preprint.pdf); not yet on arXiv).

## TL;DR

- **The time of day decides.** Avoiding sun costs little walking at every hour, but the gain is small at midday: 0.9% less sunlit distance at 12:00 and 4.6% at 15:00, below the pre-registered 10%. In the late afternoon it is large: 13.3% at 17:30 on new trips, with 0.6% extra walking (pre-registered, confirmed).
- **Trees roughly triple the gain** compared with building shadows alone (3.5% vs 1.1% at midday and mid-afternoon), so canopy data matters.
- **Open land-cover maps can be beaten** for this task: a U-Net trained on automatic labels reaches 0.649 mIoU on held-out tiles, against 0.464 for ESA WorldCover and 0.352 for Impact Observatory.
- **Negative results are reported**: the planned-grid vs old-city contrast (H5) and retraining for building updates (H2) did not hold.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/fig_diurnal_dark.png">
    <img src="figures/fig_diurnal.png" width="90%" alt="Two line charts. Left: median share of sunlit walking distance avoided by the shade-aware route compared with the shortest route, by hour. All zones together: about 4% at 09:00, 1% at 12:00, 5% at 15:00 and 10% at 17:30; the confirmatory test on new trips gives 13.3% at 17:30. Old Dhaka, Gulshan-Banani and Uttara reach 19 to 24% at 17:30; Gazipur stays at 0%. Right: median extra walking stays below 1% at every hour.">
  </picture>
</p>

## How it works

```mermaid
flowchart LR
  S2[Sentinel-2 L2A<br/>median composite] --> SEG[U-Net R34<br/>4-class land cover]
  LAB[Automatic labels<br/>Open Buildings, canopy height,<br/>OSM water, NDVI] --> SEG
  OB[Open Buildings 2.5D<br/>heights] --> H[2 m height raster]
  CHM[Meta/WRI canopy<br/>height] --> H
  SEG --> H
  SUN[Sun position<br/>per hour] --> SH[Shadow casting<br/>tree transmissivity 0.03]
  H --> SH
  OSM[OpenStreetMap<br/>walk network] --> R["Edge cost =<br/>length x (1 + (a - 1) w s)"]
  SH --> R
  W[Open-Meteo<br/>heat index] --> R
  R --> OUT[Shade-aware route<br/>vs shortest route]
```

The edge cost is `length * (1 + (a - 1) * w * s)`, where `s` is the sunlit fraction of the edge at that hour, `w` is a heat-index weight between 0 and 1, and `a` is the sun aversion (main setting `a = 2`, so a fully sunlit edge in full heat counts double).

## Results

All numbers come from Kaggle runs and are regenerated from `results/kaggle/` by `scripts/make_figures.py`. Hypotheses and protocols were written in [PLAN.md](PLAN.md) before the runs; [docs/experiment_log.md](docs/experiment_log.md) records every run.

<!-- results:start -->
| Hypothesis | Result (test split or 200 trips x 20 hot days) | Supported |
|---|---|---|
| H1 segmentation beats open land-cover maps | 3-class mIoU U-Net 0.649 ± 0.006 vs WorldCover 0.464, Impact Observatory 0.352 | yes |
| H2 temporal training beats copying the 2021 map | building IoU 0.413 vs 0.517 (difference -0.104) | no |
| H3 >= 10% less sun at 12:00 and 15:00 | 12:00 0.9% [0.4, 1.4], 15:00 4.6% [2.7, 6.3] | no |
| H4 routes change during the day | 46% of trips change route 09:00 vs 15:00 | yes |
| H5 smaller gain in planned Uttara than Old Dhaka | Uttara 5.6% [3.0, 7.6] vs Old Dhaka 4.5% [2.2, 6.9] | no |
| H6 trees matter | 3.5% [2.3, 4.8] with trees vs 1.1% [0.7, 1.9] buildings only | yes |
| H8 >= 10% less sun at 17:30 (new trips) | 13.3% [11.4, 16.6], detour 0.6% [0.4, 1.0] | yes |
| H7 comparison with Google routes | not run (see PLAN.md) | n/a |

Generated by `scripts/make_figures.py` from `results/kaggle/ssr-eval-h1`, `ssr-eval-h2`, `ssr-routing` and `ssr-routing-h8`. Segmentation: mean ± SD over 3 seeds. Routing: median trip reduction of sunlit distance vs the shortest route, bootstrap 95% CI.
<!-- results:end -->

<details>
<summary>More figures</summary>

| Figure | What it shows |
|---|---|
| [fig_h1](figures/fig_h1.png) | IoU per class against the automatic labels, 67 test tiles |
| [fig_h2](figures/fig_h2.png) | Building IoU: retrained U-Net vs copying the 2021 map |
| [fig_ablation](figures/fig_ablation.png) | Ablations at 15:00 and 17:30 |
| [fig_pareto](figures/fig_pareto.png) | Sun aversion `a` vs detour at 15:00 |
| [fig_sun_elevation](figures/fig_sun_elevation.png) | Gain against sun elevation, one point per zone, day and hour |
| [fig_weather](figures/fig_weather.png) | Air temperature and heat index on the 20 hottest days |
| [curves_all_seeds](figures/curves_all_seeds.png) | Training curves, 3 models x 3 seeds |

All figures exist as PNG and PDF and use the Okabe-Ito colour-blind-safe palette.
</details>

## Quickstart

Windows PowerShell (no `make` needed):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install "transformers>=4.45"
.venv\Scripts\python -m pytest -q
.venv\Scripts\ssr demo --no-log
```

On Linux or macOS, `make setup test smoke` does the same. `ssr demo` casts shadows and compares shortest and shade-aware routes on a small synthetic city (no real data) in a few seconds.

Rebuild every figure, the results table in this README and the banner from the committed results (needs the `figures` extra):

```powershell
.venv\Scripts\python scripts/make_figures.py
.venv\Scripts\python scripts/make_banner.py
```

## Reproducing the paper

<details>
<summary>Kaggle run order</summary>

**Where things run.** Every step whose output the paper reports runs on Kaggle: data preparation, evaluation and routing in CPU notebooks, training on GPU T4 x2 with both GPUs. The laptop only develops, debugs and drives Kaggle through the Kaggle CLI. See [kaggle/KAGGLE.md](kaggle/KAGGLE.md).

Each notebook is staged with `python scripts/kaggle_run.py stage <notebook> [--config ...] [--seeds ...] [--name ...]`, pushed with `push-notebook <slug>`, and its outputs fetched with `output <slug>` (small files go to `results/kaggle/<slug>/`).

The main notebook and the code dataset are public on Kaggle. The other steps ran as private Kaggle notebooks; their full source is in this repository (linked below), and their results are committed in `results/kaggle/`.

| Step | Kaggle run | Hardware | Produces |
|---|---|---|---|
| 0 | [`SSR-Code`](https://www.kaggle.com/datasets/azizulabedinazmi/ssr-code) (public dataset); `SSR-OSM-Bangladesh-261127` (dataset) | - | code snapshot, OSM extract (MD5 checked) |
| 1 | `SSR-Data-Tiles` ([source](kaggle/notebooks/data_tiles)) | CPU | 430 tiles of 2.56 km, labels, metadata |
| 2 | `SSR-Data-Splits` ([source](kaggle/notebooks/data_splits)) | CPU | density-stratified train / val / test split |
| 3 | `SSR-Train-Convergence`, `SSR-Train-Seeds-1-2` ([source](kaggle/notebooks/train)) | T4 x2 | U-Net R34, SegFormer-B2, DeepLabV3+ R50, 3 seeds each |
| 4 | `SSR-Eval-H1` ([source](kaggle/notebooks/eval_h1)) | CPU | H1: test-split comparison with WorldCover and Impact Observatory |
| 5 | `SSR-Zones-Data` ([source](kaggle/notebooks/zones_data)) | CPU | 4 routing zones, OSM walk networks, hot-day weather |
| 6 | [`SSR-Routing`](https://www.kaggle.com/code/azizulabedinazmi/ssr-routing) (public notebook, [source](kaggle/notebooks/routing)) | CPU | H3 to H6, ablations, Pareto sweep (200 trips x 20 days x 4 hours) |
| 7 | `SSR-Routing-H8` ([source](kaggle/notebooks/routing)) | CPU | H8: confirmatory 17:30 test on new trips |
| 8 | `SSR-Data-H2`, `SSR-Train-UNet-R34-H2`, `SSR-Eval-H2` ([sources](kaggle/notebooks)) | CPU, T4 x2, CPU | H2: 2017 to 2021 tiles, training, evaluation |

Configs live in `configs/`. Training stops itself before Kaggle's 11-hour session limit and can resume.
</details>

<details>
<summary>Repository layout</summary>

| Path | Contents |
|---|---|
| `src/solar_shade_router/` | library: `sources` (open-data readers), `labels`, `geo`, `osm`, `network`, `shadow`, `solar`, `weather`, `routing`, `models`, `losses`, `metrics`, `data`, `distributed`, `infer`, `evaluation`, `runlog`, `cli` |
| `scripts/` | data (`prepare_division`, `build_tiles`, `resplit`, `build_zones`, `make_h2_splits`), training (`train`, `check_gpus`), evaluation (`evaluate`, `evaluate_h2`), routing (`run_routing`, `analyze_routing`, `analyze_h8`), figures (`make_figures`, `plot_curves`, `make_banner`), Kaggle (`kaggle_run`) |
| `configs/` | `data/`, `train/`, `eval/`, `routing/` |
| `kaggle/` | notebook sources (`notebooks/<name>/`) and the shared `bootstrap.py` |
| `results/kaggle/<slug>/` | small outputs of every reported Kaggle run (never overwritten) |
| `figures/` | figures (PNG + PDF) and `results_table.md` |
| `docs/` | related-work notes, experiment log |
| `paper/` | built PDF of the paper (LaTeX source is kept outside this repo) |
| `resources/` | small committed inputs (division boundary, zone geocodes) |
| `tests/` | unit tests, smoke test, 2-process DDP test, Kaggle staging checks |
| `assets/` | README banner (light and dark) |
| `data/` | downloads and local debug outputs (git-ignored) |
</details>

## Data sources and licences

| Data | Used for | Licence |
|---|---|---|
| Sentinel-2 L2A (Microsoft Planetary Computer) | image composites | Copernicus open licence |
| Google Open Buildings 2.5D Temporal | building presence and height | CC BY 4.0 or ODbL 1.0 |
| Meta/WRI global canopy height | tree height | CC BY 4.0 |
| OpenStreetMap (Geofabrik extract 2026-11-27) | walk network, water | ODbL 1.0 |
| Open-Meteo historical weather | heat index on hot days | CC BY 4.0 |
| ESA WorldCover 2021, Impact Observatory LULC 2023 | baselines | CC BY 4.0 |
| geoBoundaries | division boundary | CC0 |

Data derived here keeps its source licence. Pretrained SegFormer weights (`nvidia/mit-b2`) are under NVIDIA's own licence and are not redistributed.

## Google Maps key (optional)

The tool runs without any key (OpenStreetMap only). A comparison with Google routes (H7) was planned but not run; see PLAN.md. If you add one, copy `.env.example` to `.env` and set `GOOGLE_MAPS_API_KEY`; `.env` is git-ignored. Google route geometry must never be drawn on non-Google maps (Google Maps Platform Service Specific Terms, section 20).

## Citation

Author: Azizul Abedin Azmi, ORCID [0009-0003-5269-6900](https://orcid.org/0009-0003-5269-6900).

If you use this software, please cite it (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{azmi_solar_shade_router,
  author  = {Azmi, Azizul Abedin},
  title   = {Solar-Shade-Router: open-data shade-aware pedestrian routing},
  version = {0.1.0},
  license = {MIT},
  url     = {https://github.com/azizulabedinazmi/Solar-Shade-Router}
}
```

A paper citation will be added when the preprint is public.

## Licence

Code: MIT ([LICENSE](LICENSE)). Data: see the table above.

## AI-use disclosure

Claude (Anthropic), used through Claude Code, helped write and test the code, run the Kaggle experiments and draft documentation, under the author's supervision. The author designed the study, approved every hypothesis, protocol and compute run, and is responsible for the content. The final wording will match the paper.
