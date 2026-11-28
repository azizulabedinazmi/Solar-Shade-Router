# solar-shade-router

Open-data shade-aware pedestrian routing for Dhaka Division: Sentinel-2 land-cover segmentation, hourly shadow casting from open building and canopy heights, and weather-weighted walking routes on OpenStreetMap.

> **Status: Phase 4 (experiments) in progress.** Data pipeline and routing pilot work; no paper results yet. The full README (figures, results, citation) comes in Phase 5.

## Quickstart (Windows PowerShell, no make needed)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install "transformers>=4.45"
.venv\Scripts\python -m pytest -q
.venv\Scripts\ssr demo --no-log
```

On Linux or macOS, `make setup test smoke` does the same.

**Where things run.** Every step whose output the paper reports runs on Kaggle: data preparation, evaluation and routing in CPU notebooks, training on GPU T4 x2. The laptop is only for development and small debug runs. See [kaggle/KAGGLE.md](kaggle/KAGGLE.md).

## Google Maps key (optional)
The tool runs without any key (OpenStreetMap only). The Google Routes and Weather comparison needs your own key. Copy `.env.example` to `.env` and set `GOOGLE_MAPS_API_KEY`. `.env` is git-ignored. Google route geometry is never drawn on our maps and is deleted within 30 days, per the Google Maps Platform Service Specific Terms, section 20.

## Layout
<details>
<summary>Folders</summary>

| Path | Contents |
|---|---|
| `src/solar_shade_router/` | library: `sources` (open data readers), `labels`, `geo`, `osm`, `network`, `shadow`, `solar`, `weather`, `routing`, `models`, `losses`, `metrics`, `data`, `distributed`, `runlog` |
| `scripts/` | `prepare_division.py`, `build_tiles.py`, `build_area.py`, `route_pilot.py`, `train.py` (2 GPUs), `check_gpus.py`, `kaggle_run.py`, `smoke_demo.py` |
| `configs/data/` | study areas, tiling, routing zones |
| `configs/train/` | model training runs (`smoke`, `segformer_b2_pilot`, `segformer_b2`) |
| `configs/routing/` | routing experiments |
| `kaggle/` | Kaggle notebook sources (`notebooks/data_tiles`, `notebooks/train`), shared `bootstrap.py`, `KAGGLE.md` |
| `resources/` | small committed inputs (division boundary, zone geocodes) |
| `tests/` | unit tests, smoke test, 2-process DDP test, Kaggle staging checks |
| `results/` | run folders: config, seed, commit, hardware, metrics (never overwritten) |
| `docs/` | related work notes, experiment log |
| `data/` | downloads and local debug outputs (git-ignored) |
</details>

## Licences
- Code: MIT ([LICENSE](LICENSE)).
- Pretrained SegFormer weights (`nvidia/mit-b2`) are under NVIDIA's own licence (listed as "other" on Hugging Face) and are not redistributed here.
- Data we derive keeps its source licence: OpenStreetMap is ODbL, the Meta/WRI canopy height map is CC BY 4.0, and Google Open Buildings is CC BY 4.0 or ODbL.

## AI-use disclosure
Claude (Anthropic), accessed through Claude Code, was used to write and test code under the author's supervision. The final wording will match the paper.
