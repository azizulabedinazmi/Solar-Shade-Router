# Experiment log

One entry per run or decision: date, what ran, config, commit, outcome, surprises.

## 2026-11-29: Phase 3 scaffold checks (local CPU, no real data)
- `pytest`: 24 passed. Covers shadow length vs H/tan(elevation), sun position sanity for Dhaka, heat index (hand-computed case), router behaviour, run logging, SegFormer widening, a 2-process DDP run (gloo on CPU), and wall-clock stop plus resume.
- 2-process DDP on CPU: `samples_per_rank` = [16, 16] in both epochs, so the work was split across both processes.
- Bugs found and fixed while testing:
  1. `--max-wall-hours 0` was ignored (0 treated as unset).
  2. A run stopped mid-epoch resumed at the next epoch and skipped the rest of the interrupted one. It now redoes that epoch.
  3. PLAN.md edge-cost formula had a sign error that made sunny edges cheaper when w < 1/a. Corrected to length x (1 + (a - 1) w s).
- transformers 5.x renamed SegFormer's module path (`stages.0...` instead of `encoder.patch_embeddings.0...`). The input-conv finder searches by shape so it works on both.
- Not yet checked: NCCL on real GPUs. That needs `scripts/check_gpus.py` on Kaggle (see kaggle/KAGGLE.md).

## 2026-11-29: Phase 4 pilot data, Old Dhaka (bbox 90.38-90.42 E, 23.70-23.74 N), local CPU
Config: `configs/data_pilot_old_dhaka.yaml`. Script: `scripts/build_area.py`. Outputs in `data/pilot_old_dhaka/` (git-ignored).
- **Sentinel-2 (Planetary Computer, 2023-03-01 to 2023-05-31, scene cloud < 30%)**: 46 scenes found, all used. Grid 452 x 418 at 10 m. Clear observations per pixel: min 33, median 44, max 46. NDVI percentiles 5/50/95: 0.026 / 0.136 / 0.577. Download time 115 s.
- **Open Buildings 2.5D (2023)**: 2 tiles of manifest `37_EPSG_32646_2023_06_30`. At 2 m, 32.7% of pixels have presence >= 0.5. Height on those pixels: median 10.5 m, p95 31 m. Download time 60 s (windowed reads, not whole 7.5 GB tiles).
- **Meta/WRI canopy height (tile 132022202)**: uint8 metres, EPSG:3857, 65536 x 65536 px, about 1.19 m pixels. Source imagery for the pilot area dated 2020-03-12 and 2020-04-09 (whole tile: 2017 to 2020), not 2016 as the registry's Maxar credit suggests. 10.9% of 2 m pixels >= 3 m, p95 6 m.
- **Surprise 1: canopy mask meaning is the opposite of the readme.** The readme says the `.msk` value False marks no data. Measured on tile 132022202, 99.8% of pixels are 0. Where mask = 255, only 0.8% of heights are > 0 (mean 0.01 m); where mask = 0, 17.9% (mean 1.23 m). We therefore treat 255 as unusable. To be rechecked on a second tile.
- **Surprise 2: the `.msk` files have no georeferencing**, so they are read with the same pixel window as the canopy tile.
- **Blocked: OSM water.** All tested public Overpass servers (overpass-api.de, overpass.kumi.systems, overpass.private.coffee, maps.mail.ru) time out or return 504 from this machine, while openstreetmap.org responds. Labels are not built yet.
