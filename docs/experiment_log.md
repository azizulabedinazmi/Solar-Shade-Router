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

## 2026-11-29: Pilot labels built (Old Dhaka), OSM from Geofabrik extract
- OSM source switched from Overpass (unreachable from this machine) to the Geofabrik snapshot `bangladesh-261127.osm.pbf` (356,250,975 bytes, MD5 1a7db75c841aa865a455865a6d88d84b, matches Geofabrik's .md5). Reproducible: every street and water polygon comes from one dated file.
- `osm.clip_extract` streams the national file once (about 2.5 to 3.5 min) and writes `osm_clip.osm` (about 4.8 MB) with 4,692 walkable highway ways, 100 water ways and 4 water multipolygon relations.
- Walkable ways use osmnx's own `walk` tag test (`osmnx._overpass._network_filter_matches`, osmnx 2.2.0), so the offline network matches what `graph_from_bbox(network_type="walk")` returns. A hand-written exclusion list I first wrote from memory was wrong (missed rest_area, services, access=private, sidewalk=separate) and was replaced before any use.
- **Bug found by looking at the quicklook:** the Buriganga river was labelled impervious. It is mapped as a multipolygon relation whose outline ways have no tags, and the first clipper only matched relations to tagged ways (0 relations kept). Fixed by matching against every way touching the area (4 relations kept). The river is now water.
- Label class shares over valid pixels (100% valid): tree 10.2%, building 32.7%, impervious/bare 35.7%, water/low vegetation 21.4%. Thresholds still the pilot placeholders (presence >= 0.5, canopy >= 3 m, NDVI >= 0.3).
- Visual check (`data/pilot_old_dhaka/quicklook.png`): building footprints and the river match the Sentinel-2 image; tree cover concentrates in the northern campus and park areas, as expected; Old Dhaka's dense core is mostly building and impervious.
- Open issues: (1) canopy imagery is 2020, Sentinel-2 and buildings are 2023, so trees cut since 2020 appear as label noise; (2) class 3 merges water with low vegetation, which have very different heat behaviour, as planned but worth revisiting; (3) thresholds not yet checked against hand-inspected tiles.

## 2026-11-29: Shade-routing pilot, Old Dhaka (local CPU; no model training)
Config `configs/route_pilot_old_dhaka.yaml`, script `scripts/route_pilot.py`. Date 2023-04-15, weather fixed at w = 1 (geometry only), aversion a = 2, 50 random OD pairs (800 to 2,500 m, seed 0). Tree transmissivity 0.03 (SOLWEIG default per UMEP docs, Konarska et al. 2013; citation still to verify). Walk graph 6,721 nodes, 18,144 edges. Runtime about 20 s. **Pilot numbers are pipeline checks, not paper results; nothing is tuned on them.**
- Sun check: 12:00 elevation 76.0 deg, azimuth 181.5 deg. Expected from latitude 23.7 N and mid-April declination: about 76 deg. OK.
- Open-ground shade share: 09:00 0.35, 12:00 0.19, 15:00 0.34, 17:30 0.67.
- **Bias found: narrow lanes inside building footprints.** In run `20261128T194842Z_seed0`, 23.0% of street sample points fell on building pixels and 10.3% had no open ground within 6 m, so they were scored as roof (shaded). Fix: `network.street_mask` carves 3 m street corridors out of the building layer before shadow casting (21.0% of corridor pixels had been building). Tree canopy over streets is kept. Street width 3 m is an assumption.
- Results (median sunlit-distance reduction / median detour) before -> after carving:
  - 09:00: 9.9% / 2.2% -> 8.5% / 1.5%
  - 12:00: 3.7% / 0.9% -> 3.1% / 0.5%
  - 15:00: 14.6% / 2.2% -> 11.6% / 2.1%
  - 17:30: 24.7% / 1.7% -> 23.6% / 1.6%
  - Shade-aware route at 09:00 vs 15:00, edge Jaccard < 0.7: 52% -> 54% of pairs.
- Reading (pilot only): gains are small at noon (high sun, short shadows) and grow as the sun gets lower. The same pattern is expected physically. The final test of H3/H4 uses new OD pairs in the 4 study zones with real weather.
- Run folders: `results/route_pilot_old_dhaka/20261128T194842Z_seed0` (no carving), `.../20261128T194955Z_seed0` (carving, current).

## 2026-11-29: Dhaka Division tiles (data preparation, local CPU)
Config `configs/tiles_dhaka_division.yaml`; scripts `scripts/prepare_division.py`, `scripts/build_tiles.py`.
- Boundary: geoBoundaries gbOpen BGD ADM1 (CC0, year represented 2015), Dhaka = 20,950 km2 (post-2015, without Mymensingh).
- Routing zones (`configs/zones.yaml`): 4 x 4 km boxes around Nominatim geocodes (2026-11-29): Old Dhaka (pilot box), Uttara, Gulshan/Banani, Gazipur (Joydebpur). Gazipur chosen over Narayanganj for contrast (Narayanganj is dense like Old Dhaka).
- Grid: 3,194 tiles of 2.56 km (256 px at 10 m, UTM 46N) with centre in the division. One OSM pass: 2,733 tiles have walkable streets; 131,634 water areas, 0 broken geometries. Median walkable street length per tile: 10.3 km (all), 33.3 km (selected).
- Selection: 430 tiles = 30 zone tiles + 300 most urban + 100 random others (seed 0).
- **Split problem found and fixed.** First version sent whole 10 km super-blocks touching zones to test: train 243 / val 36 / test 151 (57/8/35%), starving training of the dense core. Fix: only zone tiles plus a one-tile (2.56 km) buffer ring are forced to test; remaining super-blocks are assigned greedily to the split furthest below its share of selected tiles. Result: train 299 / val 64 / test 67 (70/15/16%). Trade-off: the test split is entirely zone + buffer tiles, i.e. urban only; rural performance is not measured by the test split.
- Open Buildings lookup now scans UTM 45N and 46N manifests (the division crosses 90 E).
- Sentinel-2 per tile capped at the 20 least-cloudy scenes (timing test: up to 77 scenes found where MGRS footprints overlap; about 53 s per tile with 3 workers uncapped). Full build: 6 workers, about 16 s per tile effective.
- Training changes: SegFormer schedule verified in the paper (arXiv:2105.15203 sec. 4.1: AdamW, lr 6e-5, poly power 1.0, batch 16) and implemented (`train.py` LambdaLR, saved in checkpoints). Batch 8 per GPU x 2 GPUs = 16. Weight decay 0.01 is our choice. Train-only per-channel normalisation; flips/rot90 augmentation with torch RNG (per worker and rank).
- Kaggle (read-only check): GPU quota 26.4 h left of 30 h per week, refresh 2026-12-05. Upload and notebook files are staged by `scripts/kaggle_stage.py`; nothing uploaded yet.

## 2026-11-29: Compute rule changed to hybrid; repo reorganised
- Author's decision: every step whose output the paper reports runs on **Kaggle** (data preparation, evaluation, routing on CPU notebooks; training on GPU T4 x2). The laptop only develops and debugs. All entries above are **local debug** runs; none of their numbers will be reported.
- The local Dhaka Division tile build started before this decision is kept running as a cross-check for the Kaggle build (same config, same code).
- Repo layout: configs split into `configs/data`, `configs/train`, `configs/routing`; Kaggle notebook sources in `kaggle/notebooks/{data_tiles,train}` with a shared `kaggle/bootstrap.py`; `scripts/kaggle_run.py` stages and pushes datasets and notebooks; small inputs (boundary, zone geocodes) committed in `resources/`. The exact OSM snapshot will be mirrored as private Kaggle dataset `ssr-osm-bangladesh-261127` (Geofabrik does not keep dated files forever).
- Kaggle CLI note: `kaggle datasets create -r skip` drops sub-folders, so all Kaggle datasets and outputs are flat (tar archives for tiles and code).

## 2026-11-29: Kaggle data notebook, attempt 1 failed (setup)
- Uploaded private datasets `ssr-osm-bangladesh-261127` (OSM snapshot, MD5 checked) and `ssr-code` (commit 65db3f0).
- `ssr-data-tiles` v1 (Kaggle CPU, Python 3.13) stopped after about 1 minute: `ssr_code.tar not found under /kaggle/input`. Cause: **Kaggle unpacks uploaded .tar datasets into folders** (`kaggle datasets files` lists `ssr/...`). Fix: bootstrap accepts either a tar or the unpacked `ssr/` folder (found via `CODE_VERSION.txt`) and copies it to writable `/kaggle/working/ssr`; the training notebook likewise accepts `tiles.tar` or an unpacked `tiles/` folder. Checked locally by simulating an unpacked input folder.
- Local cross-check tile build was stopped from outside at 112+ of 430 tiles (resumable).
- Attempt 2 (`ssr-data-tiles` v2): the bootstrap worked (inputs now mount under `/kaggle/input/datasets`, code commit a78b9be loaded), then failed with `NameError: name 'null'`: the run spec was written into the script with `json.dumps`, which is not Python. Fixed with `repr()`; a new test executes the SPEC line instead of only compiling the script.
- Housekeeping: the failed run's output contained the copied code folder, which was downloaded and accidentally committed under `results/kaggle/ssr-data-tiles/ssr/`; removed. Notebooks now keep code and scratch data in `/tmp`, so `/kaggle/working` (saved as output) holds only results.

## 2026-11-29: Kaggle data notebook `ssr-data-tiles` v3 COMPLETE (reported run)
- Kaggle CPU, code commit f1722a7, Python 3.13. Total about 69 min (tile build 62 min). OSM pass: 3,194 tiles, 2,733 with streets, 131,634 water areas, 0 broken. **430 / 430 tiles built, 0 errors.** Outputs downloaded to `data/kaggle_output/ssr-data-tiles/` (tiles.tar 503 MB); small files copied to `results/kaggle/ssr-data-tiles/`.
- Checks: all tiles shape (11, 256, 256) / (4, 256, 256), no NaN, label fractions sum to 1 (max error < 0.01), valid fraction mean 0.9994 (min 0.90). Norm stats from 299 train tiles.
- **Reproducibility: the 124 tiles also built locally are bit-identical** to the Kaggle tiles (max image and label difference 0, valid masks identical).
- Splits as planned: train 299 / val 64 / test 67.
- **Problem found: train/val contain almost no dense city.** Building share per tile, median (tiles with >= 30% building): train 2.8% (3), val 1.8% (0), test 15.0% (13); zone tiles median 22.2%. Class shares over pixels: train tree 22.4 / building 6.1 / impervious 13.3 / water+low veg 58.2%; test 10.3 / 17.7 / 34.8 / 37.2%. Cause: Dhaka's dense core lies inside the routing zones plus their one-tile buffer ring, all forced to test. Training on this split would learn mostly rural land, and validation could not select a model for dense urban areas. Decision needed before GPU training.

## 2026-11-29: Density-stratified split + oversampling (author's decision)
Decided from label statistics only, before any model was trained. Config `configs/data/resplit.yaml`, script `scripts/resplit.py`, Kaggle CPU notebook `kaggle/notebooks/data_splits` (`ssr-data-splits`).
- Test split unchanged (67 zone + buffer tiles). Train/val reassigned by super-block: blocks with dense tiles (>= 15% building) go to the split furthest below its share of dense tiles; other blocks to the split furthest below its share of all tiles. A first version summed both shortfalls and left val with only 38 tiles; fixed.
- Result (local debug run on the Kaggle tiles, identical to a full local simulation of the staged notebook): train 299 / val 64 / test 67; dense tiles 30 / 10 / 33; tiles >= 30% building 2 / 1 / 13. Before: dense 40 / 0 / 33. 104 non-test tiles changed split.
- Oversampling: dense train tiles drawn 3x as often (`DistributedWeightedSampler`: same weighted draw on every GPU each epoch, split by rank; unit-tested). Norm stats recomputed on the new train set. Training reads `strat_*` files from `ssr-data-splits`.
- Checked end to end locally on 8 real tiles with a tiny model (1 epoch): split, norm stats and weights load; training runs.

## 2026-11-29: Kaggle `ssr-data-splits` v1 COMPLETE (reported run)
- Kaggle CPU, code commit b27ed21 (confirmed in log), about 2 min, no errors. Inputs: `ssr-data-tiles` v3 output.
- Result: train 299 / val 64 / test 67; dense tiles 30 / 10 / 33. Outputs in `data/kaggle_output/ssr-data-splits/`, small copies in `results/kaggle/ssr-data-splits/`.
- Same tile lists and identical norm stats as the local debug run. Files first differed only in line endings (Windows CRLF vs Linux LF); all data scripts now write LF, after which every output file is **byte-identical** between laptop and Kaggle.

## 2026-11-29: Kaggle GPU pilot `ssr-train-segformer-b2-pilot` COMPLETE (pipeline check, not a paper result)
- Versions 1 and 2 (pushed by CLI) sat in Kaggle's queue (about 25 and 14 min) and were cancelled; the CLI has no cancel command, so the author cancelled in the web UI. The author then started the run manually on Kaggle (13:47 local); it ran at once.
- Code f6692dd (from the log; `meta.json` said "unknown" because the Kaggle snapshot has no git: fixed, `runlog.git_commit` now falls back to `CODE_VERSION.txt`). Kaggle: Python 3.13.16, torch 2.11.0+cu130, 2x Tesla T4.
- **Both GPUs used:** `check_gpus.py` passed (fp16 13.6 and 14.1 TFLOPS, NCCL OK); every epoch `samples_per_rank` = [144, 144] (299 train tiles drawn with 3x dense weighting, 150 per rank, 18 batches of 8 per GPU).
- Speed and memory: about 7 s per epoch (3 epochs + validation in about 25 s after setup; whole notebook about 2 min). Peak memory 2.3 GiB of 15 GiB per GPU.
- Poly LR schedule works: logged lr 4e-5, 2e-5, 0 at the ends of epochs 0, 1, 2 (total 54 steps).
- Loss 0.93 -> 0.78 -> 0.71; val mIoU 0.289 -> 0.356 -> 0.370 (per class tree/building/impervious/water+lowveg after epoch 2: 0.372 / 0.202 / 0.287 / 0.618). Still rising: 3 epochs is far from converged. Pilot numbers only.
- Expected warnings: `nvidia/mit-b2` is an ImageNet classification checkpoint, so its classifier is unused and the decode head is newly initialised (as in the SegFormer paper). DDP "grad strides do not match bucket view" warning from the 1x1 classifier conv: performance only.
- Consequence for the plan: compute is not the constraint (a 200-epoch run would take about 25 min of GPU). The weekly 30 GPU-hour quota allows seeds, baselines and longer training comfortably.

## 2026-11-29: Baselines added (U-Net, DeepLabV3+), convergence run prepared
- Library: segmentation-models-pytorch 0.6.0 (latest on PyPI, pinned). U-Net with ResNet-34 encoder (24.5 M parameters), DeepLabV3+ with ResNet-50 encoder (26.7 M), both ImageNet-pretrained; SegFormer-B2 is of similar size.
- Input layer: smp's own 11-channel patch (read in its source: cycles the R, G, B filters and rescales by 3/C; its docstring says "random", the code does not) is **not** used. All three models are built with 3 channels and widened with our `widen_input_channels` (mean RGB filter x 3/C), so every model starts from the same input initialisation.
- Shared settings for the comparison: 200 epochs (about 3,600 steps), soft CE + Dice, flips/rot90, 3x dense oversampling, batch 8 per GPU x 2, AdamW, poly schedule, weight decay 0.01, best checkpoint by val mIoU (test untouched). Learning rate: SegFormer 6e-5 (paper); U-Net and DeepLabV3+ 1e-4 (our untuned choice).
- One Kaggle training notebook can now run several configs in sequence (one queue wait, one GPU check). Convergence run `ssr-train-convergence` = segformer_b2, unet_r34, deeplabv3plus_r50, seed 0. Estimated GPU time about 1 to 1.5 h (pilot: about 7 s per epoch for SegFormer-B2); each run capped at 3 h.
- Local checks: 62 tests pass (baseline build, shared initialisation, train step, staging of several configs); 2-process CPU DDP training with U-Net works ([16, 16] samples per epoch).
- "Match published numbers" from PLAN.md does not apply: no published results exist for this dataset; baselines are checked for correct training behaviour instead.

## 2026-11-29: Kaggle convergence run `ssr-train-convergence` COMPLETE (seed 0; validation only)
- Two CLI-pushed attempts queued; the author cancelled and started the run manually (14:25). Finished 15:30 (about 65 min). Code 00ae895 (from log), 2x T4, `check_gpus.py` passed, no errors, no wall-clock stop. Weekly GPU use after the run: see `kaggle quota`.
- Every epoch of every model: samples per GPU [144, 144]. Curves and table: `figures/convergence_seed0.{png,pdf,json}` (made by `scripts/plot_curves.py` from the downloaded `events.jsonl`).
- Best validation mIoU (epoch) / first epoch within 1% of best / s per epoch / peak GiB per GPU:
  - SegFormer-B2: 0.502 (173) / 88 / 6.95 / 2.30. Per class tree 0.535, building 0.370, impervious 0.409, water+low veg 0.696.
  - U-Net R34: 0.524 (193) / 127 / 5.75 / 0.99. Per class 0.530, 0.396, 0.467, 0.702.
  - DeepLabV3+ R50: 0.468 (191) / 127 / 6.09 / 1.30. Per class 0.497, 0.338, 0.367, 0.671.
- Reading (single seed, validation, not test): 200 epochs is enough; all curves are flat over the last 50+ epochs (the poly schedule also brings the LR to 0). U-Net is ahead of SegFormer by 0.022 val mIoU; one seed cannot say whether that gap is real. A plausible reason if it holds: SegFormer predicts at 1/4 resolution (64 x 64 for a 256 tile, upsampled), which costs detail at 10 m, while U-Net decodes at full resolution. Building IoU is the weakest class for all models (0.34 to 0.40).
- Test split not touched.

## 2026-11-29: Kaggle `ssr-train-seeds-1-2` COMPLETE; 3 seeds per model (validation only)
- Started from the queue after about 1 min (15:58); 131 min total. Code 4971cd3 (log), `check_gpus.py` passed, 6 runs (3 models x seeds 1, 2), no errors, no wall-clock stop. GPU quota after: 7.05 h used of 30 h this week.
- Combined with seed 0 from `ssr-train-convergence`: `figures/seeds_val_summary.{md,json}` (`scripts/aggregate_seeds.py`), curves `figures/curves_all_seeds.{png,pdf,json}` (`scripts/plot_curves.py`).
- Best-epoch validation mIoU, mean +/- sample std (seeds 0, 1, 2):
  - U-Net R34: 0.529 +/- 0.005 (0.524, 0.528, 0.535); building 0.401 +/- 0.008
  - SegFormer-B2: 0.504 +/- 0.002 (0.502, 0.506, 0.504); building 0.369 +/- 0.002
  - DeepLabV3+ R50: 0.469 +/- 0.001 (0.468, 0.470, 0.468); building 0.339 +/- 0.004
- Every U-Net seed is above every SegFormer seed (gap of the means 0.025, about 5x the larger std). All 9 runs: samples per GPU [144, 144] every epoch; within 1% of best by epoch 87 to 127.
- Fixes made while analysing: (1) `plot_curves.py` zipped runs with 6 colours and silently dropped runs 7+; now colour = model, line style = seed, all runs drawn. (2) The Markdown table was written in Windows' cp1252 (± as byte 0xB1); now written as UTF-8.
- Open decision for the author: PLAN.md names SegFormer-B2 as "ours" in H1, but on validation U-Net is clearly better. Test split still untouched.

## 2026-11-29: Main segmentation model = U-Net R34 (author's decision)
- Chosen on validation only (3 seeds per model; see previous entry). The test split has not been read. PLAN.md H1 amended with a dated note; threshold unchanged; H1 will be evaluated for all three architectures. SegFormer-B2 and DeepLabV3+ R50 stay as compared architectures.

## 2026-11-29: H1 evaluation built; PLAN amendment 2 (reference maps, 3 shared classes)
- Author's decision: Dynamic World (Earth Engine only) replaced by Impact Observatory 10 m Annual LULC v2, 2023; ESA WorldCover v200 2021 kept; H1 compared on 3 shared classes (tree / built-up or bare / water or low veg), because neither reference separates buildings from other built surfaces. Class codes read from the Planetary Computer STAC metadata; mapping tables in PLAN.md and `src/solar_shade_router/evaluation.py` (unit-tested).
- `scripts/evaluate.py` scores all 9 checkpoints and both reference maps on exactly the same pixels (our label valid and both references valid); reference maps are read per tile on the tile's 10 m grid (nearest neighbour). Kaggle CPU notebook `kaggle/notebooks/eval_h1` (`ssr-eval-h1`) reads tiles, splits and checkpoints from the earlier notebooks' outputs.
- Bug fixed before any result: evaluation built SegFormer without weights from the default config (B0 sizes), which did not fit the B2 checkpoints. Now `build_model(..., load_weights=False)` builds the exact architecture from the pretrained config and the checkpoint supplies the weights (test checks B2 hidden sizes).
- **Debug on the validation split only (local; not a reported result):** each checkpoint's 4-class val mIoU from the evaluator equals the value logged during training (e.g. U-Net seed 0: 0.524), confirming checkpoint loading. 3-class val mIoU: U-Net 0.648 +/- 0.005, SegFormer 0.613 +/- 0.002, DeepLabV3+ 0.578 +/- 0.001, WorldCover 2021 0.513, Impact Observatory 2023 0.327 (its tree and built classes agree poorly with our labels: 0.261 and 0.239). A local simulation of the staged Kaggle notebook (validation config) gave a byte-identical table.
- The test split has still not been evaluated.

## 2026-11-29: **H1 test evaluation, Kaggle `ssr-eval-h1` v1 (REPORTED RESULT)**
- Kaggle CPU, code 4bcacf7 (from log), all 9 checkpoints found, no errors. Test split evaluated once, after both PLAN amendments; nothing is tuned after this run. Files: `results/kaggle/ssr-eval-h1/h1_test.{md,json}` (reference maps per tile in `data/kaggle_output/ssr-eval-h1/refs_test.npz`).
- 67 test tiles, 4,382,218 pixels scored (all pixels with a valid label; the reference maps excluded none).
- **3 shared classes, mIoU (mean +/- sample std over 3 seeds):**
  - U-Net R34 (main): **0.649 +/- 0.006** (tree 0.366, built-up or bare 0.867, water or low veg 0.714); lowest seed 0.644
  - SegFormer-B2: 0.615 +/- 0.002
  - DeepLabV3+ R50: 0.584 +/- 0.002
  - ESA WorldCover 2021: 0.464 (tree 0.296, built 0.662, water/low veg 0.434)
  - Impact Observatory 2023: 0.352 (0.135, 0.577, 0.344)
- **H1 is supported**: the main model's 3-seed mean (0.649) exceeds both references (by 0.185 over WorldCover); every seed of every model does too. Caveat (amendment 2): the truth is our automatic labels, so this is agreement with our label definitions, not field accuracy.
- 4-class test mIoU (models only): U-Net 0.506 +/- 0.005 (building 0.421, impervious 0.524), SegFormer 0.477 +/- 0.002, DeepLabV3+ 0.446 +/- 0.002.
- By zone (3-class mIoU; U-Net mean / WorldCover / Impact Observatory): Gazipur 0.629 / 0.500 / 0.275; Gulshan-Banani 0.605 / 0.429 / 0.343; Old Dhaka 0.616 / 0.506 / 0.419; Uttara 0.609 / 0.417 / 0.323; buffer tiles 0.640 / 0.429 / 0.331. U-Net leads in every zone.
- Tree IoU on test is low for every method (U-Net 0.366 vs 0.530 on validation): the test tiles are dense urban with small, fragmented tree cover at 10 m.

## 2026-11-29: Routing experiment code (H3 to H6) built and debugged locally
- Protocol fixed first: PLAN.md section 6.1, committed (1350259) before any zone routing run.
- New: Open-Meteo archive fetch and hot-day selection (`weather.py`); vectorised `EdgeSampler` (`network.py`); U-Net ensemble inference for a whole zone (`infer.py`); `scripts/build_zones.py` (4 zones with 600 m margin + weather), `scripts/run_routing.py` (main shade + 5 ablations + Pareto sweep, per pair/day/hour), `scripts/analyze_routing.py` (H3 to H6 tests, bootstrap CIs, Holm). Kaggle CPU notebooks `zones_data` (`ssr-zones-data`) and `routing` (`ssr-routing`, 4 zones in parallel).
- Local environment incident: the local simulations of the splits and evaluation notebooks had replaced their `pip install` line by string matching, which failed once the formatter split that call over several lines. The simulations therefore re-pointed the local editable install at a temporary copy of the same code, which was deleted afterwards. Reinstalled from the repo; all tests pass; the simulated outputs were produced by identical code and are unaffected.
- **Local debug (not reported):** Old Dhaka zone data + weather built (hot days: 2024-04-21 ... 2025-05-15, 20 days). Data grid with margin: walk graph 7,090 nodes / 19,150 edges. Segmentation update (3 U-Net seeds, mean softmax) adds 5.2% of the area as buildings where Open Buildings has none (Open Buildings itself: 31.8%), median height 10.5 m; its effect is measured by the `no_seg_update` ablation. Runtime about 1.5 s per pair per day plus about 9 s per day for shade maps, so about 30 min per zone for the full run. Debug analysis on 12 pairs x 2 days ran end to end; the 10 m-shadow ablation inflates shade strongly (block-maximum heights cover narrow streets), as expected.

## 2026-12-04: Kaggle `ssr-zones-data` v1 COMPLETE (reported data for routing)
- Kaggle CPU, code d2d28fe (log), 34 min, no errors. Outputs: per zone `heights_2m.tif`, `s2_10m.tif`, `osm_clip.osm`, `summary.json`, `quicklook.png`; `weather/hourly.csv`, `weather/hot_days.json` (small files in `results/kaggle/ssr-zones-data/`).
- Hot days (20): identical to the local debug build (2024-04-21 ... 2025-05-15).
- Class shares (tree / building / impervious / water+low veg) on the zone data grids: Old Dhaka 10 / 32 / 43 / 15%; Gulshan-Banani 9 / 28 / 42 / 21%; Uttara 5 / 25 / 44 / 26%; Gazipur (Joydebpur) 31 / 8 / 9 / 51%. Sentinel-2: 20 scenes per zone, 100% valid.
- Secret handling: the author had written the Google Maps key into `.env.example` (tracked). It was never committed (checked `git log -p`), not in the Kaggle code snapshot, and the repo has no remote. Moved to git-ignored `.env`; `.env.example` restored to an empty value.
- `ssr-routing` v1 started on Kaggle CPU.

## 2026-12-04: **Routing experiments H3 to H6, Kaggle `ssr-routing` v1 (REPORTED RESULT)**
- Kaggle CPU, code d2d28fe (log), 4 zones in parallel (all exit 0), 24 min; inputs `ssr-zones-data` v1 and the 3 U-Net checkpoints. Protocol PLAN.md 6.1 (committed 1350259 before the run). 200 OD pairs (50 per zone), 20 hot days, 4 hours. Files: `results/kaggle/ssr-routing/` (CSV, meta, analysis JSON/MD), figure `figures/routing_results.{png,pdf}`.
- Walk graphs (nodes/edges): Old Dhaka 7,090 / 19,150; Gulshan-Banani 5,173 / 14,048; Uttara 3,527 / 9,630; Gazipur 665 / 1,614. Segmentation update added 5.2%, 6.1%, 3.3%, 1.1% of the area as buildings.
- **H3 NOT supported.** Pooled median sunlit-distance reduction / detour (a = 2): 12:00 0.9% [0.4, 1.4] / 0.1%; 15:00 4.6% [2.7, 6.3] / 0.4%. Threshold 10% / 10%. Reductions are statistically non-zero in every zone and hour (Wilcoxon, Holm p <= 0.0006) but small. Per zone at 15:00: Old Dhaka 6.9%, Gulshan-Banani 6.5%, Uttara 6.3%, Gazipur 0.0%.
- **H4 supported.** 46% of pairs change route between 09:00 and 15:00 (Jaccard < 0.7; threshold 20%). By zone: Uttara 68%, Gulshan-Banani 62%, Old Dhaka 38%, Gazipur 18%.
- **H5 NOT supported** (opposite direction): averaged 12:00/15:00 reduction Uttara 5.6% [3.0, 7.6] vs Old Dhaka 4.5% [2.2, 6.9], one-sided Mann-Whitney p = 0.9.
- **H6 supported, small absolute effect:** full 3.5% [2.3, 4.8] vs buildings-only 1.1% [0.7, 1.9]; relative change 211% (threshold 25%), i.e. trees roughly triple a small gain (+2.4 percentage points).
- Descriptive (not hypothesis tests): 17:30 reductions are large (Gulshan-Banani 23.8%, Old Dhaka 23.4%, Uttara 18.6%; pooled 10.4%); 09:00 about 4 to 6%. Pareto at 15:00: a = 1.5 -> 2.2% / 0.1% detour; 2 -> 4.6% / 0.4%; 3 -> 6.4% / 1.2%; 5 -> 8.1% / 2.8%. Ablations at 15:00 (pooled): no segmentation update 4.3%, weather off 5.3%, static canopy 0.4%, 10 m shadows 14.4% (inflated by coarse heights over streets).
- Observations, not post-hoc changes: (1) Gazipur's OSM walk network is sparse (665 nodes), leaving almost no alternative routes; it is part of the pre-registered pooled test and stays in. (2) The Old Dhaka pilot had shown 11.6% at 15:00 with different trips, a fixed weather multiplier, one mid-April date and the earlier sampling; that pilot was a pipeline check and is not reported. Nothing is re-tuned after this run.

## 2026-12-04: Paper framing decided (author)
- Option A: "When does shade-aware routing help?" The diurnal pattern is the main finding; H3 and H5 are reported as not supported; the 17:30 gains are descriptive (not pre-registered). Working title *ThermoWalk: When Does Shade-Aware Pedestrian Routing Help? Open-Data Evidence from Dhaka*; arXiv cs.CY primary (or physics.soc-ph), cs.CV cross-list. PLAN.md section 11 rewritten; project brief in `../CLAUDE.md` updated.
- Open: optional confirmatory pre-registered late-afternoon test; H2 (temporal update); H7 (Google) to be run or marked "not run" with the reason.

## 2026-12-04: H8 pre-registered and implemented
- H8 and its protocol (PLAN.md 2 and 6.2) committed as 9e49520 before any H8 code or run: 17:30, a = 2, median reduction >= 10% and detour <= 10%, pooled over all 4 zones (Gazipur included), new OD pairs seed 2027, same 20 hot days and zone data.
- Code: `run_routing.py` accepts `variants` and optional H4/Pareto parts; `configs/routing/h8.yaml`; `scripts/analyze_h8.py`; the routing notebook picks the analysis script from the config; staging `--name h8` gives a separate Kaggle notebook `ssr-routing-h8`. Tests check that the H8 config matches the pre-registration. Local debug on Gazipur (1 day, 3 pairs) ran end to end (not reported).

## 2026-12-04: **H8 confirmatory late-afternoon test, Kaggle `ssr-routing-h8` v1 (REPORTED RESULT)**
- Kaggle CPU, code ae3b394 (log), 4 zones (all exit 0), 13 min. Protocol PLAN.md 6.2 (pre-registered 9e49520 before any H8 run). 200 new OD pairs (seed 2027); none coincides with an H3 to H6 pair (checked on zone, straight-line distance and shortest-path length). 20 hot days, 17:30, a = 2. Files: `results/kaggle/ssr-routing-h8/`.
- **H8 supported.** Pooled median sunlit-distance reduction **13.3% [11.4, 16.6]**, median detour **0.6% [0.4, 1.0]** (thresholds 10% / 10%); the whole CI is above 10%.
- Per zone (secondary): Gulshan-Banani 23.4% [14.8, 33.2], detour 1.4%; Old Dhaka 18.2% [12.8, 27.4], 1.5%; Uttara 17.9% [11.9, 25.3], 0.7%; Gazipur 0.0% [0.0, 0.4], 0.0% (sparse OSM network). One-sided Wilcoxon, Holm: p <= 5e-6 in every zone.
- This confirms on independent trips the late-afternoon gain that the H3 to H6 run showed descriptively (pooled 10.4% at 17:30 there).

## 2026-12-04: H7 not run; H2 feasibility checks (local, not reported)
- H7 marked "pre-registered, not run" in PLAN.md with reasons (small midday gains, Google ToS s.20.2 grey area, key would be needed inside Kaggle). Author's decision.
- Sentinel-2 L2A on Planetary Computer over Old Dhaka, Mar-May, scene cloud < 30%: 2016: 2 scenes; 2017: 10; 2018: 16; 2019: 18; 2020: 16; 2021: 24; 2022: 16; 2023: 46. 2016 is too thin for a composite.
- Open Buildings 2021 vs 2023 on 4 random test tiles (10 m, building fraction >= 0.5): building share nearly unchanged (e.g. Uttara 0.357 vs 0.350), but copy-2021 IoU against 2023 is only 0.59 (Uttara), 0.49 (Gulshan-Banani), 0.25 and 0.32 (buffer tiles). The disagreement is mostly year-to-year positional jitter of the Open Buildings temporal product in Dhaka (flagged by Google), not real construction. Consequences: (1) the copy-2021 baseline for H2 is weak, not a strawman; (2) building labels carry this jitter as label noise, which also bounds the H1 building scores; to be stated in Limitations.

## 2026-12-04: H2 implemented (protocol PLAN 6.3, committed 76af37b before any code)
- Code: `build_tiles.py` `only_tiles`; `scripts/make_h2_splits.py`; `configs/data/tiles_h2.yaml`, `configs/train/unet_r34_h2.yaml` (40 epochs = same steps as 200 single-year epochs); training notebook takes `data_prefix` and unpacks every `tiles*.tar`; a config can name its notebook inputs (`kaggle_kernels`); `scripts/evaluate_h2.py`; Kaggle notebooks `ssr-data-h2` (CPU), `ssr-train-unet-r34-h2` (T4 x2), `ssr-eval-h2` (CPU). Tests: 77 pass (incl. H2 config vs protocol).
- Robustness fix found in the local debug build: one remote Sentinel-2 band read failed transiently ("not recognized as being in a supported file format"); a retry succeeded. Reads are now retried 3 times; a scene still unreadable is left out of that tile's median and listed in the tile's meta (`scenes_unreadable`). The 2023 tiles were built before this change with 0 errors.
- Local debug (2 years, 7 tiles, 1-epoch tiny model): lists, year-folder paths, weights, training and evaluation ran end to end (numbers meaningless, not reported).

## 2026-12-04: H2 data, Kaggle `ssr-data-h2` v1 (CPU, code cff2fd3)
- Finished 16:13 local time; no `build_errors_<year>.json`, no unreadable scenes in any year.
- Tiles built: 2017 to 2020, the 299 train tiles each; 2021, all 430 tiles (train for training, val for validation, test for the copy-2021 baseline). `h2_train.txt` 1,495 tile-years (299 per year), `h2_val.txt` 64 (2021 only), `h2_norm_stats.json` over the train tile-years.
- Sentinel-2 scenes per tile (min / mean): 2017 3 / 8.8, 2018 7 / 15.5, 2019 9 / 17.9, 2020 8 / 15.7, 2021 8 / 19.3. One 2017 tile has valid fraction < 0.5. 2017 composites rest on the fewest scenes.
- Mean label building share per tile (from meta, all built tiles of that year): 2017 0.041, 2018 0.045, 2019 0.049, 2020 0.051; 2021 0.074 includes the denser val/test tiles, so it is not comparable.
- Next: `ssr-train-unet-r34-h2` (T4 x2, seeds 0, 1, 2), pushed v1 right after this check.

## 2026-12-04: H2 training, Kaggle `ssr-train-unet-r34-h2` v1 (T4 x2, code cff2fd3)
- U-Net R34, 40 epochs on 1,495 train tile-years (2017 to 2021), seeds 0, 1, 2; both GPUs checked (NCCL), 744 samples per GPU per epoch; all 3 runs finished (no wall-clock stop), about 14 min each.
- Best val mIoU on the 2021 val tiles (4 classes): seed 0 0.550, seed 1 0.546, seed 2 0.559 (mean 0.552). Not comparable with the single-year val numbers (different year of labels and imagery). Selection only; H2 is scored by `ssr-eval-h2`.
- Next: `ssr-eval-h2` (CPU) pushed v1.

## 2026-12-04: **H2 temporal update, Kaggle `ssr-eval-h2` v1 (REPORTED RESULT)**
- Kaggle CPU, code cff2fd3, protocol PLAN.md 6.3 (committed 76af37b before any H2 code). 67 test tiles, 4,381,632 pixels valid in both 2021 and 2023. Truth: 2023 building class. Files: `results/kaggle/ssr-eval-h2/`.
- U-Net trained on 2017 to 2021, predicting from the 2023 composite: building IoU **0.413 ± 0.005** (3 seeds; precision 0.478, recall 0.752).
- Copy-2021 building map: IoU **0.517** (precision 0.670, recall 0.693).
- Difference (model minus copy): **-0.104, 95% CI [-0.113, -0.095]** (tile bootstrap, seed 0). **H2 NOT supported.**
- Reference (not part of H2): the U-Net trained on 2023 labels scores 0.421 on the same pixels, so adding earlier years costs little (-0.008); the gap to copy-2021 is the ceiling of 10 m building segmentation from Sentinel-2, not a temporal-training failure. The models over-predict buildings (recall well above precision). Copy-2021 is strong here because Dhaka changed little between 2021 and 2023 and both maps come from the same Open Buildings temporal product. Interpretation for the paper: at 10 m, a two-year-old footprint map is a better building layer than a fresh Sentinel-2 prediction; the segmentation step earns its place through trees and the other classes (H1), not through building updates.

## 2026-12-04: Phase 5 figures and README (local plotting of committed Kaggle results; no new results)
- `scripts/make_figures.py` draws every paper figure from `results/kaggle/` only and recomputes nothing that is reported: it reuses `analyze_routing.pair_level` / `median_ci`, and stops if a recomputed median differs from the reported JSON (checked: H3 12:00 and 15:00, H8 pooled). Per-trip route tables are now committed as `results/kaggle/ssr-routing{,-h8}/routing/*_routes.csv.gz` (byte-identical to the Kaggle CSVs when unzipped) so the routing figures rebuild from the repo.
- Figures (PNG + PDF, Okabe-Ito colours): `fig_diurnal` (main finding; dark variant for the README), `fig_sun_elevation`, `fig_pareto`, `fig_ablation`, `fig_h1`, `fig_h2`, `fig_weather`; `convergence_seed0` and `curves_all_seeds` are rebuilt through `plot_curves.py` from the committed `events.jsonl` (tables unchanged).
- Every figure passes an automatic no-overlap check (texts vs texts, texts inside the figure, legends and annotations vs plotted data) before saving; `tests/test_figures.py` covers the check. Fixed on the way: Pareto labels on the axis and past the edge, threshold label on a tick label, H2 value labels on error bars, H1 and ablation legends over bars.
- `figures/routing_results.{png,pdf}` (Kaggle `analyze_routing.py` plot, had the same label overlaps) removed from `figures/`; replaced by `fig_diurnal` and `fig_pareto`. The original stays in the Kaggle output.
- README rewritten: animated self-hosted SVG banner (light/dark, `scripts/make_banner.py`), badges, TL;DR, key figure with `<picture>` and alt text, Mermaid pipeline, results table generated into the README between markers, quickstart, collapsible reproduction and layout, data licences, citation, AI-use disclosure. `make figures` target added; `scipy` added to the `figures` extra.

## 2026-12-04: CHECKPOINT 5 approved (author)
- Figures and README approved. Open items noted at the checkpoint (not yet decided): study-area map and qualitative tile figure (would need a short Kaggle CPU inference run), an `ssr route` command for end users. `kaggle/KAGGLE.md` updated to list every notebook.

## 2026-12-04: Cleanup of pilot and debug code (author's request)
- Removed from the repo (none of it feeds a reported result; history stays in git and in the entries above): `scripts/route_pilot.py`, `configs/{data,routing}/pilot_old_dhaka.yaml`, `configs/eval/h1_val.yaml` (notebook debug), `configs/train/segformer_b2_pilot.yaml`, `results/route_pilot_old_dhaka/` (local pilot runs), `network.attach_sunlit` (replaced by `EdgeSampler`), Makefile `pilot-*` targets. Tests and the train notebook default now use `configs/train/segformer_b2.yaml`. The Kaggle record of the SegFormer pilot stays in `results/kaggle/ssr-train-segformer-b2-pilot/`.
- Kaggle: notebook `ssr-train-segformer-b2-pilot` permanently deleted (author approved, 2026-12-04); nothing used it as input. The project now has 11 notebooks and 2 datasets on Kaggle, all used by the paper and linked in the README. They stay private and become public together with the GitHub repo in Phase 7 (author's decision).

## 2026-12-04: Phase 6 started (paper)
- Citations: all open items verified (Konarska 2014 via Crossref; UMEP SOLWEIG page states "Default value is set to 3 % according to Konarska et al. (2013)"; OSMnx; Open-Meteo concept DOI via Zenodo API) and 14 new rows added (statistics, Sentinel-2, Planetary Computer, geoBoundaries, ResNet, ImageNet, smp, V-Net, AdamW, Impact Observatory). Author first names checked against Crossref/arXiv. Holm 1979 has no DOI: issue and last page still to confirm. `thermowalk-paper/references.bib` holds only verified fields.
- `scripts/export_paper.py` writes `thermowalk-paper/generated/numbers.tex` (195 macros, each with its source file) and copies the figure PDFs; the p-value bound is rounded up so "p <= bound" stays true.
- Paper skeleton (`main.tex`, arXiv style by G. Kour, MIT) with outline stubs for every section and a first full draft of Results (`sections/06_results.tex`) for the author to rewrite. Builds with pdfLaTeX + BibTeX, no undefined references.

## 2026-12-05: Phase 7 started (GitHub, private)
- Author's decision: repository named `Solar-Shade-Router` (capitalised) and published as a private GitHub repo, https://github.com/azizulabedinazmi/Solar-Shade-Router (commit 8be227e). Local folder and Python import name (`solar_shade_router`) unchanged. Kaggle URLs stay lowercase (Kaggle slugs); `kaggle_run.py` now sets capitalised titles for future pushes. Existing Kaggle titles not renamed yet.
- Before the push: no API keys in tracked files or git history; `.env`, `data/`, `.venv/` ignored.
- GitHub Actions: every run ends in `startup_failure` with no job started (also for ImgBot's runs); the workflow YAML parses and both actions exist at v7, so the cause is most likely account-level (Actions minutes or billing for private repos), not confirmed. Until it runs, CI is run locally with `make check` (same steps as `ci.yml`).
- Local CI (author's request, 2026-12-05): ruff 0.17.6 `check` passed, `format --check` 71 files formatted, pytest 80 passed (Python 3.12.9, Windows). The workflow also tests Python 3.11, which was not run locally.
