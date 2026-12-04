# PLAN: ThermoWalk / solar-shade-router (Framing A)

Status: **approved at Checkpoint 2 on 2026-11-29**, with thresholds, zones, 6-week timeline and the Google comparison as written. Hypotheses and thresholds are now frozen. Two dated amendments (main segmentation model; reference maps and 3-class comparison; both 2026-11-29, before any test evaluation) are marked under H1. Numbers marked (est.) are estimates, not results.

## 1. Problem statement

Heat-aware routing tools exist (CoolWalks, CoolPath, HeiGIT, Da et al.), but each one depends on LiDAR, national surface models, 3D city models or commercial high-resolution imagery. Dhaka Division has none of these openly. We ask:

> **RQ.** Using only globally open data, can we build hourly shade maps for Dhaka Division that make walking routes measurably less sun-exposed, at an acceptable detour, and does a segmentation model trained on Sentinel-2 with automatic labels add anything beyond the existing open layers?

## 2. Hypotheses (falsifiable)

Thresholds are proposals. The author fixes them at Checkpoint 2, before any results exist, and they are not changed afterwards.

- **H1 (segmentation).** ~~SegFormer~~ **The segmentation model selected on validation (U-Net R34, see amendment)** trained on Sentinel-2 with automatic labels achieves higher mIoU on spatially held-out blocks than ~~Dynamic World~~ **Impact Observatory 2023** and ESA WorldCover **2021**, remapped to **3 shared classes** (amendment 2). Falsified if its 3-seed mean mIoU is not higher than both. Threshold unchanged.

  > **Amendment, 2026-11-29 (author's decision, before any test-split evaluation).** The main model was planned as SegFormer-B2. With identical data, split, loss, sampler, augmentation and epochs, 3 seeds each, validation mIoU was U-Net R34 0.529 ± 0.005, SegFormer-B2 0.504 ± 0.002, DeepLabV3+ R50 0.469 ± 0.001; every U-Net seed exceeded every SegFormer seed (`figures/seeds_val_summary.md`). The main model is therefore U-Net R34, selected on validation only. The test split was not read before this decision. SegFormer-B2 and DeepLabV3+ R50 remain in the paper as compared architectures, and H1 is evaluated for all three. A likely reason, to be discussed (not claimed): SegFormer predicts at 1/4 of the input resolution, which loses detail at 10 m.

  > **Amendment 2, 2026-11-29 (author's decision, before any test-split evaluation): reference maps and comparison classes.**
  > 1. *Dynamic World is replaced by Impact Observatory 10 m Annual LULC v2, year 2023* (Planetary Computer collection `io-lulc-annual-v02`, CC BY 4.0). Dynamic World is only available through Google Earth Engine; the replacement is also a Sentinel-2-based 10 m product and its 2023 map matches our label year. ESA WorldCover stays, using v200 for 2021 (its latest; collection `esa-worldcover`, CC BY 4.0).
  > 2. *Comparison on 3 shared classes.* Neither reference separates buildings from other built-up surfaces, so H1 is measured on: **T** tree; **B** built-up or bare (our building + impervious/bare); **W** water or low vegetation. Reference class codes were read from the collections' STAC metadata on 2026-11-29:
  >
  > | | T | B | W | excluded |
  > |---|---|---|---|---|
  > | Ours (4 classes) | tree | building, impervious/bare | water/low vegetation | invalid |
  > | WorldCover | 10 tree cover, 95 mangroves | 50 built-up, 60 bare/sparse vegetation | 20 shrubland, 30 grassland, 40 cropland, 80 water, 90 herbaceous wetland, 100 moss/lichen | 0 no data, 70 snow/ice |
  > | Impact Observatory | 2 trees | 7 built area, 8 bare ground | 1 water, 4 flooded vegetation, 5 crops, 11 rangeland | 0 no data, 9 snow/ice, 10 clouds |
  >
  > Ground truth is the argmax of our merged soft labels. Pixels are scored only where our label is valid **and** both references have a valid class, so every method is scored on exactly the same pixels. H1's threshold is unchanged: the main model's 3-seed mean 3-class mIoU must exceed both references. The models' own 4-class test scores are reported as well.
  > 3. *Known limitation, to be stated in the paper:* the ground truth is our automatic labels, so our models are scored against the label definitions they were trained on, while the references follow their own definitions (for example, dry-season fallow fields may be "bare" in our labels and "crops" in Impact Observatory). H1 therefore measures agreement with our open-layer labels, not accuracy against field truth.
- **H2 (temporal update).** Trained only on ~~2016~~ **2017**-2021 imagery and labels, the model predicts 2023 building cover (from Open Buildings 2023) better than simply reusing the 2021 building layer. Falsified if building IoU on 2023 is not higher than the "copy 2021" baseline. This is the CV model's real job: keeping the map current.

  > **Amendment 3, 2026-12-04 (author's decision, before any H2 code or run).** (1) Training years 2017 to 2021: Sentinel-2 L2A on Planetary Computer has only 2 usable hot-season scenes over Dhaka in 2016 (10 to 24 in 2017 to 2021). (2) Exact protocol in section 6.3. (3) Context found during the feasibility check: Open Buildings 2021 and 2023 agree only weakly in Dhaka (copy-2021 IoU 0.25 to 0.59 on 4 test tiles) although building share hardly changes, i.e. much of the year-to-year difference is positional jitter of the product, not construction. H2 therefore measures how well each method predicts the 2023 Open Buildings map, and is reported with that caveat.
- **H3 (routing gain).** At sun-aversion setting a = 2, shade-aware routes reduce median sunlit walking distance by at least 10% versus the shortest path, with median detour at most 10%, at 12:00 and 15:00 on hot-season days.
- **H4 (time of day).** For at least 20% of origin-destination (OD) pairs, the shade-optimal route at 09:00 differs from the one at 15:00 (edge-set Jaccard similarity below 0.7).
- **H5 (morphology).** Gains are smaller in planned grid zones (e.g. Uttara sectors) than in irregular zones (e.g. Old Dhaka), testing the CoolWalks grid finding in a new city.
- **H6 (trees matter).** Adding tree shadows changes the shade gain by at least 25% relative to buildings-only shadows (ablation).
- **H7 (Google alternatives).** Choosing the shadiest of Google's walking alternatives captures less than half of the sunlit-distance reduction achieved by OSM shade routing.

  > **Not run (author's decision, 2026-12-04).** Reasons: with midday gains of 1 to 5% (H3) the comparison adds little; scoring Google route geometry against our own shade raster is a grey area under the Google Maps Platform Service Specific Terms s.20.2 ("no use with a non-Google map"); and the run would need the key inside a Kaggle notebook. The paper reports H7 as pre-registered but not run, with these reasons.
- **H8 (late afternoon, confirmatory; pre-registered 2026-12-04, after the H3 to H6 results and before any H8 run).** The 17:30 gains seen descriptively in the H3 to H6 run are tested on new trips: at 17:30 on hot-season days, shade-aware routes (a = 2) reduce median sunlit walking distance by at least 10% versus the shortest path, with median detour at most 10%. Falsified if either fails. Protocol in section 6.2.

## 3. Method

```mermaid
flowchart LR
  subgraph Open data
    S2[Sentinel-2 L2A<br/>10 m]
    OB[Open Buildings 2.5D<br/>footprints + heights]
    CHM[Meta/WRI 1 m<br/>canopy height]
    OSM[OpenStreetMap<br/>walk graph, water]
    OM[Open-Meteo<br/>hourly weather]
  end
  OB & CHM & OSM & S2 --> L[Automatic labels<br/>4 classes, soft fractions]
  S2 --> SEG[U-Net R34, selected on val<br/>multispectral input]
  L --> SEG
  SEG --> LC[Current land cover<br/>+ new buildings]
  OB & CHM & LC --> H[Height surface<br/>nDSM 2 m]
  SUN[pvlib sun position] --> SH[Hourly shadow casting]
  H --> SH
  SH --> E[Edge sunlit fraction<br/>per hour]
  OSM --> G[Walk graph]
  E --> G
  OM --> W[Weather multiplier]
  W --> R[Shade-aware Dijkstra]
  G --> R
  GR[Google Routes<br/>comparison only] --> X[Exposure scoring]
  R --> X
```

### 3.1 Study zones
Dhaka Division is about 20,000 km², mostly rural. We train segmentation on urban and peri-urban tiles across the division, and run routing in 4 zones with different morphology: Old Dhaka (irregular, dense), Uttara (planned sectors), Gulshan/Banani (planned, greener), Gazipur or Narayanganj city centre (secondary city). The author confirms the zones.

### 3.2 Automatic labels (4 classes)
Per 10 m pixel, computed from 1 to 4 m sources, stored as **class fractions** (soft labels) because most 10 m urban pixels are mixed:
- 0 Tree canopy: Meta CHM height >= 3 m
- 1 Building: Open Buildings presence (and Microsoft footprints as a cross-check)
- 2 Impervious / bare: neither tree, building, water nor vegetated (NDVI below a threshold tuned on a few hand-checked tiles)
- 3 Water / low vegetation: OSM water polygons, or NDVI above the threshold and not tree

Known label noise: Meta CHM imagery is from 2016 and Google flags inconsistent building positions in Dhaka. We report label agreement between sources as a noise estimate.

### 3.3 Segmentation model
- Three architectures, ImageNet-pretrained, trained identically: U-Net with ResNet-34 encoder (**main model**, selected on validation; see the H1 amendment), SegFormer-B2 (Hugging Face `transformers`, as originally planned) and DeepLabV3+ with ResNet-50 encoder (segmentation-models-pytorch 0.6.0). Input: 10 Sentinel-2 bands + NDVI. In every model the first convolution is widened from 3 to 11 channels with the same rule (mean RGB filter x 3/11).
- Loss: soft cross-entropy on fractions + Dice. Explanation: Dice stops the small tree class being drowned out by impervious pixels.
- Hot-season cloud-free median composites (March to May) per year.
- Training on Kaggle 2x T4 with `torchrun` DDP and fp16.

### 3.4 Shadow model
- Height surface at 2 m: max(building height from Open Buildings, canopy height from CHM). Buildings that the segmentation finds but Open Buildings lacks get the zone's median height (a stated assumption).
- Sun elevation and azimuth from `pvlib` for each hour and date.
- Shadow casting: march along the sun direction over the height raster. A pixel is shaded if any pixel toward the sun rises above the sun ray. Trees let some light through via a transmissivity parameter (value taken from the SOLWEIG literature, verified before use). Implemented in PyTorch so it runs on GPU.
- Unit tests check sun position against a published reference value, and shadow length against the analytic H / tan(elevation) for a single box building.

### 3.5 Exposure and routing
- Each OSM walk edge is sampled every 5 m. Sunlit fraction s_e(t) is the mean unshaded value in a 3 m buffer.
- Edge cost: c_e(t) = length_e x (1 + (a - 1) x w(t) x s_e(t)), where a >= 1 is the sun-aversion factor (a = 1 gives the shortest path; similar in spirit to CoolWalks), and w(t) in [0, 1] is a weather multiplier from heat index and cloud cover (Open-Meteo). Heat index: NWS Rothfusz procedure (verified 2026-11-29). (Corrected during Phase 3: the earlier draft "a x w - 1" made sunny edges cheaper than shaded ones when w < 1/a.)
- Dijkstra per OD pair per hour.
- Outputs: sunlit distance (m), detour (%), and a simple heat dose (sunlit distance x weather multiplier). UTCI via `pythermalcomfort` is an optional secondary metric, only if time allows.

### 3.6 Google comparison (Demo Key, ToS-constrained)
- One Compute Routes call per OD pair (`travelMode: WALK`, `computeAlternativeRoutes: true`).
- Each Google route is scored with the same exposure function. Only scalar metrics are saved.
- ToS rules we follow (Service Specific Terms s.20, read 2026-11-29):
  - Google route coordinates are deleted within 30 days (s.20.3).
  - Google routes are **never drawn on our map or any non-Google map** (s.20.2). Figures show OSM routes only.
  - The demo key is for "evaluation and testing" and production use is prohibited, so the public tool never ships with Google enabled by default. Users who want it bring their own key.
- Open question for the author: s.20.2 does not clearly say whether numeric scoring of a Google route against our own raster counts as "use in conjunction with a non-Google map". If the author is unsure, we drop H7 and run without Google. The paper still stands without it.

## 4. Data, splits, leakage control
- Segmentation split: 2 km grid blocks across Dhaka Division, assigned 70/15/15 train/val/test by block, so neighbouring pixels never cross splits. The 4 routing zones go entirely into the test split.
- Temporal split for H2: train on 2016-2021, test on 2023.
- OD pairs: 50 per zone (200 total), random street nodes, 800 m to 2.5 km straight-line distance, fixed seed.
- Dates: Open-Meteo hourly data for the 10 hottest days of the 2024 and 2025 hot seasons at a Dhaka grid point. Hours: 09:00, 12:00, 15:00, 17:30 local time.

## 5. Baselines and ablations

| Type | Baselines |
|---|---|
| Segmentation | ESA WorldCover 2021 and Impact Observatory 2023, both remapped to 3 shared classes (amendment 2; replaces Dynamic World); compared architectures SegFormer-B2 and DeepLabV3+ (ResNet-50); main model U-Net (ResNet-34), selected on validation |
| Temporal | "Copy last year's layer" |
| Routing | Shortest path; Google default route; shadiest Google alternative; buildings-only shadows; static canopy only (no sun geometry); ours |

Ablations: trees off; segmentation update off; weather multiplier off; sun-aversion a in {1, 1.5, 2, 3, 5} (Pareto curve); 10 m vs 2 m shadow raster.

## 6. Metrics and statistics
- Segmentation: mIoU, per-class IoU, tree F1, building IoU on the 2023 holdout. 3 seeds, mean +/- std.
- Routing: median and IQR of sunlit-distance reduction and detour. Paired Wilcoxon signed-rank test (ours vs shortest) per zone and hour. Bootstrap 95% CIs over OD pairs. Holm correction across tests.

### 6.1 Routing analysis protocol (fixed 2026-11-29, before any zone routing run)
This makes sections 3.4 to 3.5, 4 and 6 exact. It changes no hypothesis or threshold. The Old Dhaka pilot (seed 0 trips, fixed weather) is not reused.

**Inputs**
- Zones: the 4 boxes in `configs/data/zones.yaml`. Walk network = the zone's OSM clip of the Geofabrik 2026-11-27 snapshot, osmnx `walk` filter.
- OD pairs: 50 per zone, seed 2026, both ends at walk-network nodes at least 300 m inside the zone box, straight-line distance 800 to 2,500 m, a walkable route must exist (otherwise redraw).
- Hot days: Open-Meteo archive (`best match`), point 23.8103 N, 90.4125 E, 1 March to 31 May of 2024 and of 2025. For each day, the maximum hourly NWS heat index (from temperature_2m and relative_humidity_2m); the 10 days with the highest maximum per year (ties: earlier date). 20 days in total.
- Weather multiplier w(t) from that day's hourly temperature, humidity and cloud cover at the routing hour; 17:30 is the mean of 17:00 and 18:00.
- Hours: 09:00, 12:00, 15:00, 17:30 local time. Sun position from pvlib at the zone centre.

**Shade** (2 m grid, per zone, per day and hour)
- Main: Open Buildings 2023 buildings (presence >= 0.5) + canopy >= 3 m (transmissivity 0.03), 3 m street corridors carved out of buildings, **plus the segmentation update** (section 3.4): 10 m cells that the U-Net (mean softmax of the 3 trained seeds) labels building, where Open Buildings has no building pixel in the cell, become buildings of the zone's median Open Buildings height (before street carving).
- Edge sunlit fraction: mean of (1 - shade) over open-ground pixels within 3 m of points every 5 m along the edge (all pixels if a window has no open ground).

**Routes**
- Shortest (a = 1) and shade-aware (a = 2, w(t) as above) for every pair, day and hour.
- Ablations, all at a = 2: buildings-only shadows (H6); weather multiplier off (w = 1); segmentation update off; static canopy only (shade = canopy >= 3 m, no sun geometry, same at all hours); shadows cast on a 10 m height raster (block maximum) instead of 2 m. Pareto sweep at 15:00 over a in {1, 1.5, 2, 3, 5}.

**Pair-level outcomes** (per OD pair and hour, mean over the 20 days)
- Sunlit-distance reduction (%) = 100 x (1 - sunlit_shade / sunlit_shortest) (0 if sunlit_shortest = 0); detour (%) = 100 x (length_shade / length_shortest - 1).

**Hypothesis tests** (pooled over the 4 zones unless stated)
- **H3:** supported if, at 12:00 **and** at 15:00, median reduction >= 10% and median detour <= 10% (200 pairs). Reported with Wilcoxon signed-rank tests (one-sided, sunlit_shade < sunlit_shortest, pair-level means) per zone and hour, Holm-corrected over the 16 tests.
- **H4:** per pair and day, edge-set Jaccard of the a = 2 routes at 09:00 and 15:00; pair value = median over days. Supported if at least 20% of pairs have a pair value < 0.7.
- **H5:** pair-level reduction averaged over 12:00 and 15:00; Uttara vs Old Dhaka, one-sided Mann-Whitney U (Uttara smaller). Supported if p < 0.05 and Uttara's median is lower.
- **H6:** same averaged reduction with buildings-only shadows; supported if |median_full - median_buildings_only| / median_buildings_only >= 0.25.
- Every reported median gets a percentile bootstrap 95% CI over OD pairs (10,000 resamples, seed 0).
- H7 (Google) runs separately, after the author adds the API key as a Kaggle Secret.

### 6.2 H8 protocol (fixed 2026-12-04, before any H8 run)
Confirmatory test of the late-afternoon gain. Identical to 6.1 except:
- **New OD pairs:** seed **2027** (the H3 to H6 pairs used 2026; no pair is reused on purpose). 50 per zone, same rules (>= 300 m inside the zone box, 800 to 2,500 m apart, route must exist).
- **Same inputs:** the same 4 zones, **Gazipur included** (no zone is dropped after seeing results), the same 20 hot days, the same zone data (`ssr-zones-data` v1), the same shade model with segmentation update, w(t) from Open-Meteo at 17:30 (mean of 17:00 and 18:00).
- **Only** the 17:30 hour and only the main variant (full shade, a = 2) are run. No ablations.
- **Test:** pair-level means over the 20 days; pooled over the 4 zones (200 pairs). Supported if median reduction >= 10% **and** median detour <= 10%. Bootstrap 95% CIs as in 6.1. Secondary (reported, not part of the verdict): one-sided Wilcoxon per zone, Holm-corrected over 4 tests, and per-zone medians.
- Run once on Kaggle CPU; nothing is changed after seeing the result.

### 6.3 H2 protocol (fixed 2026-12-04, before any H2 code or run)
- **Training data:** the 299 train tiles of the density-stratified split, one tile per year for 2017, 2018, 2019, 2020 and 2021 (1,495 tile-years). Per year: Sentinel-2 L2A median composite of 1 March to 31 May (20 least-cloudy scenes, as for 2023), Open Buildings for that year; canopy height and OSM water are the same as for the 2023 tiles (no yearly versions exist). Labels built exactly as for the 2023 tiles.
- **Validation:** the 64 val tiles, year 2021 only. **Test:** the 67 test tiles.
- **Model:** U-Net R34 (the main model), same settings as the 2023 runs (AdamW, lr 1e-4, poly schedule, batch 8 per GPU x 2 T4, soft CE + Dice, flips/rot90, 3x dense oversampling with tile density taken from the 2023 labels), **40 epochs** (5 years x 18 steps per epoch x 40 = the 3,600 steps of the 200-epoch single-year runs). Best checkpoint by val mIoU. Seeds 0, 1, 2. Per-channel normalisation from the 2017 to 2021 train tile-years.
- **Test procedure:** each model predicts from the **2023** Sentinel-2 composite of every test tile. Truth: building class (argmax of the soft labels) of the 2023 test tiles. Baseline "copy 2021": building class of the 2021 labels of the same tiles (built the same way). Scored on pixels valid in both the 2023 and 2021 labels.
- **Verdict:** H2 supported if the 3-seed mean building IoU of the model is higher than the copy-2021 building IoU. Reported with a bootstrap 95% CI over test tiles (10,000 resamples, seed 0) for the difference (model seed mean minus baseline), plus building precision and recall for both. As a reference (not part of the verdict), the building IoU of the 2023-trained U-Net (H1 runs) on the same pixels.
- Runs on Kaggle only (CPU for data and evaluation, T4 x2 for training); nothing is changed after seeing the result.

## 7. Compute estimate (est.)

| Item | GPU hours (2x T4) |
|---|---|
| Pilot (1 model, 1 seed, small subset) | 1 |
| 4 trained models x 3 seeds | 7 |
| Temporal model (H2), 3 seeds | 2 |
| Inference over the division + shadow casting | 2 |
| Reserve for reruns | 5 |
| **Total** | **17 of 20** |

Data download and label building run on CPU (Kaggle CPU sessions or a laptop). These are guesses until the pilot measures real time per epoch.

**Kaggle session limit (author, 2026-11-29): one notebook session runs at most 11 hours.** Rules that follow:
- One training run (one model, one seed) per session, sized to finish in at most 8 hours, leaving a 3-hour margin.
- Checkpoints are saved to `/kaggle/working` every epoch and at a wall-clock limit, and training resumes from the last checkpoint (`--resume`), so a killed session loses at most one epoch.
- Each finished session's outputs (metrics JSON, run log, best checkpoint) are saved as a Kaggle Dataset version, so later sessions and `make figures` can read them.
- The training script stops itself cleanly at a configurable `max_wall_hours` (default 10).

## 8. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Meta CHM or Open Buildings tiles missing or poor in Dhaka | Use CHMv2 or Microsoft footprints; report coverage |
| Labels too noisy, segmentation fails H1 | Report the negative result; paper becomes routing-first with the CV results as an honest finding |
| No ground-truth shadows in Dhaka | Analytic unit tests plus cross-source consistency; clearly stated limitation; optional small phone-photo check by the author |
| Demo key limit or ToS doubt | Drop the Google comparison (H7) |
| GPU budget overrun | SegFormer-B0 and fewer seeds; pilot measures cost first |
| Planetary Computer access issues | Copernicus Data Space as a second Sentinel-2 source |

## 9. The tool (repo deliverable)
- `ssr` CLI and Python API: `ssr route --from LAT,LON --to LAT,LON --time 2025-04-20T15:00 --zone old_dhaka`
- OSM-only mode with no key needed (default)
- Optional `--google` comparison, using the user's own key from `.env`
- Proposed extras: "best time to leave" sweep across hours; Gradio demo on Hugging Face Spaces (OSM basemap, our routes only)

## 10. Timeline (proposed: 6 weeks, author to confirm)

| Week | Milestone |
|---|---|
| 1 | Scaffold, data download, label pipeline, Checkpoint 3 |
| 2 | Shadow model + routing with tests; pilot segmentation |
| 3 | Full segmentation runs and temporal test |
| 4 | Routing experiments, Google comparison, ablations, Checkpoint 4 |
| 5 | Figures, README, paper draft |
| 6 | Paper revision, arXiv package, GitHub release |

## 11. Paper outline

**Paper framing ("when does it help", option A of 2026-12-04), approved by the author after the H1 and H3 to H6 results:** "When does shade-aware routing help?" The diurnal pattern is the central finding. Working title: *ThermoWalk: When Does Shade-Aware Pedestrian Routing Help? Open-Data Evidence from Dhaka* (final title chosen in Phase 6). arXiv category: cs.CY primary (or physics.soc-ph), cs.CV cross-list. Failed hypotheses (H3, H5) are reported as results, not hidden. The 17:30 gains are descriptive only (not pre-registered). (Updated 2026-12-05: after this framing, H8 was pre-registered in commit 9e49520 and tests the 17:30 gain on new trips in the same zones and days; the 17:30 gains of the H3 to H6 run stay descriptive.)

1. **Introduction**: pedestrian heat exposure in Dhaka; shade routing tools rely on LiDAR or 3D city models the Global South lacks; question: when, and how much, does shade-aware routing reduce sun exposure with open data only? Contributions: (i) open, reproducible pipeline (no LiDAR); (ii) pre-registered test over 200 trips and 20 hot days showing small midday gains (H3 not supported) and large late-afternoon gains (descriptive); (iii) time-of-day dependence (H4) and the role of trees (H6); (iv) coarse (10 m) shadows inflate the gains about threefold.
2. **Related work**: shade and heat-aware routing (CoolWalks, CoolPath, HeiGIT, Da et al., Feng et al.); open land-cover maps; urban radiation models.
3. **Data**: open layers, automatic labels, label-noise analysis, Kaggle reproducibility (bit-identical local and Kaggle tiles).
4. **Method**: segmentation (U-Net selected on validation, two amendments), height surface, shadow casting, weather-weighted routing, pre-registered protocol (PLAN 6.1).
5. **Experimental setup**: zones, OD pairs, hot days, baselines, statistics.
6. **Results**: H1 (maps); H3 to H6 (routing), each with its threshold and verdict; diurnal curve; Pareto trade-off.
7. **Ablations and analysis**: trees, weather multiplier, segmentation update, static canopy, 10 m vs 2 m shadows, morphology (H5 against the CoolWalks expectation), why Gazipur shows no gain (sparse OSM network).
8. **Limitations**: H1 measured against our own labels; no field validation of shade; OSM completeness; 3 m street-width assumption; segmentation update may add false buildings; transmissivity from SOLWEIG; heat index is a proxy, not UTCI; canopy imagery 2017 to 2020.
9. **Conclusion**, AI-use disclosure, code and data availability.
