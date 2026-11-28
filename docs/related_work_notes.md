# Related work notes (Phase 1, first pass, 2026-11-29)

Status column: **verified** = abstract page read; **partial** = page read but key details missing; **unverified** = not confirmed, do not cite yet.

## A. Shade / heat-aware pedestrian routing

| # | Work | ID / link | Status | What it does | How we differ |
|---|---|---|---|---|---|
| 1 | Da, Chhibba, Jaiswal, Middel, Wei. *Shaded Route Planning Using Active Segmentation and Identification of Satellite Images.* CIKM 2024 demo | [arXiv:2407.13689](https://arxiv.org/abs/2407.13689) | verified | Segmentation foundation models extract shade from high-res satellite images; shade ratio used as graph edge weight | Closest CV competitor. Theirs segments shade visible in one image (static, tied to capture time). We model shade for any hour from heights + sun position, using only open data in a city without high-res open imagery |
| 2 | Da, Liu, Shivakoti, Kutralingam, Yang, Wei. *DeepShade: Enable Shade Simulation by Text-conditioned Image Generation.* 2025 | [arXiv:2507.12103](https://arxiv.org/abs/2507.12103) | verified | Blender shadow simulation + diffusion model generates time-conditioned shade images; routing in Tempe, AZ | Time-dependent like ours, but generative and US-only. We use explicit geometric shadow casting, cheaper and interpretable |
| 3 | Patel, Sudharsan, Brooks, Kamath, Crawley, Coudert, Baumer, Niyogi. *CoolPath Tool: A Thermal Comfort Path Planning Tool for Urban Mobility.* 2026 | [arXiv:2602.02540](https://arxiv.org/abs/2602.02540) | verified | GPU SOLWEIG UTCI maps from building/tree/terrain models; routes ranked by UTCI; Austin, TX; search snippet says Google Maps route candidates | Very close to our "re-rank Google routes" idea. Needs DSM/canopy models that Austin has and Dhaka lacks. We test what is possible with global open layers only |
| 4 | Wolf, Vierø, Szell. *CoolWalks for active mobility in urban street networks.* Sci. Rep. 15, 14911 (2025) | [arXiv:2405.01225](https://arxiv.org/abs/2405.01225), DOI 10.1038/s41598-025-97200-2 | verified | Building-shadow routing on OSM with a sun-aversion parameter; CoolWalkability metric; grid vs irregular networks (Manhattan, Barcelona, Valencia) | Buildings only, cadastral heights. We add trees and weather and target a dense, irregular Global South city. Their finding that grids gain little is a hypothesis we can test in Dhaka |
| 5 | Li, Yoshimura, Tu, Ratti. *A pedestrian level strategy to minimize outdoor sunlight exposure in hot summer.* 2019 | [arXiv:1910.04312](https://arxiv.org/abs/1910.04312) | partial | Search snippet: Street View panoramas + sun path, routing in Shibuya, Tokyo. The arXiv abstract itself gives no details | Street View is not usable under our ToS-safe rule. Read full PDF before citing details |
| 6 | HeiGIT / HEAL. *Heat-avoiding routing* (blog, 2026-06-11) | [heigit.org/?p=42877](https://heigit.org/?p=42877), app shaded.openrouteservice.org | verified (blog) | DSM+DTM shadow simulation at 9/12/15/18 h, Solar-Exposure-Index as openrouteservice weight, 80+ German cities | Deployed open tool, but needs a national DSM. Strong engineering baseline to compare design against. Cite as software/blog |
| 7 | Feng, Zhang, Xue, Chen, Meng. *Walking in the Shade: Shadow-oriented Navigation for Pedestrians.* SIGSPATIAL 2024, pp. 677-680 | DOI 10.1145/3678717.3691287 | verified (Crossref metadata) | Snippet: OSM + LoD2 3D models + ray-traced shadows | Needs LoD2 city models. Method details still from snippet only |
| 8 | den Hartog. TU Delft MSc thesis (2026), UTCI-weighted OSM routing | [repository.tudelft.nl](https://repository.tudelft.nl/file/File_c50ad80c-876e-4f51-a3c8-960f64ec4b8f?preview=1) | **unverified** | Snippet: hourly UTCI sampled onto OSM edges | Verify title/author before citing |

## B. Open data layers we would build on

| Layer | ID / link | Status | Use | Notes |
|---|---|---|---|---|
| Meta/WRI 1 m global canopy height (Tolan et al.) and CHMv2 (Brandt et al. 2026) | [AWS registry](https://registry.opendata.aws/dataforgood-fb-forests/), [arXiv:2603.06382](https://arxiv.org/abs/2603.06382) | verified (CC BY 4.0) | Tree canopy mask and tree heights for shadows | Confirm Dhaka tiles exist and which version to use |
| Google Open Buildings 2.5D Temporal (2016 to 2023, heights 0 to 100 m) | [Earth Engine catalog](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_Research_open-buildings-temporal_v1) | partial | Building footprints and heights | Google notes position/confidence inconsistency **in Dhaka**. Height training mostly US/EU. Bangladesh in country list not yet confirmed. Check licence |
| Microsoft Global ML Building Footprints | to look up | unverified | Second footprint source | Heights only in some regions |
| Sentinel-2 L2A (10 m) | Copernicus / Planetary Computer | known open | Input imagery for segmentation | 10 m is coarse for street-scale shade |
| OpenStreetMap | openstreetmap.org (ODbL) | known open | Walking graph, water, landuse labels | Derived data must stay ODbL |
| Open-Meteo historical weather | to look up | unverified | Reproducible hourly temperature, humidity, radiation | Google Weather history is short |
| OpenAerialMap drone imagery | openaerialmap.org | no Dhaka city coverage found | Possible high-res validation patches | Found only Cox's Bazar camps (outside Dhaka Division) |

## C. Dhaka heat context (for the introduction)
Search found field studies of street greenery and street geometry vs thermal comfort in Dhaka (Sharmin and colleagues; a BUET campus study) and satellite UHI maps of Dhaka. None of them do routing. These need proper lookup before citing.

## D. Update 2026-11-29 (after Checkpoint 1, Framing A approved)
- Verified: SegFormer, U-Net, DeepLabV3+, Dynamic World, ESA WorldCover, pvlib, SOLWEIG, UMEP, UTCI, Feng et al. Full table in `thermowalk-paper/references_check.md`.
- Open Buildings V3 lists Bangladesh (BGD). Licence CC BY 4.0 or ODbL. The 2.5D Temporal page lists regions, not countries.
- Microsoft footprints: CDLA Permissive 2.0; Bangladesh included (19M structures in 2023 update); heights for Bangladesh not confirmed.
- Meta/WRI CHM: CC BY 4.0, global layer at `s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/` (no AWS account needed). Source imagery 2016 Maxar, so it is dated for Dhaka.
- Open-Meteo historical: ERA5 / ERA5-Land / IFS, hourly temperature, humidity, cloud cover, shortwave radiation. No UV index in hourly list. No key for non-commercial use.
- Google ToS (read 2026-11-29): Routes s.20.2 forbids use with a non-Google map; s.20.3 allows lat/lng caching up to 30 days. Weather s.22.2 caching from 1 hour up to 240 hours (hourly history). Demo Project terms: evaluation and testing only, production prohibited, limits can change without notice.

## Gaps still to search before the paper
- 5 to 10 more works: semantic segmentation of urban land cover from Sentinel-2 with weak / OSM labels (e.g. Dynamic World, ESA WorldCover as baselines), building height estimation from Sentinel-1/2, shadow casting tools (e.g. pvlib, UMEP/SOLWEIG).
- Full-text reads of #1, #3, #4 to extract their evaluation metrics.
