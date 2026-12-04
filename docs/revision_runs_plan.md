# Revision runs after the simulated review (plan, 2026-12-05)

Status: **draft for the author's approval**. Nothing here has been run. Once approved, this file is committed before any run, the same way the earlier analyses were pre-registered.

All analyses below come after the H3 to H8 results. They are **post-review sensitivity analyses**: reported as descriptive, with no new hypotheses or thresholds, and none of them can change a verdict in Table 1.

## What the saved outputs already contain

`results/kaggle/ssr-routing/routing/<zone>_routes.csv.gz` and the H8 equivalents have one row per zone, pair, day, hour, variant and aversion, with these columns:

| Column(s) | What they hold |
|---|---|
| `short_len`, `short_sun` | Shortest route length and sunlit metres |
| `route_len`, `route_sun` | Shade-aware route length and sunlit metres |
| `w` | Weather multiplier |
| `sun_elevation` | Sun elevation |

Absolute metres and weighted exposure can therefore be computed **without re-routing**. Route geometry is not saved, so anything that re-scores a route on a different shade map needs a new routing run.

## Run A: re-analysis of the saved tables (Kaggle CPU, about 5 min, no routing)

New script `scripts/analyze_revision.py`, run in a new notebook `SSR-Revision-Analysis` that reads the `ssr-routing` and `ssr-routing-h8` outputs.

| # | Review item | Output |
|---|---|---|
| A1 | Required 1 (absolute exposure) | Median `short_sun - route_sun` (metres avoided) per hour, per zone and pooled, with 95% CI; also median `short_sun` per hour |
| A2 | Required 1 (weighted exposure) | Metres avoided x `w` (the "heat dose" in PLAN.md section 3), and metres avoided x clear-sky beam irradiance from pvlib (Ineichen model, Dhaka, that day and hour) |
| A3 | Required 3 (inference units) | Zone-stratified bootstrap (resample trips within each zone, equal zone weights) and a zone-and-day cluster bootstrap for every pooled median in Table 1; per-zone medians for every hour |
| A4 | Suggested 13 | Distribution of `short_sun` per hour; share of trips with `short_sun = 0` (scored as 0) |
| A5 | Required 1 (estimand check) | Ratio of medians (`sum avoided / sum short_sun`) next to the day-averaged median ratio, to show how sensitive the headline is to the estimand |

Paper changes: new rows or columns in Table 1, absolute metres in Fig. diurnal (a third panel), and rewritten H3/H8 text and abstract in whatever terms the numbers support.

## Run B: new routing variants (Kaggle CPU, about 45 to 60 min)

`run_routing.py` gets new variants plus one extra scoring column, behind a config switch so the original run stays reproducible. Same 200 trips, 20 days and 4 hours, a = 2. The original run took 24 min of CPU time.

| # | Review item | Variant or change |
|---|---|---|
| B1 | Required 2 (H8 robustness) | `heights_minus20`, `heights_plus20`: building and canopy heights x 0.8 and x 1.2 |
| B2 | Required 2 | `shift_1px`: building layer shifted by one 2 m pixel in each of 4 directions (median over the 4) |
| B3 | Required 4 (10 m ablation) | `coarse_10m_mean`: block mean in place of block maximum; also report 12:00 in Fig. ablation |
| B4 | Required 5 (H6 on a common map) | Every variant's route is also scored on the full shade map (new column `route_sun_full`) |
| B5 | Suggested 2 (H4 materiality) | Extra sunlit metres from following the 09:00 shade-aware route at 15:00, and the reverse (scored on the 15:00 map) |
| B6 | Suggested 3 (a-sweep) | a in {1.5, 3, 5} at all four hours (currently 15:00 only) |

Optional, only if you want it (adds about 15 min): an extra hour at about 06:30, whose sun elevation is close to that at 17:30, to test the elevation explanation (Suggested 4).

H8 trips are included for B1 to B3, so the 17:30 sensitivity also covers the confirmatory set.

## What is not covered by either run

- Field validation and real trips: these need data that we do not have.
- Required 7 (citations): done separately, each source verified and logged in `references_check.md`.
- OSM completeness for Gazipur (Suggested 10): a separate small CPU check could compare OSM road length with Open Buildings density per zone. Not included unless you ask.

## Steps after approval

1. Commit this file (it is the registration).
2. Write `analyze_revision.py` and the `run_routing.py` variants, with unit tests (shift and scale of the height layers, block mean, cross-hour scoring); `make check` must pass.
3. Run small local pilots on one zone and two days (debug only, not reported).
4. **Ask before each Kaggle push**: Run A first, then Run B.
5. Export the new numbers to `generated/numbers.tex` and update the figures and text.
6. Remove the two draft notes in the paper that these runs resolve.

Compute: CPU only, about 1 to 1.5 hours of Kaggle CPU time in total. No GPU hours are used.
