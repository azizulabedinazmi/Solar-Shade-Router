## Routing results (PLAN.md 6.1)

200 OD pairs, 20 hot days. Medians of pair-level means, bootstrap 95% CI.

| Hypothesis | Result | Threshold | Supported |
|---|---|---|---|
| H3 12:00 | reduction 0.9% [0.4, 1.4], detour 0.1% [0.0, 0.2] | >= 10% / <= 10% | no |
| H3 15:00 | reduction 4.6% [2.7, 6.3], detour 0.4% [0.2, 0.7] | >= 10% / <= 10% | no |
| H4 | 46% of pairs change route (Jaccard < 0.7) | >= 20% | yes |
| H5 | Uttara 5.6% [3.0, 7.6] vs Old Dhaka 4.5% [2.2, 6.9], p = 0.9 | Uttara lower, p < 0.05 | no |
| H6 | full 3.5% [2.3, 4.8] vs buildings-only 1.1% [0.7, 1.9], change 211% | >= 25% | yes |

### Median reduction / detour (%) by variant and hour (a = 2)

| Variant | 09:00 | 12:00 | 15:00 | 17:30 |
|---|---|---|---|---|
| buildings_only | 1.9 / 0.3 | 0.0 / 0.0 | 2.0 / 0.2 | 10.2 / 0.6 |
| coarse_10m | 13.3 / 0.9 | 14.8 / 1.1 | 14.4 / 0.9 | 9.8 / 0.2 |
| full | 4.0 / 0.4 | 0.9 / 0.1 | 4.6 / 0.4 | 10.4 / 0.6 |
| no_seg_update | 4.2 / 0.4 | 0.8 / 0.1 | 4.3 / 0.5 | 11.6 / 0.7 |
| static_canopy | 0.4 / 0.0 | 0.5 / 0.0 | 0.4 / 0.0 | 0.4 / 0.0 |
| weather_off | 4.5 / 0.5 | 1.0 / 0.1 | 5.3 / 0.5 | 16.8 / 1.1 |
