## H2: temporal update (PLAN.md 6.3)

67 test tiles, 4,381,632 pixels valid in 2021 and 2023. Truth: 2023 building class (Open Buildings 2023 based labels).

| Method | Building IoU | Precision | Recall |
|---|---|---|---|
| U-Net trained on 2017-2021 (3 seeds, mean) | 0.413 ± 0.005 | 0.478 | 0.752 |
| Copy 2021 building map | 0.517 | 0.670 | 0.693 |
| Reference: U-Net trained on 2023 (not part of H2) | 0.421 | | |

Difference (model minus copy-2021): -0.104, bootstrap 95% CI over tiles [-0.113, -0.095]. **H2 not supported.**
