### H1 evaluation, test split (67 tiles, 4,382,218 pixels scored)

| Method | 3-class mIoU | Tree | Built-up or bare | Water or low veg |
|---|---|---|---|---|
| unet_r34 (n=3 seeds) | 0.649 ± 0.006 | 0.366 ± 0.011 | 0.867 ± 0.007 | 0.714 ± 0.005 |
| segformer_b2 (n=3 seeds) | 0.615 ± 0.002 | 0.362 ± 0.005 | 0.812 ± 0.001 | 0.671 ± 0.002 |
| deeplabv3plus_r50 (n=3 seeds) | 0.584 ± 0.002 | 0.319 ± 0.004 | 0.788 ± 0.001 | 0.646 ± 0.003 |
| worldcover_2021 | 0.464 | 0.296 | 0.662 | 0.434 |
| io_lulc_2023 | 0.352 | 0.135 | 0.577 | 0.344 |

Truth: our automatic labels (argmax). Same pixels for every row.
