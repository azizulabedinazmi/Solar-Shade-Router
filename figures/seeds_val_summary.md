| Model | Seeds | Val mIoU | Tree | Building | Impervious/bare | Water/low veg |
|---|---|---|---|---|---|---|
| unet_r34 | 0,1,2 | 0.529 ± 0.005 | 0.530 ± 0.004 | 0.401 ± 0.008 | 0.480 ± 0.011 | 0.705 ± 0.003 |
| segformer_b2 | 0,1,2 | 0.504 ± 0.002 | 0.536 ± 0.002 | 0.369 ± 0.002 | 0.416 ± 0.006 | 0.696 ± 0.001 |
| deeplabv3plus_r50 | 0,1,2 | 0.469 ± 0.001 | 0.501 ± 0.003 | 0.339 ± 0.004 | 0.363 ± 0.003 | 0.672 ± 0.001 |

Best-epoch validation IoU, mean ± sample std over seeds. Test split not used.
