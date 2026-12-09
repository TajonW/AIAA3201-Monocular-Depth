# Direction C: Fusion of RGB, Semantic, and Instance Proposals

At each pixel, fusion uses the three previously trained selectors to pick the full candidate update with the highest predicted AbsRel gain, then applies the existing soft ranking to allocate update weights. Each branch uses its original candidate generation rules. Ties favor RGB. All four arms use the same per-image budget, set to 50% of the L1 magnitude of the full RGB candidate update. If the selected proposals cannot fill the budget, fusion uses RGB candidates for that image. All 654 test images met the shared budget. The rules were fixed before development validation and testing. [Frozen rules](frozen_config.json) · [195 development validation images](validation_comparison.csv)

## Results on 654 official test images

| Method | Boundary AbsRel ↓ | Full-image AbsRel ↓ | Same-class instance boundary AbsRel ↓ | New texture jumps ↓ |
| --- | ---: | ---: | ---: | ---: |
| RGB only | 0.166498 | 0.114185 | 0.167930 | 2,721 |
| RGB + semantic | 0.166296 | 0.114187 | 0.167551 | 5,511 |
| RGB + instance | **0.166285** | 0.114186 | 0.166619 | 5,601 |
| RGB + semantic + instance | 0.166286 | 0.114187 | **0.166476** | 5,665 |

Relative to RGB alone, mean boundary AbsRel changed by **−0.000202, −0.000213, and −0.000212** in the three fusion arms. The 95% paired image-level bootstrap intervals were [−0.000270, −0.000135], [−0.000282, −0.000145], and [−0.000291, −0.000144], respectively. Full-image AbsRel remained close to RGB alone, while off-boundary AbsRel rose slightly in all fusion arms. Compared with RGB + instance, adding semantic proposals increased overall boundary AbsRel by approximately 0.00000155, with a paired interval that included zero. On the 251 images with qualifying same-class instance boundaries, adding semantic proposals reduced AbsRel by a further 0.000143. [Per-image results](test_metrics.csv) · [Summary and paired intervals](test_summary.json)

In the three-way fusion, about **61.8%** of the absolute update budget came from RGB, **16.0%** from semantic proposals, and **22.2%** from instance proposals. Adding any segmentation branch roughly doubled the number of new texture jumps relative to RGB alone. Fusion reused the archived OneFormer masks. In the original run on an RTX 4070 Laptop GPU, OneFormer averaged **108.02 ms/image** and used **597.99 MiB of peak allocated GPU memory**, which is an additional deployment cost. Fusion thus yielded small boundary gains, particularly between instances of the same class, while introducing more texture jumps and requiring segmentation inference.

## Reproduction

Fusion reuses the RGB weights in `models/learned_gate/` and the semantic and instance proposal weights in `models/learned_seg_proposals/`. The [RGB configuration](../../../models/learned_gate/frozen_config.json) and [proposal model configuration](../../../models/learned_seg_proposals/frozen_config.json) record their weight checksums. Follow the [main README](../../../README.md#learn-from-segmentation-proposals-and-compare-fusion) to prepare UniDepthV2 predictions and OneFormer labels. The RGB baseline reproduced the archived per-image metrics and texture-jump counts in the original run. Use `--verify-archive` to check this agreement when replaying the original caches.

```powershell
$env:LOKY_MAX_CPU_COUNT = '4'
python -m src.improvement.run_direction_c_proposal_fusion --output outputs/improvement/direction_c_proposal_fusion_repro
```
