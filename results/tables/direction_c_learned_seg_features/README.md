# Direction C: Adding Segmentation Boundary Distance to the RGB Selector

All three arms use the same local RGB candidate update and the same 50% per-image L1 update budget. The original selector uses seven RGB and predicted-depth features. The semantic and instance arms each add one distance-to-boundary feature from OneFormer. Distance is divided by the selected window limit and capped at 1. Pixels without valid segmentation are assigned 1. All three models use 15 leaves per tree and 60 iterations. The original selector reproduced its archived per-image depth metrics and new texture-jump counts on all 654 test images.

## Tuning and evaluation

The candidate settings were fitted on 480 development images and selected separately by boundary AbsRel on an internal holdout of 120 images. The selected distance limits were 3 px for semantic boundaries and 6 px for instance contours. All three models were refit on the full 600 images using the same 600,000 sampled training pixels. The separate 195-image development validation set was used to check the frozen models before evaluation on the 654 official test images. [Tuning grid](development_grid.csv) · [Frozen settings](frozen_config.json) · [Development validation](validation_comparison.csv)

| Selector | Boundary AbsRel ↓ | Full-image AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | New texture jumps ↓ | CPU postprocessing (ms/image) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original RGB selector | 0.16649819 | 0.11418467 | 0.397077 | 89.2621% | 2,721 | 55.40 |
| With semantic boundary distance | 0.16649756 | 0.11418468 | 0.397077 | 89.2621% | 2,669 | 56.97 |
| With instance contour distance | 0.16650120 | 0.11418520 | 0.397076 | 89.2621% | 3,100 | 56.55 |

- **Semantic distance.** Mean boundary AbsRel changed by −6.30×10⁻⁷ relative to the original selector. The 95% image-level bootstrap interval was [−1.80×10⁻⁶, +5.52×10⁻⁷]. Error fell on 355 images, rose on 298, and was unchanged on 1. The arm introduced 52 fewer texture jumps, while full-image and off-boundary errors were nearly unchanged.
- **Instance distance.** Mean boundary AbsRel changed by +3.01×10⁻⁶. The 95% interval was [+4.74×10⁻⁷, +6.15×10⁻⁶]. Error fell on 354 images, rose on 299, and was unchanged on 1. The arm introduced 379 more texture jumps.
- **Same-class instance boundaries.** The subset contains 251 images and 138,001 evaluated pixels. Mean changes were +2.23×10⁻⁶ for semantic distance and +6.99×10⁻⁶ for instance distance. Both paired intervals included zero. [Per-image results](test_metrics.csv) · [Summary and paired intervals](test_summary.json)

The semantic and instance models used the additional feature at 27 and 44 splits, respectively, out of 840 split nodes per model. Computing the feature added about 1–2 ms/image of CPU time. The reused OneFormer masks originally required **108.02 ms/image and 597.99 MiB of peak allocated GPU memory** on an RTX 4070 Laptop GPU, including preprocessing, inference, and mask postprocessing. The three arms had similar full-image accuracy. We retained the original RGB selector as the main method.

## Visualization and reproduction

The instance arm was selected for illustration based on the 195 development validation images. On the official test split, boundary AbsRel fell by 0.000157 on image #351 and rose by 0.000611 on image #125. Blue shows lower error relative to the original selector, and red shows higher error. [Improvement case](../../figures/direction_c_learned_seg_features/nyu_0351_largest_gain.png) · [Regression case](../../figures/direction_c_learned_seg_features/nyu_0125_largest_regression.png)

This experiment uses the existing Direction C development and test predictions, OneFormer labels, and the original selector's dependencies. The following commands train the selectors, compute paired comparisons, and regenerate the example figures in separate output directories.

```powershell
$env:LOKY_MAX_CPU_COUNT = '4'
$newRun = 'outputs/improvement/direction_c_learned_seg_features_repro'
python -m src.improvement.run_direction_c_learned_seg_features all --output $newRun
python -m src.improvement.render_direction_c_learned_seg_features --run-dir $newRun --model-package $newRun --figures outputs/figures/direction_c_learned_seg_features_repro
```

The semantic and instance arms use the weights in `models/learned_seg_boundary_features/`. The RGB control uses the weights in `models/learned_gate/`. The [boundary-distance configuration](../../../models/learned_seg_boundary_features/frozen_config.json) and [RGB configuration](../../../models/learned_gate/frozen_config.json) record the weight checksums. The [main README](../../../README.md#learn-from-segmentation-proposals-and-compare-fusion) lists the cache preparation and evaluation commands.
