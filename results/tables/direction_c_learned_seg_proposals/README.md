# Direction C: Learned Selection of Semantic and Instance Depth Updates

Semantic boundaries and instance contours each generate a set of candidate depth updates. A separate selector for each route predicts the expected gain in absolute relative error (AbsRel). The comparison includes the shared UniDepthV2 baseline, full updates, uniform half-strength updates, and learned selection. The uniform and learned arms use 50% of the L1 magnitude of the full update for that route on each image. The regenerated full proposals matched their archived arrays pixel for pixel on all 654 test images.

## Development and model selection

The 600 development images were split into 480 for fitting and 120 for choosing between maximum tree sizes of 7 and 15 leaves. Both routes selected 15 leaves and were refit on the full 600-image split. The semantic selector used 597,345 candidate pixels from the 599 images with eligible proposals. The instance selector used 597,350 pixels from all 600 images. On 195 separate development validation images, learned selection reduced boundary AbsRel by 0.001242 for semantic proposals and 0.001270 for instance proposals relative to their respective uniform controls. [Tuning grid](development_grid.csv) · [Frozen settings](frozen_config.json) · [Development validation](validation_comparison.csv)

## Results on 654 official test images

| Method | Boundary AbsRel ↓ | Full-image AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | New texture jumps ↓ | CPU postprocessing (ms/image) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original UniDepthV2 | 0.170171 | 0.114546 | 0.398888 | 89.2217% | 0 | 0.00 |
| Semantic · full | 0.169563 | 0.114515 | 0.398332 | 89.2197% | 20,115 | 15.39 |
| Semantic · uniform half | 0.169653 | 0.114512 | 0.398473 | 89.2244% | 6,199 | 15.87 |
| Semantic · learned | **0.168498** | 0.114401 | 0.398177 | 89.2364% | 5,705 | 36.39 |
| Instance · full | 0.169538 | 0.114513 | 0.398320 | 89.2198% | 20,569 | 15.45 |
| Instance · uniform half | 0.169637 | 0.114510 | 0.398465 | 89.2244% | 6,322 | 15.93 |
| Instance · learned | **0.168455** | 0.114397 | 0.398160 | 89.2369% | 5,897 | 36.80 |

- **Semantic proposals.** Boundary AbsRel fell by 0.001155 (about 0.68%) relative to the matched-budget uniform arm. The 95% paired image-level bootstrap interval was [−0.001289, −0.001024]. Error fell on 493 images, rose on 157, and was unchanged on 4. The method introduced 494 fewer texture jumps.
- **Instance proposals.** Boundary AbsRel fell by 0.001183 (about 0.70%). The 95% interval was [−0.001326, −0.001043]. Error fell on 486 images, rose on 164, and was unchanged on 4. The method introduced 425 fewer texture jumps.
- **Boundaries between instances of the same class.** The shared evaluation subset contains 251 images and 138,001 pixels. For instance proposals, learned selection reduced AbsRel from 0.171472 to 0.168833 relative to the uniform control, with a 95% interval of [−0.003461, −0.001858] for the difference. Learned selection over semantic proposals also reduced AbsRel in this subset, by 0.001066. With pixels pooled across images, nonzero semantic and instance proposals covered about 35.6% and 36.4% of the ground-truth boundary band, respectively. [Per-image results](test_metrics.csv) · [Paired comparisons](test_summary.json)

Learned selection added about 20–21 ms/image of CPU postprocessing relative to uniform updates. Both routes reused OneFormer masks. In the original run on an RTX 4070 Laptop GPU, mask generation averaged 108.02 ms/image and used approximately 598 MiB of peak allocated GPU memory. Each route had its own absolute update budget, so the matched comparisons apply within each route.

## Examples and reproduction

For both routes, NYU image #88 had the largest improvement relative to the corresponding uniform control and #464 had the largest regression. The figures show the full proposal, both sets of update weights, and per-pixel error changes at ground-truth depth boundaries. The displayed depth maps use unclipped predictions. Scoring applies the course's depth clipping rule. [Semantic improvement](../../figures/direction_c_learned_seg_proposals/semantic_nyu_0088_best.png) · [Semantic regression](../../figures/direction_c_learned_seg_proposals/semantic_nyu_0464_worst.png) · [Instance improvement](../../figures/direction_c_learned_seg_proposals/instance_nyu_0088_best.png) · [Instance regression](../../figures/direction_c_learned_seg_proposals/instance_nyu_0464_worst.png)

Follow the [main README](../../../README.md#learn-from-segmentation-proposals-and-compare-fusion) to prepare the Direction C predictions and OneFormer labels. The weights in `models/learned_seg_proposals/` can be used directly for evaluation. The [frozen model configuration](../../../models/learned_seg_proposals/frozen_config.json) records the parameters and checksums. The commands below tune and refit the selectors and regenerate the figures from that run.

```powershell
$env:LOKY_MAX_CPU_COUNT = '4'
$newRun = 'outputs/improvement/direction_c_learned_seg_proposals_repro'
python -m src.improvement.run_direction_c_learned_seg_proposals all --output $newRun
python -m src.improvement.render_direction_c_learned_seg_proposals --run-dir $newRun --model-package $newRun --figures outputs/figures/direction_c_learned_seg_proposals_repro
```
