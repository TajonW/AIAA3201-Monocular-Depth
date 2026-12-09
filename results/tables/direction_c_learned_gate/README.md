# Direction C: Learning Where to Apply Local RGB Depth Refinement

Frozen UniDepthV2 predictions and local grayscale-guided refinement provide the input depth and candidate updates. The training target is the pixel-level AbsRel of the original prediction minus its AbsRel after applying the full local update. The gradient-boosted tree selectors share seven image and predicted-depth features. The full-feature selector also uses the within-image uncertainty percentile. [Feature definitions and frozen settings](frozen_config.json)

## Data and matched-budget controls

- A 26-image development pilot checked the labels and budget. The training pipeline sampled up to 1,000 eligible candidate pixels per image from 600 development images. It split the images into 480 for training and 120 for comparing trees with a maximum of 7 or 15 leaves. Each selector chose its setting by boundary AbsRel and was then fit on the full 600-image split. The frozen models were evaluated on 195 separate development validation images and 654 official test images.
- The four matched-budget arms use 50% of the total absolute depth change from the full grayscale-guided update, per image. The uniform arm applies a coefficient of 0.5 to each candidate. The three ranking methods share a 10-percentile transition in update weight and solve for the threshold that matches the budget. The budget is computed from the candidate band in the fixed crop, in meters summed over pixels. The ground-truth validity mask is used for labeling and scoring.
- Evaluation uses the common ground-truth boundary band, filled NYU depth maps, and the course depth range. AbsRel and other depth metrics are averaged equally across images. Paired intervals use 2,000 image-level bootstrap draws. New texture jumps are counted on the fixed pixel pairs from the earlier uncertainty experiment. CPU postprocessing time covers the local filter, the features required by each arm, and selection.

## Results

The development set yielded 600,000 training pixels. Both selectors chose a maximum of **15 leaves** per tree. On the 195 development validation images, matched-budget uniform updates had a boundary AbsRel of **0.166785**, and both learned selectors reached approximately **0.163719**. [Internal tuning grid](development_grid.csv) · [Development validation](validation_comparison.csv)

### Results on 654 official test images

| Method | Boundary AbsRel ↓ | Full-image AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | New texture jumps ↓ | CPU postprocessing (ms/image) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original UniDepthV2 | 0.170171 | 0.114546 | 0.39889 | 89.2217% | 0 (reference) | 0 |
| Full local grayscale-guided refinement | 0.168876 | 0.114458 | 0.39704 | 89.2312% | 12,875 | 69.91 |
| Matched-budget uniform updates | 0.169296 | 0.114479 | 0.39781 | 89.2320% | 4,507 | 72.24 |
| Uncertainty ranking | 0.169891 | 0.114546 | 0.39789 | 89.2183% | 15,815 | 85.29 |
| Learned selection without confidence | 0.166498 | 0.114185 | 0.39708 | 89.2621% | 2,721 | 227.47 |
| Learned selection with confidence | 0.166498 | 0.114184 | 0.39708 | 89.2622% | 2,790 | 232.24 |

Learned selection with confidence reduced boundary AbsRel by **0.002798** relative to the matched-budget uniform arm. The 95% paired bootstrap interval was **[−0.003101, −0.002505]**. Error fell on 508 images, rose on 145, and was unchanged on 1. Boundary AbsRel fell by **0.002378** relative to full local grayscale-guided refinement. Both learned selectors introduced substantially fewer depth jumps in flat textured regions. Including confidence reduced boundary AbsRel by a further **0.00000025**, with a paired interval that included zero. The selector without confidence uses fewer inputs, introduced 2,721 texture jumps, and took about 3.3 times as long for CPU postprocessing as full local grayscale-guided refinement. [Per-image metrics](test_metrics.csv) · [Summary and intervals](test_summary.json)

- On test image #435, learned RGB selection without confidence reduced boundary AbsRel by 0.025405 relative to matched-budget uniform updates. [Improvement case](../../figures/direction_c_learned_gate/no_confidence/nyu_0435_improvement.png)
- On test image #297, the same comparison increased boundary AbsRel by 0.006824. [Regression case](../../figures/direction_c_learned_gate/no_confidence/nyu_0297_regression.png)

The confidence variant has examples for the same two images. [Improvement with confidence](../../figures/direction_c_learned_gate/with_confidence/nyu_0435_improvement.png) · [Regression with confidence](../../figures/direction_c_learned_gate/with_confidence/nyu_0297_regression.png)

## Reproduction

Use a Python 3.11 environment with the Direction C caches and dependencies. The recorded run uses scikit-learn 1.8.0, joblib 1.5.3, and threadpoolctl 3.6.0. [Experiment configuration](../../../configs/direction_c_learned_gate.yaml)

```powershell
python -m pip install -r requirements.txt
$env:LOKY_MAX_CPU_COUNT = '4'
python -m src.improvement.run_direction_c_learned_gate pilot
python -m src.improvement.run_direction_c_learned_gate development
python -m src.improvement.run_direction_c_learned_gate test
python -m src.improvement.render_direction_c_learned_gate --method learned_no_confidence
```

Use `--method learned_full` to render the confidence variant. Its default output is `results/figures/direction_c_learned_gate/with_confidence/`. Use `--output` with a fresh path to save a separate copy.

Run `python -m scripts.evaluate_frozen_learned_gate` to evaluate all six arms using the released weights and a test depth and confidence cache from the same inference run. A training run saves its full outputs and weights in `outputs/improvement/direction_c_learned_gate_v1`. [Preparation and evaluation commands](../../../README.md#4-train-and-evaluate-direction-c)
