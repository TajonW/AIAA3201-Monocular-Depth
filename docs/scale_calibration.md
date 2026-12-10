# Fixed scale calibration and learned RGB refinement

The archived Direction B experiment uses the CPU FP32 UniDepthV2 ViT-S baseline. A 60-image development subset selects scale 0.94 by mean image-level AbsRel. The fixed-scale test uses 654 official test images. The combination compares raw depth, scale calibration, the frozen no-confidence learned RGB selector, and scale followed by that selector. It uses the same 240-image and 30-image CPU FP32 development cohorts. Both learned arms use the [released checkpoint](../models/learned_gate/learned_no_confidence.joblib) with 50% of the full local RGB update budget. The scaled arm recomputes its candidates and features after scaling.

[Scale selection](../results/tables/part3_scale_calibration/nyu_dev_60x60_v1/tune_grid.csv) · [Official test summary](../results/tables/part3_scale_calibration/nyu_test654_fixed094_v1/summary.json) · [Four-arm results](../results/tables/part3_scale_calibration/nyu_dev_scale_direction_c_v1/by_cohort.csv) · [Combined protocol](../results/tables/part3_scale_calibration/nyu_dev_scale_direction_c_v1/frozen_config.json)

## Combined development results

| Cohort | Boundary AbsRel B | Boundary AbsRel B + learned C | Paired change | Selector training overlap |
| --- | ---: | ---: | ---: | ---: |
| 240 images | 0.148509 | 0.146329 | −0.002180 | 153 images |
| 30 images | 0.163027 | 0.159518 | −0.003509 | 28 images |

The full cohorts support paired development comparisons. On the 87 images in the 240-image cohort outside selector training, the paired boundary AbsRel drops by 0.002256 from scale alone. The 30-image cohort contains two images outside selector training. The image-disjoint subset may still share capture scenes with training. [Overlap by image](../results/tables/part3_scale_calibration/nyu_dev_scale_direction_c_v1/overlap_by_image.csv) · [Subset and run summary](../results/tables/part3_scale_calibration/nyu_dev_scale_direction_c_v1/summary.json)

The boundary interaction, computed as (D − B) − (C − A), is +0.001652 and +0.001547 in the two cohorts. The selector still lowers boundary error after calibration, with a smaller gain than it has at the original scale. [Paired table](../results/tables/part3_scale_calibration/nyu_dev_scale_direction_c_v1/paired.csv)

## Verify the published tables

```powershell
python -m scripts.verify_part3_scale_snapshot
```

This recomputes the selection and evaluation summaries from the published evidence. It also checks paired sample counts, uncertainty intervals, the cohort assignments and the Direction C result tables.

## Run from raw inputs

Prepare NYU and the official weights as described in the [root README](../README.md). Use a separate Python 3.10 environment for the archived CPU setup. CPU inference uses four threads, PyTorch 2.6.0 CPU wheels and the pinned, clean UniDepth Git checkout. The included single-file evaluator is the team CPU implementation from [commit `de49b61`](https://github.com/TajonW/CV-monocular-depth-project/blob/de49b614253276a092c5df9c45eaba5a86f1f2d8/src/metric/evaluate_nyu.py).

```powershell
py -3.10 -m venv .venv-cpu
.\.venv-cpu\Scripts\Activate.ps1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m scripts.install_dependencies cpu-calibration
git clone https://github.com/lpiccinelli-eth/UniDepth.git external/UniDepth
git -C external/UniDepth checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6

python -m scripts.generate_cpu_nyu_predictions --split dev --model-repo external/UniDepth --checkpoint checkpoints/unidepth-v2-vits14 --output outputs/cpu/nyu_development
python -m scripts.generate_cpu_nyu_predictions --split test --model-repo external/UniDepth --checkpoint checkpoints/unidepth-v2-vits14 --output outputs/cpu/nyu_test

python -m scripts.replay_scale_calibration fit --predictions outputs/cpu/nyu_development/predictions --output outputs/cpu/tune_grid.csv
python -m scripts.replay_scale_calibration test --predictions outputs/cpu/nyu_test/predictions --output outputs/cpu/fixed_scale_test.csv
# Run the combination with a Python environment that supports the released selector.
# Install the default learned-refinement dependencies (including scikit-learn 1.8.0).
python -m scripts.replay_scale_calibration combination --predictions outputs/cpu/nyu_development/predictions --output outputs/cpu/scale_with_learned_rgb.csv
```

The fit and test commands use the Python 3.10 CPU environment above. Run the combination from the learned-refinement environment in the main README with the same cached CPU predictions. The portable scoring commands use the published split lists and the documented float precision for the four arms. The test replay uses the frozen scale from the repository. The fit replay reports the result on the 60 development images without changing the test configuration. Use the published tables for exact reported numbers if fresh inference differs across platforms. The receipt-based runners use [`run_scale_calibration.py`](../src/improvement/run_scale_calibration.py) and [`run_scene_holdout.py`](../src/improvement/run_scene_holdout.py). To verify historical source hashes with `scripts.verify_fixed_scale_nyu`, pass `--source-root` pointing to the original scoring checkout. See [the source experiment record](https://github.com/TajonW/CV-monocular-depth-project/commit/786a638c3d3bf684607a4cc8013d2acc7a67faff) for the corresponding cache commands.

To reconstruct and independently verify the archived fusion tables, point `--cache-root` at the existing directory containing the calibration runs and `--old-clone` at the NYU data checkout. The cache directory can contain the original run folders in place. The published manifest uses neutral paths under `outputs/scale_calibration/`.

~~~powershell
$cacheRoot = 'path/to/calibration-runs'
$nyuRoot = 'path/to/nyu-data-checkout'
python -m scripts.run_scale_direction_c --previous results/tables/part3_scale_calibration/nyu_dev_optimization_v1 --cache-root $cacheRoot --old-clone $nyuRoot --output outputs/frozen_gate_replay
python -m scripts.verify_scale_direction_c --run outputs/frozen_gate_replay --previous results/tables/part3_scale_calibration/nyu_dev_optimization_v1 --cache-root $cacheRoot --old-clone $nyuRoot
~~~

## Reproduce the application

The [NYU #435 background-blur figure](../results/figures/direction_c/background_blur_scale_calibrated_refinement_nyu_0435.png) uses a single cached CPU FP32 test prediction and the matching NYU RGB. The two panels compare raw depth with the same depth scaled by 0.94 and refined by the released seven-feature RGB selector at the 50% update budget. The zero-based focus pixel is (342, 341), with an 11×11 median patch. Both renderings use a 0.12 m blur delay, a 0.75 m blend ramp, and a Gaussian sigma of 6 px. This illustration does not score any test images.

Use the learned-refinement environment and point the renderer at an existing CPU test run. The command reads only `predictions/nyu_0434.npy` for this figure.

```powershell
python -m scripts.render_scale_calibrated_blur --data-dir data/nyu --prediction-run outputs/cpu/nyu_test --output outputs/application/background_blur_nyu_0435.png
```

For the published pixel values, use the original prediction whose SHA-256 is recorded for MATLAB ID 435 in the [test cache manifest](../results/tables/part3_scale_calibration/nyu_test654_fixed094_v1/prediction_manifest.csv). The renderer reports a cache hash mismatch if fresh CPU inference changes the input. The published PNG embeds the input and selector hashes, focus distances, and blur settings.
