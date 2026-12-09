# Fixed scale calibration and local RGB refinement

The archived Direction B experiment uses the CPU FP32 UniDepthV2 ViT-S baseline. A 60-image development subset selects scale 0.94 by mean image-level AbsRel. The fixed-scale test uses 654 official test images. The combination compares raw, scale only, local RGB only, and scale followed by local RGB, using the recorded 240-image and 30-image development cohorts. Only the raw prediction and RGB guide are used to generate adjusted depth maps. The published full-image and boundary scores are linked below.

[Scale selection](../results/tables/part3_smith/nyu_dev_60x60_v1/tune_grid.csv) · [Official test summary](../results/tables/part3_smith/nyu_test654_fixed094_v1/summary.json) · [Four-arm results](../results/tables/part3_smith/nyu_dev_scale_direction_c_v1/by_cohort.csv) · [Combined protocol](../results/tables/part3_smith/nyu_dev_scale_direction_c_v1/frozen_config.json)

## Verify the published tables

```powershell
python -m scripts.verify_part3_smith_snapshot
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
python -m scripts.replay_scale_calibration combination --predictions outputs/cpu/nyu_development/predictions --output outputs/cpu/scale_with_local_rgb.csv
```

The portable scoring commands use the published split lists and original float precision for the four arms. The test replay uses the frozen scale from the repository. The fit replay reports the result on the 60 development images without changing the test configuration. Use the published tables for exact reported numbers if fresh inference differs across platforms. The receipt-based runners use [`run_scale_calibration.py`](../src/improvement/run_scale_calibration.py) and [`run_scene_holdout.py`](../src/improvement/run_scene_holdout.py). To verify historical source hashes with `scripts.verify_smith_fixed_nyu`, pass `--source-root` pointing to the original scoring checkout. See [the source experiment record](https://github.com/TajonW/CV-monocular-depth-project/blob/786a638c3d3bf684607a4cc8013d2acc7a67faff/docs/part3_smith_results.md) for the corresponding cache commands.
