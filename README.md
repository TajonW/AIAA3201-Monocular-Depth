# Monocular Metric Depth Estimation and Video Consistency

[Project page and demos](https://tajonw.github.io/AIAA3201-Monocular-Depth/)

AIAA 3201 Computer Vision team project

We establish stereo, single-image metric-depth, and relative video-depth baselines. The main experiment learns where to apply local RGB-guided depth updates. A supplementary experiment calibrates the global metric scale and measures its interaction with the released learned RGB selector.

## Results at a glance

| Experiment | Evaluation | Result |
| --- | --- | --- |
| StereoSGBM (`MODE_SGBM`) | 15 Middlebury `trainingQ` pairs | 2.033 px disparity MAE, 75.86% valid coverage |
| UniDepthV2 ViT-S | 654 NYU test images, CUDA baseline | AbsRel 0.11455, RMSE 0.39889 m, δ1 89.22% |
| DA V2-Small vs. VDA-Small | Same 70 source frames, 8 RGB tracks over frames 6–17 | Median maximum adjacent-frame change 0.04142 vs. 0.00800 in model-normalized units |
| Learned selection | 654 NYU test images, same L1 update budget as the uniform control | Boundary AbsRel 0.169296 → 0.166498 |
| Fixed scale 0.94 | 654 NYU test images, separate CPU FP32 baseline | AbsRel 0.114609 → 0.101601 |
| Scale calibration with the frozen learned RGB selector | NYU development cohorts of 240 and 30 images, with selector training overlap | Boundary AbsRel after scale calibration decreased from 0.148509 to 0.146329 and from 0.163027 to 0.159518, respectively |

[Stereo results](results/tables/stereo/summary.json) · [NYU results](results/tables/metric/nyu_test654_summary.json) · [Learned refinement](results/tables/direction_c_learned_gate/README.md) · [Scale experiments](docs/scale_calibration.md)

Experiment implementations live in `src/`, with reproducible entry points in `scripts/` and fixed settings in `configs/`. The reference tables, figures and video live in `results/`. The packaged selectors and their frozen configurations live in `models/`.

## 1. Install the dependencies

Commands are run from the repository root. The stereo and CUDA experiments used Python 3.11. The recorded CUDA setup used PyTorch 2.7.1, torchvision 0.22.1, CUDA 12.6 wheels, and an RTX 4070 Laptop GPU. Choose the [PyTorch wheel build](https://pytorch.org/get-started/previous-versions/#v271) appropriate for your driver. Use a separate environment for the archived CPU FP32 calibration replay.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) is the single dependency list. Its default installation covers the CUDA baselines and learned refinement. Run `python -m scripts.install_dependencies stereo` for the stereo-only subset. The installer also reads the separate OneFormer and CPU calibration profiles from the same file. For plots and CSV verification without model inference, NumPy, SciPy, OpenCV, matplotlib, h5py and PyYAML are sufficient. [CPU environment and commands](docs/scale_calibration.md)

## 2. Prepare the data and checkpoints

| Input | Obtain it and place it here |
| --- | --- |
| Middlebury | Put [quarter-resolution images](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip) and [ground truth](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip) under `data/downloads/`. Run `python -m scripts.prepare_middlebury` to populate `data/middlebury/MiddEval3/trainingQ/`. |
| NYU Depth V2 | Place the [labeled dataset](https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat) at `data/nyu/nyu_depth_v2_labeled.mat`. Run `python -m scripts.prepare_unidepth` to obtain the official split, pinned UniDepth source and weights. |
| Roller-coaster video | Copy `assets/example_videos/davis_rollercoaster.mp4` from the pinned Video Depth Anything checkout to `data/videos/davis_rollercoaster.mp4`. |
| DA V2-Small | Download the [official checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth?download=true) to `checkpoints/depth_anything_v2_vits.pth`. |
| VDA-Small | Download the [official relative-depth checkpoint](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth?download=true) to `checkpoints/video_depth_anything_vits.pth`. |
| UniDepthV2 ViT-S | The preparation command stores the [official model](https://huggingface.co/lpiccinelli/unidepth-v2-vits14/tree/038c238f06c87b6c2f5b3749fd51fbf442b1f218) at `checkpoints/unidepth-v2-vits14/`. |
| OneFormer Swin-Tiny | Install the isolated dependencies below and run `python -m scripts.prepare_oneformer`. The script stores the [official ADE20K weights](https://huggingface.co/shi-labs/oneformer_ade20k_swin_tiny/tree/05f2812b1eccf9909b3897777450f8d68148cafc), tokenizer and class metadata in `checkpoints/oneformer_ade20k_swin_tiny/`. |
| Original learned selectors | Two trained `.joblib` files are included in `models/learned_gate/`. The [frozen configuration](models/learned_gate/frozen_config.json) records the versions and SHA-256 hashes. |

```powershell
git clone https://github.com/DepthAnything/Depth-Anything-V2.git external/Depth-Anything-V2
git -C external/Depth-Anything-V2 checkout a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
git clone https://github.com/DepthAnything/Video-Depth-Anything.git external/Video-Depth-Anything
git -C external/Video-Depth-Anything checkout 4f5ae23172ba60fd7bc11ef671cca678842c7072
New-Item -ItemType Directory -Force data/videos | Out-Null
Copy-Item external/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 data/videos/

python -m scripts.install_dependencies oneformer
python -m scripts.prepare_oneformer
```

Recorded SHA-256 values for the two relative-depth checkpoints and the video are in [input provenance](docs/evaluation_protocol.md#input-provenance). Dataset files, upstream model checkouts, downloaded large checkpoints and generated prediction caches use local directories.

## 3. Reproduce the baselines

Run full inference in a working checkout. Several archived runners publish figure or summary copies into `results/`. The commands below use the canonical run names consumed by later stages.

```powershell
python -m src.stereo.run_stereo --run-name baseline
python -m src.stereo.evaluate_stereo --run-dir outputs/stereo/baseline
python -m src.stereo.diagnose_left_right --run-dir outputs/stereo/baseline

python -m src.monocular.run_framewise --run-name rollercoaster_70 --max-frames 70
python -m src.video.run_video --run-name rollercoaster_70_518 --max-frames 70 --input-size 518
python -m src.video.compare_models
python -m scripts.analyze_vehicle_tracks_06_17 --run-name vehicle_track_06_17_repro
python -m scripts.plot_vehicle_adjacent_jumps --samples outputs/analysis/vehicle_track_06_17_repro/samples.csv

python -m src.metric.evaluate_nyu --run-name nyu_test654 --max-images 654
python -m scripts.verify_nyu_run --run-dir outputs/metric/nyu_test654
```

The VDA run at input size 518 reached approximately 8 GiB peak allocated GPU memory. A smaller input produces a separate run. The video comparison uses one fixed full-clip display range per model. Without video depth ground truth, track changes describe local relative-output stability. [Vehicle track protocol](docs/video_vehicle_case_06_17_analysis.md) · [Background-residual diagnostic](docs/video_vehicle_ghosting_analysis.md)

Run `python -m scripts.render_report_baseline_crops` to recreate the Piano/PianoL and annotated frame-56 crops in `outputs/report_crops/`. The default frame-56 source is the included contact sheet. To use a regenerated contact sheet, run `python -m scripts.analyze_video` after video comparison and pass `--junction-sheet outputs/analysis/video_qualitative/junction_54_59.png`. Run `python -m scripts.analyze_vehicle_ghosting --run-name vehicle_ghosting_repro` for the optional background-residual diagnostic. [Recorded timing, precision, input size and memory](docs/efficiency.md)

## 4. Train and evaluate Direction C

Use the 654-image UniDepthV2 cache generated above. Development and test commands use the official NYU split. Local refinement selects candidate regions from predicted depth. The learning target uses development ground truth to measure whether a candidate update reduces AbsRel.

```powershell
python -m src.improvement.cache_direction_c --cache outputs/improvement/direction_c_dev795_v1
python -m src.improvement.run_direction_c development --run-name direction_c_nyu_v1 --dev-cache outputs/improvement/direction_c_dev795_v1
python -m src.improvement.run_direction_c test --run-name direction_c_nyu_v1

python -m src.improvement.cache_oneformer pilot
python -m src.improvement.run_direction_c_seg pilot
python -m src.improvement.cache_oneformer development
python -m src.improvement.run_direction_c_seg development
python -m src.improvement.cache_oneformer test
python -m src.improvement.run_direction_c_seg test
python -m src.improvement.run_direction_c_hybrid pilot
python -m src.improvement.run_direction_c_hybrid development
python -m src.improvement.run_direction_c_hybrid test

python -m src.improvement.cache_direction_c_uncertainty pilot
python -m src.improvement.cache_direction_c_uncertainty development
python -m src.improvement.cache_direction_c_uncertainty test
$env:LOKY_MAX_CPU_COUNT = '4'
python -m src.improvement.run_direction_c_learned_gate pilot
python -m src.improvement.run_direction_c_learned_gate development
```

The learned experiment tunes on an image-disjoint development split, fits the selected regressor on 600 development images, and evaluates on 195 development-validation and 654 official test images. It compares absolute metric-depth updates at 50% of the full local RGB update budget. Use the commands below to evaluate the released weights or a newly trained selector against the baseline and matched-budget controls. Test depth and confidence must come from the same inference setup. The separate archival command `python -m src.improvement.run_direction_c_learned_gate test` additionally checks against the original per-image result rows.

```powershell
# Score the weights included in models/learned_gate/.
python -m scripts.evaluate_frozen_learned_gate

# Score the weights produced by the development command above.
python -m scripts.evaluate_frozen_learned_gate --model-package outputs/improvement/direction_c_learned_gate_v1 --local-config outputs/improvement/direction_c_nyu_v1/frozen_config.json --output outputs/improvement/new_gate_evaluation
```

The released weights can also be applied to one freshly generated prediction.

```powershell
python -m scripts.apply_learned_gate --rgb path/to/aligned_rgb.png --depth path/to/raw_depth.npy --output outputs/refined.npy
```

Use a 640×480 RGB image aligned with a finite, 480×640 float32 array in meters. The default uses `learned_no_confidence.joblib`. Add `--confidence path/to/confidence.npy` to use the second selector and aligned UniDepthV2 confidence map. The entry point verifies the selected model's checksum and scikit-learn version.

[Local refinement table](results/tables/direction_c/test_comparison.csv) · [Semantic and instance table](results/tables/direction_c_seg/test_comparison.csv) · [RGB plus instance](results/tables/direction_c_hybrid/test_comparison.csv) · [Learned selection table](results/tables/direction_c_learned_gate/test_comparison.csv)

### Learn from segmentation proposals and compare fusion

Run the UniDepthV2 and local RGB preparation above, then generate the OneFormer development and test caches. The boundary-distance ablation also uses the confidence caches in the preceding commands because its RGB preparation shares the original selector implementation. The released weights are in `models/learned_seg_proposals/` and `models/learned_seg_boundary_features/`. See the [proposal model configuration](models/learned_seg_proposals/frozen_config.json) and the [boundary-distance model configuration](models/learned_seg_boundary_features/frozen_config.json) for the settings and weight hashes. Fusion reuses the RGB and segmentation proposal weights.

```powershell
# Evaluate the released weights and compare the four fusion arms.
python -m src.improvement.run_direction_c_learned_seg_proposals test --output outputs/improvement/seg_proposals_release_test
python -m src.improvement.run_direction_c_learned_seg_features test --output outputs/improvement/seg_features_release_test
python -m src.improvement.run_direction_c_proposal_fusion --output outputs/improvement/proposal_fusion_release_test

# Tune and fit on development images, then evaluate the newly fitted weights on the official test set.
python -m src.improvement.run_direction_c_learned_seg_proposals all --output outputs/improvement/seg_proposals_retrain
python -m src.improvement.run_direction_c_learned_seg_features all --output outputs/improvement/seg_features_retrain
python -m src.improvement.run_direction_c_proposal_fusion --proposal-package outputs/improvement/seg_proposals_retrain --output outputs/improvement/proposal_fusion_retrain

# Recreate the figures from the released weights and a completed evaluation.
python -m src.improvement.render_direction_c_learned_seg_proposals --run-dir outputs/improvement/seg_proposals_release_test
python -m src.improvement.render_direction_c_learned_seg_features --run-dir outputs/improvement/seg_features_release_test --validation-dir results/tables/direction_c_learned_seg_features
```

The `development` stage trains and validates without scoring official test images. Use `test --model-package <training directory>` to score an existing fit in a fresh output directory. The reported results use the released weights. Use `--verify-archive` when replaying the original caches and comparing the archived control scores.

[Matched-budget semantic and instance proposals](results/tables/direction_c_learned_seg_proposals/README.md) · [Four-arm fusion comparison](results/tables/direction_c_proposal_fusion/README.md) · [Boundary-distance features for RGB selection](results/tables/direction_c_learned_seg_features/README.md) · [Evaluation protocol](docs/evaluation_protocol.md)

## 5. Replay the scale experiments and the application

Direction B fits a fixed 0.94 multiplier on 60 NYU development images. The CPU FP32 test and the two combined development cohorts use the same prediction within each paired comparison. The combined experiment applies scale calibration followed by the released no-confidence learned RGB selector. The two development cohorts include 153 and 28 selector training images, respectively. The scale notes report the image-disjoint subset. [CPU inference, scale fit and evaluation commands](docs/scale_calibration.md)

```powershell
# Verify the published tables, splits and paired aggregates from the repository alone.
python -m scripts.verify_part3_scale_snapshot

# Render the application using NYU RGB and the cached CPU FP32 test prediction.
python -m scripts.render_scale_calibrated_blur
```

The application compares the original CPU FP32 UniDepthV2 prediction on NYU image 435 with the same prediction scaled by 0.94 and refined by the frozen learned RGB selector. Both renderings share the focus pixel and blur parameters. The focus distances are 1.36 m and 1.28 m, using the median depth around that pixel in the original and scaled maps. The difference panel shows the maximum absolute RGB channel change at each pixel. [Application inputs and replay](docs/scale_calibration.md#reproduce-the-application)

## Representative visuals

| Result | Evidence |
| --- | --- |
| Stereo geometry and illumination | [Disparity, depth and invalid areas](results/figures/stereo/Adirondack_overview.png) · [Piano and PianoL views](results/figures/stereo/piano_left_right_illumination_comparison.png) |
| NYU metric baseline | [RGB, ground truth, predicted metric depth and absolute error](results/figures/metric/nyu_test654_representative_0001.png) |
| Video depth and remaining artifacts | [Three-column MP4](results/videos/rollercoaster_70_rgb_da2_vda.mp4) · [Eight vehicle tracks](results/figures/video_analysis/vehicle_track_06_17_adjacent_jumps.png) · [Frame 56 thin support crop](results/figures/video_analysis/junction_frame_56_annotated.png) |
| Direction C | [Doorframe improvement](results/figures/direction_c/test_largest_improvement_125.png) · [Shelf failure](results/figures/direction_c/test_largest_regression_88.png) · [Learned RGB improvement](results/figures/direction_c_learned_gate/no_confidence/nyu_0435_improvement.png) · [Learned RGB regression](results/figures/direction_c_learned_gate/no_confidence/nyu_0297_regression.png) |
| Application | [Background blur with fixed scale and frozen learned RGB refinement](results/figures/direction_c/background_blur_scale_calibrated_refinement_nyu_0435.png) |

![Depth-aware background blur on NYU test image 435 from raw depth and from scale calibration followed by frozen learned RGB refinement](results/figures/direction_c/background_blur_scale_calibrated_refinement_nyu_0435.png)

## Checks and attribution

```powershell
python -m unittest discover -s tests -v
python -m scripts.plot_vehicle_adjacent_jumps
python -m scripts.verify_part3_scale_snapshot
```

[Evaluation protocol, source and input provenance](docs/evaluation_protocol.md) · [Middlebury](https://vision.middlebury.edu/stereo/) · [NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html) · [StereoSGBM](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html) · [Guided Image Filtering](https://people.csail.mit.edu/kaiming/eccv10/index.html) · [OneFormer](https://github.com/SHI-Labs/OneFormer)
