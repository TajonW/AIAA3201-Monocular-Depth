# Evaluation protocol

## Middlebury stereo

Use the 15 rectified `trainingQ` pairs and each scene's quarter-resolution calibration. Divide OpenCV's fixed-point disparity by 16. Convert valid disparity to meters using `f_px × baseline_mm / (d_px + doffs_px) / 1000`. Compare to finite positive reference disparity, reporting disparity MAE over common valid pixels and the fraction of reference-valid pixels with a valid prediction. The main baseline uses `MODE_SGBM` with a block size of five. The optional left–right check uses a one-pixel consistency threshold.

## NYU metric depth

Use the official 795/654 image split and filled depth maps. Convert MATLAB IDs to zero-based Python indices. RGB-only inference produces 480×640 floating-point metric depth. Use crop `[45:471, 41:601]` and finite ground truth strictly within 0.001–10 m. Clip predictions to 0.001–10 m for metrics. Compute AbsRel, RMSE and δ1 per image, then average images equally. The baseline uses the pretrained metric scale. Direction B estimates one multiplier using development images and freezes it before test evaluation.

Direction C derives candidate update locations from the input prediction. A separate ground-truth boundary band defines where to score boundary AbsRel. For the matched-budget comparison, each strategy uses 50% of the full local update's L1 magnitude within the common crop. The evidence records boundary and off-boundary scores, full-image errors, new texture jumps and CPU postprocessing time. See [learned selection results](../results/tables/direction_c_learned_gate/README.md).

## Video depth

Compare the same 70 frames at 24 FPS. Use fixed whole-clip normalization for each model and a shared colormap. The vehicle analysis follows eight RGB features in frames 6–17 with a forward–backward tracking check. Each reported value is the median of the maximum absolute adjacent-frame change across those tracks. The metric is dimensionless and includes effects from real motion. The frame 56 crop illustrates a remaining fine-structure limitation.

## Learned selection and segmentation

The semantic and instance proposal experiments compare learned and uniform updates at 50% of each route's full L1 update budget. The RGB boundary-distance ablation shares the original RGB candidate and its 50% budget. The four fusion arms share 50% of the full RGB update budget per image, measured inside the NYU crop. Fusion selects the proposal with the highest predicted AbsRel gain per pixel and falls back to RGB if the selected proposals cannot supply the budget.

The same-class instance boundary metric intersects the ground-truth depth boundary band with pixels no more than three pixels from a OneFormer contour between different instances of the same semantic class. The published metric averages image-level AbsRel over the 251 official test images with qualifying pixels. Models and parameters are selected on development images before the official 654-image test. The published comparisons use a paired bootstrap over images.

## Input provenance

| File or source | SHA-256 or pinned revision |
| --- | --- |
| `davis_rollercoaster.mp4` | `7268cbecd9806a1e90a416de50dc02e50b4ae01428d5971837cf679dd0c87cb8` |
| `depth_anything_v2_vits.pth` | `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378` |
| `video_depth_anything_vits.pth` | `13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609` |
| `splits.mat` | `6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee` |
| UniDepth source | `8d8cfe4c7ee15297099983607febf0d4f32eb3d6` |
| UniDepthV2 ViT-S weights | `038c238f06c87b6c2f5b3749fd51fbf442b1f218` |
| OneFormer Swin-Tiny on ADE20K | `05f2812b1eccf9909b3897777450f8d68148cafc` |

The [NYU CUDA manifest](../results/tables/metric/nyu_test654_manifest.json) records the processed data, software, preprocessing and hardware. The [calibration notes](scale_calibration.md) identify the separate CPU baseline. The curated source was assembled from the team's [integration commit](https://github.com/TajonW/CV-monocular-depth-project/tree/786a638c3d3bf684607a4cc8013d2acc7a67faff) and its local follow-up analyses.

Published historical manifests omit local Python and FFmpeg executable locations. Checksums for original run manifests refer to their original bytes under the outputs directory. The published records retain the software versions and the recorded input and output hashes.
