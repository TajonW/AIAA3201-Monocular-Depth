# Vehicle Ghosting Diagnostic: Residual Predictions in Newly Revealed Sky

## Findings

The diagnostic uses the existing predictions for two source intervals, frames 6–17 and 28–44. In the main setting, VDA had a lower residual in newly revealed sky in the first interval and a slightly higher residual in the second. The direction in the first interval also reversed with a one-frame lookback and a 1 px mask erosion. The results therefore give a mixed picture of vehicle ghosting.

This RGB-based diagnostic examines residuals at earlier vehicle positions more directly than tracking points on the vehicle. Residuals can arise from temporal ghosting, spatial spillover, or blurred edges.

## Motivation for the diagnostic

Video Depth Anything discusses the constant-distance assumption of optical-flow-based warping error and uses geometry-dependent temporal alignment error (TAE) to measure reprojection consistency. The example clip has no provided depth ground truth, camera intrinsics, or camera poses. [Video Depth Anything](https://arxiv.org/html/2501.12375v1)

Koch et al. evaluate depth boundaries by accuracy and completeness. Such metrics can identify contour displacement when annotated depth boundaries are available. We use a local diagnostic based on RGB-defined newly revealed sky for this unannotated clip. [Evaluation of monocular depth estimation methods](https://arxiv.org/abs/1805.01328)

## RGB region definitions

Frame indices are zero-based and the clip runs at 24 FPS. The fixed vehicle regions for the two intervals are `[110,65,330,165]` and `[130,55,330,205]` in 640×360 panel coordinates.

1. Extract blue sky and green seat or vehicle support using fixed HSV thresholds. Dilate the green region by 5 px, then intersect it with pixels outside the sky mask to obtain an RGB proxy for foreground support near the vehicle.
2. In the main setting, look back three frames (0.125 s) and select pixels that were foreground then and are sky now. Erode both masks by 1 px to reduce mixed-color and antialiased pixels. Retain only pixels within 15 px of the current foreground.
3. Use continuously visible sky in the current and lookback frames as the control region. Match its distance to the current foreground to that of the newly revealed sky using 1 px bins. Both models use the same masks. Bins with insufficient control support are omitted.
4. Keep frames with at least 10 matched newly revealed sky pixels. Selection uses only RGB and pixel counts. In the main setting the first interval contributes 9 target frames (9–17) and the second contributes 13 (31–39 and 41–44). Frame 40 has insufficient support. Early frames in each interval provide history for the comparison.

Magenta marks newly revealed sky, blue marks the continuously visible sky control, and amber marks foreground support. Some locations recur across frames, so the pixel counts include correlated observations. [Mask audit](../results/figures/video_analysis/vehicle_ghosting_rgb_v1_masks.png)

## Scoring

DA V2 depth maps are linearly resampled to 640×360. Each model uses its original fixed whole-clip normalization. At each target frame, let `b` be the median normalized output in sky away from the vehicle and `f` the median on green vehicle support. For a pixel `p` with whole-clip normalized value `u(p)`, the residual is

```text
r(p) = max((u(p) - b) / (f - b), 0)
```

Frames with `f - b <= 0.05` are excluded for that model to avoid scoring near-constant outputs. The denominator measures local contrast on the current frame and is computed separately for each model.

- **Newly revealed residual** is the mean of `r` over the newly revealed sky.
- **Control residual** is the distance-matched weighted mean of `r` over continuously visible sky.
- **Excess residual** is the newly revealed residual minus the control residual. Values near zero indicate little excess residual. A negative value means the newly revealed sky scored lower than its control.
- **High-residual pixel fraction** is the fraction of pixels with `r > 0.25`. We also evaluated thresholds of 0.50 and 0.75. The 0.25 threshold denotes one quarter of the current vehicle-to-sky contrast.

All statistics are computed per valid frame and averaged with equal weight across frames. The experiment reports descriptive comparisons and threshold sensitivity.

## Main results: Three-frame lookback and 1 px erosion

| Interval | Model | Newly revealed residual | Control residual | Excess residual | High-residual pixels (threshold 0.25) |
|---|---|---:|---:|---:|---:|
| 6–17 | DA V2-Small | 0.02018 | 0.00999 | 0.01019 | 3.19% |
| 6–17 | VDA-Small | 0.01108 | 0.00862 | 0.00246 | 1.18% |
| 28–44 | DA V2-Small | 0.03893 | 0.00187 | 0.03707 | 5.56% |
| 28–44 | VDA-Small | 0.04605 | 0.00074 | 0.04531 | 6.26% |

The two intervals contain 839 and 2,067 region pixels counted across frames. VDA had a lower excess residual in the first interval and a slightly higher one in the second. A residual peak near frame 38 is visible in the second interval, but its cause is ambiguous.

## Sensitivity and checks

The table reports equal-frame averages of excess residual for one-, three-, and five-frame lookbacks with 0 or 1 px of mask erosion.

| Interval | Erosion (px) | Lookback (frames) | DA V2-Small | VDA-Small |
|---|---:|---:|---:|---:|
| 6–17 | 0 | 1 | 0.07593 | 0.05850 |
| 6–17 | 0 | 3 | 0.03057 | 0.01386 |
| 6–17 | 0 | 5 | 0.01915 | 0.00427 |
| 6–17 | 1 | 1 | 0.02575 | 0.03633 |
| 6–17 | 1 | 3 | 0.01019 | 0.00246 |
| 6–17 | 1 | 5 | 0.00018 | -0.00408 |
| 28–44 | 0 | 1 | 0.11811 | 0.13078 |
| 28–44 | 0 | 3 | 0.14553 | 0.15926 |
| 28–44 | 0 | 5 | 0.10499 | 0.12016 |
| 28–44 | 1 | 1 | 0.06846 | 0.08416 |
| 28–44 | 1 | 3 | 0.03707 | 0.04531 |
| 28–44 | 1 | 5 | 0.01374 | 0.01861 |

The ordering in frames 6–17 depends on the settings. In the main setting with a high-residual threshold of 0.75, the fraction was 0.37% for DA V2 and 0.52% for VDA. Counts of valid pixels and frames vary across settings and are recorded in the summary. [Diagnostic summary](../results/tables/video_analysis/vehicle_ghosting_rgb_v1_summary.json)

For the 22 retained frames, a synthetic check used an ideal binary foreground map derived from RGB. The clean maps produced zero excess residual in newly revealed sky. Mixing in 50% of the earlier foreground produced 0.5 in every frame. The check confirms that the diagnostic responds to the injected residual. All summaries were independently recomputed from the published per-frame CSV, and the main setting was verified against the saved masks, weights, and residual arrays. The run also verified the input hashes and 18 existing vehicle result files.

## Interpretation

VDA showed smaller residuals in some newly revealed regions, with results varying by interval and setting. Smoother point tracks on the vehicle can coexist with motion-boundary artifacts. The RGB masks, edge blur, prediction resolution, background reference, local contrast, and camera motion can all affect the diagnostic. Distance matching controls the distance to the foreground edge, while edge orientation and scene structure can still differ. More clips, annotated contours or depth, and a temporal control for spatial spillover would support a stronger assessment of ghosting.

## Files and reproduction

- [Residual curves](../results/figures/video_analysis/vehicle_ghosting_rgb_v1.png)
- [All retained masks](../results/figures/video_analysis/vehicle_ghosting_rgb_v1_masks.png)
- [Example frames](../results/figures/video_analysis/vehicle_ghosting_rgb_v1_examples.png), showing frames 9 and 17 from the first interval and frame 38 from the second
- [Per-frame CSV](../results/tables/video_analysis/vehicle_ghosting_rgb_v1_frames.csv), [summary](../results/tables/video_analysis/vehicle_ghosting_rgb_v1_summary.json), and [input settings](../results/tables/video_analysis/vehicle_ghosting_rgb_v1_manifest.json)

The original diagnostic arrays are in `outputs/analysis/vehicle_ghosting_rgb_v1/diagnostic_arrays.npz`. With the RGB clip and floating-point depth predictions available, use a fresh run name to generate the curves, the full mask audit, and the diagnostic data. The example panel above is a separate illustration.

```powershell
python -m scripts.analyze_vehicle_ghosting --run-name vehicle_ghosting_rgb_repro
```
