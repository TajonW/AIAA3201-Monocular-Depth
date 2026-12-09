# Tracking Vehicle Features in Frames 6–17

This analysis covers a second interval in the original video and uses the existing floating-point depth predictions. The earlier visual analysis of frames 28–44 and tracking analysis of frames 28–35 remain separate observations.

## Interval and method

- Frames 6–17 refer to zero-based source indices. The 12-frame interval spans 0.250–0.708 s at 24 FPS.
- The initial polygon was drawn from the RGB positions of the car, riders, and seats in frame 6. Predicted depth differences were excluded from point selection.
- The analysis reused the earlier tracking settings, including at most 24 candidate corners, the Lucas–Kanade parameters, a forward–backward error below 1 px, a local grayscale error below 20, and a green appearance support fraction of at least 0.1 in a 9×9 neighborhood. A candidate that failed any check was discarded for the rest of the interval.
- Eight of the 24 candidates passed every check over all 12 frames. All eight were included in the analysis and plots. The points lie on or near the car, seats, and nearby small structures. These RGB checks indicate tracking reliability and provide no semantic labels or ground-truth correspondences.
- DA V2 depth was linearly resampled to 640×360, the native size of the VDA predictions. Outputs were normalized using each model's fixed whole-clip range, and both models were sampled by bilinear interpolation at the same subpixel RGB track coordinates. This analysis uses the original display ranges.

## Results

Each statistic was computed per track, then summarized by the median across all eight tracks.

| Statistic | DA V2-Small | VDA-Small | Tracks with a smaller VDA value |
|---|---:|---:|---:|
| Median absolute adjacent-frame change | 0.01649 | 0.00347 | 8/8 |
| Mean absolute adjacent-frame change | 0.01871 | 0.00379 | 8/8 |
| Maximum minus minimum over the full track | 0.07003 | 0.03226 | 8/8 |

Across the retained tracks, the largest forward–backward error across any single step was 0.1693 px. The median was 0.0047 px after excluding initialization. These values characterize the RGB tracking check.

In this interval, VDA had smaller local adjacent-frame changes and smaller full-track ranges. Its curves also appeared more gradual. The nearby points are highly correlated, so the eight tracks describe a single local region. The result was more consistent than the earlier mixed findings in frames 28–35. The two intervals have different tracks, motion, and occlusions.

## Interpretation

The values are dimensionless fractions of each model's whole-clip range. Physical motion and changes in camera-to-object distance, tracking errors, and differences in model output resolution can all change these values. Without video depth ground truth, this comparison cannot isolate flicker or establish metric accuracy.

The point tracks also leave questions about contours, ghosting, and duplicate vehicle structures open. Assess rider and seat details using the local RGB and depth views. [Contact sheet and all eight tracks](../results/figures/video_analysis/vehicle_track_06_17.png)

## Files and reproduction

- [Summary](../results/tables/video_analysis/vehicle_track_06_17_summary.json)
- [Per-track statistics](../results/tables/video_analysis/vehicle_track_06_17_per_track_metrics.csv)
- [RGB coordinates and normalized samples](../results/tables/video_analysis/vehicle_track_06_17_samples.csv)
- [Tracking audit for every candidate](../results/tables/video_analysis/vehicle_track_06_17_rgb_tracking_audit.csv)
- [Input hashes and parameters](../results/tables/video_analysis/vehicle_track_06_17_manifest.json)

The original full run is under `outputs/analysis/vehicle_track_06_17/`. Run the following command with the source RGB clip and existing floating-point predictions available. Use a new run name for each replay.

```powershell
python -m scripts.analyze_vehicle_tracks_06_17 --run-name vehicle_track_06_17_repro
```
