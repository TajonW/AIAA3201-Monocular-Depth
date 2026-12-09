# Measured efficiency

| Stage | Hardware and precision | Input | Measured time | Peak GPU allocated |
| --- | --- | --- | --- | --- |
| StereoSGBM | Intel Core i9-14900HX, one OpenCV CPU thread | Native Middlebury Q stereo pairs, variable size | 38.25 ms/pair | CPU only |
| DA V2-Small | RTX 4070 Laptop GPU, FP32 | 518×924 per frame, H×W | 79.03 ms/frame | 413.57 MiB |
| VDA-Small | RTX 4070 Laptop GPU, FP16 autocast | 32-frame windows at 518×924 | 790.09 ms per real frame, amortized | 8014.22 MiB |
| UniDepthV2 ViT-S | RTX 4070 Laptop GPU, FP16 autocast with FP32 weights | 490×644 per image, H×W | 25.84 ms/image | 484.96 MiB |
| Direction C comparison | CPU postprocessing, float32 depth input | 480×640 per image | 69.91 ms/image for full RGB guidance, 227.47 ms/image for learned selection without confidence, 232.24 ms/image with confidence | CPU postprocessing only |

The stereo measurement times the matcher. DA V2 and UniDepthV2 measurements include their inference pipeline and output processing. VDA's clip-amortized measurement includes overlapping-window inference, resampling and alignment. The learned-selection times exclude the UniDepthV2 inference stage. PyTorch peak allocated memory is used for the GPU rows. The source summaries record the timing scope and warm-up policy for each run.

[Stereo timing](../results/tables/stereo/summary.json) · [Stereo hardware](../results/tables/stereo/baseline_manifest.json) · [DA V2 timing and memory](../results/tables/framewise/rollercoaster_70_summary.json) · [VDA timing and memory](../results/tables/video/rollercoaster_70_518_summary.json) · [UniDepthV2 timing and memory](../results/tables/metric/nyu_test654_summary.json) · [Refinement timings](../results/tables/direction_c_learned_gate/test_comparison.csv)
