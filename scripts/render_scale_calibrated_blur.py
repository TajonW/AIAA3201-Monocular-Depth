"""Render the blur comparison from cached CPU FP32 NYU depth and the frozen RGB selector."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import h5py
import matplotlib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.replay_scale_calibration import EVIDENCE, prediction
from scripts.run_smith_scale_direction_c import learned, load_fusion_gate
from src.application.depth_blur import background_blur, focus_depth
from src.improvement.learned_gate import gradient
from src.improvement.run_direction_c import ROOT, grayscale, read_json
from src.metric.data import load_splits
from src.monocular.run_framewise import sha256


def read_inputs(data_dir, prediction_run, index):
    archive = EVIDENCE / "nyu_test654_fixed094_v1"
    contract = read_json(archive / "frozen_config.json")
    provenance = contract["inference_provenance"]
    run = read_json(prediction_run / "run.json")
    fields = ("model", "model_revision", "upstream_commit", "device", "precision", "raw_output")
    if (not run.get("completed") or run.get("split") != "test"
            or any(run.get(key) != provenance[key] for key in fields)
            or run.get("weight_sha256") != contract["assets"]["weights"]["sha256"]):
        raise ValueError("Expected a completed run of the pinned CPU FP32 UniDepthV2 test baseline.")

    splits_path = data_dir / "splits.mat"
    if sha256(splits_path) != contract["assets"]["splits"]["sha256"]:
        raise ValueError("The NYU split file differs from the published split.")
    _, test = load_splits(splits_path)
    if index not in test:
        raise ValueError("The illustration requires a MATLAB ID from the official NYU test split.")

    with (archive / "prediction_manifest.csv").open(newline="", encoding="utf-8") as stream:
        records = [row for row in csv.DictReader(stream) if int(row["matlab_id"]) == index + 1]
    relative = f"predictions/nyu_{index:04d}.npy"
    if len(records) != 1 or records[0]["prediction_file"] != relative:
        raise ValueError("The published cache manifest does not map this MATLAB ID to the expected file.")
    digest = sha256(prediction_run / relative)
    raw = prediction(prediction_run / "predictions", index)
    with h5py.File(data_dir / "nyu_depth_v2_labeled.mat", "r") as dataset:
        images = dataset["images"]
        if images.shape != (1449, 3, 640, 480) or images.dtype != np.uint8:
            raise ValueError("Unexpected NYU RGB orientation or dtype.")
        rgb = np.ascontiguousarray(images[index].transpose(2, 1, 0))
    return rgb, raw, digest, digest == records[0]["sha256"], run["model_revision"]


def render(index, rgb, raw, combined, original_blur, combined_blur, difference, metadata, output):
    def panel(position, array, title, **style):
        axis = figure.add_subplot(grid[position])
        image = axis.imshow(array, interpolation="nearest", **style)
        axis.set_title(title, fontsize=10, pad=4)
        axis.set_axis_off()
        return axis, image

    def colorbar(position, image, title, extend="neither"):
        bar = figure.colorbar(image, cax=figure.add_subplot(grid[position]), extend=extend)
        bar.set_label(title, fontsize=9, labelpad=4)
        bar.ax.tick_params(labelsize=8)

    figure = plt.figure(figsize=(8, 1022 / 225), layout="constrained")
    grid = figure.add_gridspec(2, 4, width_ratios=(1, 1, 1, 0.05))
    original_focus, scaled_focus = metadata["original_focus_m"], metadata["calibrated_focus_m"]
    figure.suptitle(f"Depth-aware background blur · NYU #{index + 1}\n"
                   f"Same focus pixel · {original_focus:.2f} m (raw), {scaled_focus:.2f} m (scaled)",
                   fontsize=12)
    photo, _ = panel((0, 0), rgb, "Input RGB")
    photo.plot(*metadata["focus_xy_zero_based"], marker="+", color="cyan", markersize=8, markeredgewidth=1.25)
    depth_style = dict(cmap="magma_r", vmin=0, vmax=6)
    _, depth_image = panel((0, 1), raw, "Original UniDepthV2 depth", **depth_style)
    panel((0, 2), combined, "Scaled + learned RGB depth", **depth_style)
    colorbar((0, 3), depth_image, "Depth (m)",
             "max" if max(raw.max(), combined.max()) > 6 else "neither")
    panel((1, 0), original_blur, "Blur from original depth")
    panel((1, 1), combined_blur, "Blur from scaled + learned depth")
    _, heatmap = panel((1, 2), difference, "Max. RGB channel change",
                       cmap="inferno", vmin=0, vmax=10)
    colorbar((1, 3), heatmap, "Intensity change (0–255)", "max" if difference.max() > 10 else "neither")
    figure.savefig(output, dpi=225, metadata={"Description": json.dumps(metadata)})
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matlab-index", type=int, default=435)
    parser.add_argument("--focus", type=int, nargs=2, default=(342, 341), metavar=("X", "Y"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/nyu")
    parser.add_argument("--prediction-run", type=Path, default=ROOT / "outputs/cpu/nyu_test",
                        help="CPU FP32 test run directory containing run.json and predictions/")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    index = args.matlab_index - 1
    x, y = args.focus
    if not 5 <= x < 635 or not 5 <= y < 475:
        parser.error("The 11×11 focus patch must fit inside the image.")
    output = args.output or ROOT / f"outputs/application/background_blur_nyu_{index + 1:04d}.png"
    if output.exists():
        raise FileExistsError(output)

    rgb, raw, digest, archive_match, revision = read_inputs(args.data_dir, args.prediction_run, index)
    design = read_json(EVIDENCE / "nyu_dev_scale_direction_c_v1/frozen_config.json")
    for source, expected in design["direction_c_source_sha256"].items():
        if sha256(ROOT / source) != expected:
            raise ValueError(f"Frozen Direction C source differs: {source}")
    selector = design["learned_selector"]
    if sha256(ROOT / selector["config_path"]) != selector["config_sha256"]:
        raise ValueError("The released selector configuration changed.")
    cv2.setNumThreads(design["software"]["opencv_threads"])
    model, gate = load_fusion_gate()
    scale = design["scale"]
    scaled = scale * raw.astype(np.float64)
    guide = grayscale(rgb)
    with threadpool_limits(limits=gate["threads"]):
        combined, _ = learned(scaled, guide, gradient(guide), model, gate)
    if not np.isfinite(combined).all():
        raise ValueError("The learned selector returned a nonfinite depth.")

    application = read_json(ROOT / "results/tables/direction_c/figure_selection.json")["application"]
    original_focus = focus_depth(raw, x, y)
    calibrated_focus = focus_depth(scaled, x, y)
    blur_parameters = dict(delay_m=application["delay_m"], ramp_m=application["ramp_m"],
                           sigma=application["gaussian_sigma_px"])
    original_blur = background_blur(rgb, raw, original_focus, **blur_parameters)
    scaled_blur = background_blur(rgb, scaled, calibrated_focus, **blur_parameters)
    combined_blur = background_blur(rgb, combined, calibrated_focus, **blur_parameters)
    difference = np.abs(combined_blur.astype(np.int16) - original_blur).max(axis=2)
    gate_difference = np.abs(combined_blur.astype(np.int16) - scaled_blur).max(axis=2)
    metadata = dict(
        matlab_id=index + 1, zero_based_id=index, scope="single-image qualitative illustration",
        cached_prediction="UniDepthV2 ViT-S CPU FP32", model_revision=revision,
        raw_sha256=digest, scale=scale, selector=selector["method"],
        selector_sha256=selector["weight_sha256"], update_budget=gate["update_fraction"],
        focus_xy_zero_based=(x, y), original_focus_m=original_focus, calibrated_focus_m=calibrated_focus,
        combined_depth_at_focus_m=focus_depth(combined, x, y), blur_parameters=blur_parameters,
        changed_pixel_fraction=float((difference > 0).mean()), max_rgb_channel_change=int(difference.max()),
        gate_only_changed_pixel_fraction=float((gate_difference > 0).mean()),
        gate_only_max_rgb_channel_change=int(gate_difference.max()),
        software=dict(opencv=cv2.__version__, sklearn=sklearn.__version__, matplotlib=matplotlib.__version__),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    render(index, rgb, raw, combined, original_blur, combined_blur, difference, metadata, output)
    print(output)
    if not archive_match:
        print("The cache follows the CPU FP32 protocol, but its prediction hash differs from the published figure.")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
