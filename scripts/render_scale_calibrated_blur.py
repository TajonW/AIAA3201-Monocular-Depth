"""Render a background-blur demo using scale calibration and local depth refinement."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.application.depth_blur import background_blur, focus_depth
from src.metric.data import NYU, load_splits
from src.monocular.run_framewise import sha256
from src.improvement.render_direction_c import panel
from src.improvement.run_direction_c import ROOT, compare, read_json, read_prediction


def change_summary(reference, comparison):
    differences = np.abs(comparison.astype(np.int16) - reference)
    per_pixel = differences.max(axis=2)
    return dict(changed_pixel_fraction=float((per_pixel > 0).mean()),
                mean_absolute_rgb_difference=float(differences.mean()),
                max_rgb_channel_difference=int(per_pixel.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matlab-index", type=int, default=435)
    parser.add_argument("--focus", type=int, nargs=2, default=(342, 341), metavar=("X", "Y"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/nyu")
    parser.add_argument("--prediction-run", type=Path, default=ROOT / "outputs/metric/nyu_test654")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    index = args.matlab_index - 1
    x, y = args.focus
    if not 5 <= x < 635 or not 5 <= y < 475:
        parser.error("The 11×11 focus patch must fit inside the image.")
    target = args.output or ROOT / f"outputs/application/background_blur_nyu_{index + 1:04d}.png"
    if target.exists():
        raise FileExistsError(target)
    application = read_json(ROOT / "results/tables/direction_c/figure_selection.json")["application"]
    frozen = read_json(ROOT / "results/tables/direction_c/frozen_config.json")
    for source, digest in frozen["identity"].items():
        if sha256(ROOT / source) != digest:
            raise ValueError(f"Local RGB refinement provenance changed for {source}")
    settings = frozen["settings"]
    params = frozen["filter"]
    assert params == {"radius": 4, "epsilon": .0001, "alpha": .5}
    metric = yaml.safe_load((ROOT / settings["metric_config"]).read_text(encoding="utf-8"))
    cv2.setNumThreads(metric["opencv_threads"])
    _, test = load_splits(args.data_dir / "splits.mat")
    if index not in test:
        parser.error("The demonstration inputs are from the official NYU test split.")
    checksums = read_json(args.prediction_run / "prediction_sha256.json")
    by_name = {Path(path.replace("\\", "/")).name: digest for path, digest in checksums.items()}
    digest = by_name[f"{index:06d}.npy"]
    raw = read_prediction(args.prediction_run, index, digest)
    dataset = NYU(args.data_dir / "nyu_depth_v2_labeled.mat")
    try:
        rgb, _ = dataset.get(index)
    finally:
        dataset.close()

    # Frozen development-set scale from the four-arm B+C comparison.
    calibration = ROOT / "results/tables/part3_smith/nyu_dev_scale_direction_c_v1/frozen_config.json"
    scale = read_json(calibration)["scale"]
    calibrated = raw * np.float32(scale)
    combined = compare(rgb, calibrated, settings, params)[0]["local_rgb"]
    assert combined.shape == raw.shape and np.isfinite(combined).all()
    assert np.any(combined != calibrated)

    original_focus = focus_depth(raw, x, y)
    calibrated_focus = focus_depth(calibrated, x, y)
    np.testing.assert_allclose(calibrated_focus, scale * original_focus, rtol=1e-7)
    blur_args = dict(delay_m=application["delay_m"], ramp_m=application["ramp_m"],
                     sigma=application["gaussian_sigma_px"])
    original_blur = background_blur(rgb, raw, original_focus, **blur_args)
    calibrated_blur = background_blur(rgb, calibrated, calibrated_focus, **blur_args)
    combined_blur = background_blur(rgb, combined, calibrated_focus, **blur_args)
    difference = np.abs(combined_blur.astype(np.int16) - original_blur).max(axis=2)

    figure = plt.figure(figsize=(12.5, 7.1), layout="constrained")
    grid = figure.add_gridspec(2, 4, width_ratios=(1, 1, 1, .06))
    figure.suptitle(f"Depth-aware background blur with Scale-Calibrated Depth Refinement · NYU #{index + 1}\n"
                   f"Same focus pixel · {original_focus:.2f} m (original), {calibrated_focus:.2f} m (calibrated)",
                   fontsize=14)
    photo = figure.add_subplot(grid[0, 0])
    panel(photo, rgb, "Input RGB")
    photo.plot(x, y, marker="+", color="cyan", markersize=11, markeredgewidth=1.5)
    depth_style = dict(cmap="magma_r", vmin=0, vmax=6)
    depth_view = panel(figure.add_subplot(grid[0, 1]), raw, "Original UniDepthV2 depth", **depth_style)
    panel(figure.add_subplot(grid[0, 2]), combined, "Scale-calibrated refined depth", **depth_style)
    figure.colorbar(depth_view, cax=figure.add_subplot(grid[0, 3]), label="Depth (m)",
                    extend="max" if max(raw.max(), combined.max()) > 6 else "neither")
    panel(figure.add_subplot(grid[1, 0]), original_blur, "Blur with original depth")
    panel(figure.add_subplot(grid[1, 1]), combined_blur, "Blur with calibrated and refined depth")
    heatmap = panel(figure.add_subplot(grid[1, 2]), difference, "Maximum RGB channel change",
                    cmap="inferno", vmin=0, vmax=10)
    figure.colorbar(heatmap, cax=figure.add_subplot(grid[1, 3]), label="Intensity change (0–255 scale)",
                    extend="max" if (difference > 10).any() else "neither")

    metadata = dict(matlab_index=index + 1, split="official_test", baseline_sha256=digest,
                    method="Scale-Calibrated Depth Refinement", scale=scale, local_rgb_filter=params,
                    focus_pixel_xy=[x, y], original_focus_m=original_focus, calibrated_focus_m=calibrated_focus,
                    blur_parameters=blur_args, original_vs_calibrated_refined=change_summary(original_blur, combined_blur),
                    original_vs_calibrated=change_summary(original_blur, calibrated_blur),
                    calibrated_vs_calibrated_refined=change_summary(calibrated_blur, combined_blur))
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=250, metadata={"Description": json.dumps(metadata)})
    plt.close(figure)
    print(target)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
