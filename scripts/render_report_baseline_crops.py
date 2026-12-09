"""Render the stereo illumination and frame-56 crops cited in the report."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from src.monocular.run_framewise import sha256


ROOT = Path(__file__).resolve().parents[1]


def piano_panel(root, output):
    piano, dark = root / "Piano", root / "PianoL"
    if any(sha256(piano / name) != sha256(dark / name) for name in ("im0.png", "calib.txt", "disp0GT.pfm")):
        raise ValueError("Piano and PianoL must share the left image, calibration and reference disparity.")
    paths = (piano / "im0.png", piano / "im1.png", dark / "im1.png")
    labels = ("Shared left view", "Right view (Piano)", "Right view (PianoL)")
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    figure.suptitle("Middlebury Piano: right-view illumination change")
    for axis, path, label in zip(axes, paths, labels, strict=True):
        axis.imshow(mpimg.imread(path))
        axis.set_title(label)
        axis.axis("off")
    figure.savefig(output, dpi=225)
    plt.close(figure)


def frame_56_panel(source, output):
    sheet = mpimg.imread(source)
    if sheet.shape[:2] != (1548, 916):
        raise ValueError("Expected the six-row junction_54_59.png contact sheet from scripts.analyze_video.")
    figure, axes = plt.subplots(1, 3, figsize=(9.2, 2.6), layout="constrained")
    labels = ("RGB", "DA V2-Small", "VDA-Small")
    for column, (axis, label) in enumerate(zip(axes, labels, strict=True)):
        x = column * 308
        axis.imshow(np.asarray(sheet[564:792, x:x + 300]), interpolation="nearest")
        axis.set_title(label, loc="left", fontweight="bold")
        axis.axis("off")
        outline = Ellipse((256, 124), 58, 114, angle=-14, fill=False, edgecolor="white",
                          linewidth=1.05, linestyle=(0, (4, 2.5)))
        outline.set_path_effects([effects.withStroke(linewidth=1.85, foreground="#19242d")])
        axis.add_patch(outline)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--middlebury", type=Path, default=ROOT / "data/middlebury/MiddEval3/trainingQ")
    parser.add_argument("--junction-sheet", type=Path,
                        default=ROOT / "results/figures/video_analysis/junction_54_59.png")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/report_crops")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    piano_panel(args.middlebury, args.output / "piano_left_right_illumination_comparison.png")
    frame_56_panel(args.junction_sheet, args.output / "junction_frame_56_annotated.png")


if __name__ == "__main__":
    main()
