"""Compute and plot the maximum adjacent-frame change for each RGB track."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FRAMES = np.arange(6, 18)
METHODS = (
    ("DA V2-Small", "da_display_value", "#a44812", "o"),
    ("VDA-Small", "vda_display_value", "#176da0", "s"),
)


def load_tracks(path):
    rows = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows[int(row["feature_id"])].append(row)
    if len(rows) != 8:
        raise ValueError("Expected eight complete RGB tracks.")
    tracks = {}
    for feature, samples in sorted(rows.items()):
        ordered = sorted(samples, key=lambda row: int(row["frame_index"]))
        if [int(row["frame_index"]) for row in ordered] != FRAMES.tolist():
            raise ValueError(f"Track {feature} must contain each frame from 6 to 17 once.")
        values = np.array([[float(row[key]) for row in ordered] for _, key, _, _ in METHODS])
        if not np.isfinite(values).all():
            raise ValueError(f"Track {feature} has non-finite samples.")
        tracks[feature] = values
    return tracks


def render(tracks, output):
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.6), sharex=True, sharey=True, layout="constrained")
    max_steps = []
    for axis, (feature, values) in zip(axes.flat, tracks.items(), strict=True):
        jumps = np.abs(np.diff(values, axis=1))
        max_steps.append(jumps.max(axis=1))
        for method, series, steps in zip(METHODS, values, jumps, strict=True):
            label, _, color, marker = method
            point = int(steps.argmax())
            axis.plot(FRAMES, series, color=color, marker=marker, markersize=3, linewidth=1, label=label)
            axis.plot(FRAMES[point:point + 2], series[point:point + 2], color=color, linewidth=3)
        axis.set_title(f"Feature {feature}", fontsize=10)
        axis.set_xticks((6, 9, 12, 15, 17))
        axis.grid(alpha=.22)
    fig.suptitle("Vehicle tracks · highlighted segments mark the largest adjacent-frame changes")
    fig.supxlabel("Source frame index")
    fig.supylabel("Relative output (fixed clip-wide normalization per model)")
    axes[0, 0].legend(loc="best", fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    peaks = np.array(max_steps)
    return {"tracks": len(peaks), "median_max_step": dict(zip(
        (method[0] for method in METHODS), np.median(peaks, axis=0).tolist(), strict=True)),
        "tracks_with_smaller_vda_max_step": int((peaks[:, 1] < peaks[:, 0]).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path,
                        default=ROOT / "results/tables/video_analysis/vehicle_track_06_17_samples.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/analysis/vehicle_track_06_17/adjacent_jumps.png")
    args = parser.parse_args()
    print(json.dumps(render(load_tracks(args.samples), args.output), indent=2))


if __name__ == "__main__":
    main()
