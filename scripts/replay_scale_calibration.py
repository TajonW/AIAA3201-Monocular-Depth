"""Replay the frozen scale-calibration protocol from newly generated CPU depth maps."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from scripts.run_scale_direction_c import learned, load_fusion_gate
from src.improvement.learned_gate import gradient
from src.improvement.run_direction_c import ROOT, crop_masks, grayscale, read_json, write_rows
from src.improvement.run_direction_c_rgb_agreement import all_scores
from src.metric.data import NYU, load_splits
from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image


EVIDENCE = ROOT / "results/tables/part3_scale_calibration"


def prediction(directory, index):
    path = directory / f"nyu_{index:04d}.npy"
    depth = np.load(path, allow_pickle=False)
    if depth.shape != (480, 640) or depth.dtype != np.float32 or not np.isfinite(depth).all():
        raise ValueError(f"Expected a finite 480×640 float32 prediction: {path}")
    return depth


def fit_scale(dataset, directory, development):
    tuning = EVIDENCE / "nyu_dev_60x60_v1"
    indices = [i - 1 for i in read_json(tuning / "tune_ids.json")]
    if len(set(indices)) != 60 or not set(indices).issubset(development):
        raise ValueError("The calibration fit must use the published 60 development IDs.")
    scales = read_json(tuning / "plan.json")["candidate_scales"]
    y0, y1, x0, x1 = CROP
    crop = np.s_[y0:y1, x0:x1]
    errors = np.zeros(len(scales))
    for index in indices:
        truth = dataset.get(index)[1][crop].astype(np.float64)
        mask = np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH)
        raw = prediction(directory, index)[crop][mask].astype(np.float64)
        truth = truth[mask]
        for i, scale in enumerate(scales):
            clipped = np.clip(scale * raw, MIN_DEPTH, MAX_DEPTH)
            errors[i] += np.mean(np.abs(clipped - truth) / truth)
    rows = [dict(scale=scale, absrel=float(error) / len(indices)) for scale, error in zip(scales, errors, strict=True)]
    best = min(rows, key=lambda row: (row["absrel"], abs(row["scale"] - 1), row["scale"]))
    return rows, best


def score(dataset, directory, indexed_roles, config, combined, selector=None):
    rows = []
    methods = ("A", "B", "C", "D") if combined else ("baseline", "calibrated")
    for index, role in indexed_roles:
        rgb, truth = dataset.get(index)
        raw = prediction(directory, index)
        calibrated = raw.astype(np.float64) * config["scale"]
        maps = (raw, calibrated)
        if combined:
            guide = grayscale(rgb)
            rgb_gradient = gradient(guide)
            model, gate = selector
            maps += (learned(raw, guide, rgb_gradient, model, gate)[0],
                     learned(calibrated, guide, rgb_gradient, model, gate)[0])
            masks = crop_masks(truth, config["direction_c_bands"])
        for method, depth in zip(methods, maps, strict=True):
            metrics = all_scores(depth, truth, *masks) if combined else evaluate_image(depth, truth)
            rows.append(dict(matlab_id=index + 1, cohort=role, method=method, **metrics))
    fields = ("absrel", "rmse", "delta1", "boundary_absrel") if combined else ("absrel", "rmse", "delta1")
    summary = {}
    for role in dict.fromkeys(label for _, label in indexed_roles):
        summary[role] = {method: {field: mean(row[field] for row in rows if row["cohort"] == role
                                                  and row["method"] == method and row[field] is not None)
                                 for field in fields} for method in methods}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test", "combination"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/nyu")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New per-image CSV or scale-grid CSV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    development, test = load_splits(args.data_dir / "splits.mat")
    config = read_json(EVIDENCE / "nyu_dev_scale_direction_c_v1/frozen_config.json")
    dataset = NYU(args.data_dir / "nyu_depth_v2_labeled.mat")
    cv2.setNumThreads(1)
    try:
        if args.stage == "fit":
            rows, result = fit_scale(dataset, args.predictions, development)
        else:
            combined = args.stage == "combination"
            if combined:
                with (EVIDENCE / "nyu_dev_optimization_v1/split.csv").open(newline="", encoding="utf-8") as file:
                    indexed_roles = [(int(r["matlab_id"]) - 1, r["role"]) for r in csv.DictReader(file)
                                     if r["role"] in ("cv", "final")]
                if len(indexed_roles) != 270 or not {i for i, _ in indexed_roles}.issubset(development):
                    raise ValueError("Expected the published 270 development images.")
            else:
                indexed_roles = [(int(i), "official_test") for i in test]
            if combined:
                from threadpoolctl import threadpool_limits
                selector = load_fusion_gate()
                with threadpool_limits(limits=1):
                    rows, result = score(dataset, args.predictions, indexed_roles, config, combined, selector)
            else:
                rows, result = score(dataset, args.predictions, indexed_roles, config, combined)
    finally:
        dataset.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output, rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
