"""Apply a published selector to one aligned RGB image and metric-depth array."""

import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from src.improvement.edge_refinement import guided_filter, mix
from src.improvement.learned_gate import apply_weights, budget_weights, gate_features, gradient
from src.improvement.run_direction_c import ROOT, boundary_weights, grayscale, read_json
from src.improvement.uncertainty_refinement import uncertainty_rank
from src.metric.metrics import CROP
from src.monocular.run_framewise import sha256


MODEL_PACKAGE = ROOT / "models/learned_gate"


def load_release_model(method, frozen, package=MODEL_PACKAGE):
    weights = package / f"{method}.joblib"
    if sklearn.__version__ != frozen["sklearn"] or sha256(weights) != frozen["model_sha256"][method]:
        raise ValueError("Packaged weights or scikit-learn version differ from the frozen release.")
    return joblib.load(weights)


def predict(rgb, raw, model, local, gate, confidence=None):
    gray = grayscale(rgb)
    weights = boundary_weights(raw, local["settings"])
    params = local["filter"]
    candidate = mix(raw, guided_filter(gray, raw, params["radius"], params["epsilon"]), params["alpha"], weights)
    y0, y1, x0, x1 = CROP
    crop = np.s_[y0:y1, x0:x1]
    active = (weights[crop] > 0) & (raw[crop] > 0)
    delta = (candidate[crop] - raw[crop])[active]
    features = gate_features(raw, candidate, gray, weights, crop, active, gradient(gray))
    if confidence is not None:
        ranks, _ = uncertainty_rank(confidence[crop][active])
        features = np.column_stack((features, ranks))
    scores = model.predict(features) if features.size else np.empty(0)
    coefficients = budget_weights(scores, delta, gate["update_fraction"], gate["ramp_fraction"])
    return apply_weights(raw, crop, active, delta, coefficients)[0]


def load_array(path):
    data = np.load(path, allow_pickle=False)
    if data.shape != (480, 640) or data.dtype != np.float32 or not np.isfinite(data).all():
        raise ValueError(f"Expected a finite 480×640 float32 array: {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True, help="Aligned raw metric depth in meters (.npy)")
    parser.add_argument("--confidence", type=Path, help="Optional aligned UniDepthV2 confidence array (.npy)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy" or args.output.exists():
        parser.error("Choose a new .npy output file.")
    rgb = cv2.imread(str(args.rgb), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape != (480, 640, 3):
        parser.error("RGB must be a readable 640×480 image aligned with the depth array.")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    raw = load_array(args.depth)
    confidence = load_array(args.confidence) if args.confidence else None
    frozen = read_json(MODEL_PACKAGE / "frozen_config.json")
    method = "learned_full" if confidence is not None else "learned_no_confidence"
    model = load_release_model(method, frozen)
    local = read_json(ROOT / "results/tables/direction_c/frozen_config.json")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=frozen["config"]["threads"]):
        refined = predict(rgb, raw, model, local, frozen["config"], confidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, refined, allow_pickle=False)
    print(f"{method}: {args.output}")


if __name__ == "__main__":
    main()
