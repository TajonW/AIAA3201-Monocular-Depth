"""Evaluate the released selector and its controls on a matching NYU test cache."""

import argparse
from pathlib import Path

import cv2
from threadpoolctl import threadpool_limits

from scripts.apply_learned_gate import MODEL_PACKAGE, load_release_model
from src.improvement.run_direction_c import ROOT, read_json, read_prediction
from src.improvement.run_direction_c_learned_gate import LEARNED, LearnedExperiment, evaluate, pairwise
from src.metric.data import NYU, load_splits
from src.monocular.run_framewise import sha256, write_json


class FrozenEvaluation(LearnedExperiment):
    """Reuse the archived update and scoring code with predictions from this run."""

    def __init__(self, args, frozen, dataset):
        depth_run = read_json(args.prediction_run / "manifest.json")
        source = read_json(args.confidence_run / "test_manifest.json")
        _, ids = load_splits(args.data_dir / "splits.mat")
        self.ids = ids.tolist()
        if self.ids != depth_run["evaluated_indices_zero_based"] or self.ids != source["indices"]:
            raise ValueError("Predictions and confidence must cover the 654 official test images in order.")
        provenance = ("dataset_sha256", "splits_sha256", "model_config_sha256", "weights_sha256", "official_source")
        if not source["depth_exactly_matches_reference"] or any(source["identity"][key] != depth_run[key] for key in provenance):
            raise ValueError("Depth and confidence provenance differ. Regenerate the confidence cache for this run.")
        if (sha256(args.data_dir / "nyu_depth_v2_labeled.mat") != depth_run["dataset_sha256"]
                or sha256(args.data_dir / "splits.mat") != depth_run["splits_sha256"]):
            raise ValueError("Dataset or official split differs from the prediction manifest.")
        reference = f"{frozen['config']['rgb_run']}/frozen_config.json"
        if sha256(args.local_config) != frozen["identity"][reference]:
            raise ValueError("The local RGB configuration differs from the one used to fit this selector.")
        settings = read_json(args.local_config)
        digests = read_json(args.prediction_run / "prediction_sha256.json")
        self.test_hashes = {Path(name.replace("\\", "/")).name: digest for name, digest in digests.items()}
        self.cfg = frozen["config"]
        self.filter = settings["filter"]
        self.depth_cfg = settings["settings"]
        self.prediction_run = args.prediction_run
        self.confidence_folder = args.confidence_run
        self.manifest = source
        self.dataset = dataset
        self.output = args.output

    def depth(self, index, test):
        return read_prediction(self.prediction_run, index, self.test_hashes[f"{index:06d}.npy"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/nyu")
    parser.add_argument("--prediction-run", type=Path, default=ROOT / "outputs/metric/nyu_test654")
    parser.add_argument("--confidence-run", type=Path, default=ROOT / "outputs/improvement/direction_c_uncertainty_cache_v1")
    parser.add_argument("--model-package", type=Path, default=MODEL_PACKAGE)
    parser.add_argument("--local-config", type=Path, default=ROOT / "results/tables/direction_c/frozen_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/improvement/frozen_gate_evaluation")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    frozen = read_json(args.model_package / "frozen_config.json")
    models = {name: load_release_model(name, frozen, args.model_package) for name in LEARNED}
    dataset = NYU(args.data_dir / "nyu_depth_v2_labeled.mat")
    try:
        experiment = FrozenEvaluation(args, frozen, dataset)
        args.output.mkdir(parents=True, exist_ok=False)
        cv2.setNumThreads(1)
        with threadpool_limits(limits=experiment.cfg["threads"]):
            comparison, rows = evaluate(experiment, experiment.ids, experiment.manifest, "frozen_test", models)
        write_json(args.output / "frozen_test_summary.json", dict(
            official_test_images=len(experiment.ids), methods=comparison, paired=pairwise(rows, experiment.cfg["seed"])))
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
