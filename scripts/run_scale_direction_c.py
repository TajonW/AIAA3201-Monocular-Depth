"""Score a development-only 2x2 design for fixed scale and frozen Direction C."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import logging
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter

import cv2
import h5py
import numpy as np
import scipy
from scipy.io import loadmat

from src.improvement import run_direction_c as dc
from src.improvement import run_scale_calibration as pilot
from src.metric.data import NYU
from src.improvement.learned_gate import FEATURE_NAMES, apply_weights, budget_weights, gate_features, gradient
from src.metric.metrics import CROP, MAX_DEPTH, MIN_DEPTH, evaluate_image


ROOT = pilot.ROOT
BASE = ROOT / pilot.CALIBRATION_OUTPUT
PREVIOUS = BASE / "nyu_dev_optimization_v1"
OUTPUT = BASE / "nyu_dev_scale_direction_c_v1"
OLD = ROOT.parent / "CV-monocular-depth-project-3"
FREEZE_PATH = ROOT / "results/tables/direction_c/frozen_config.json"
HISTORICAL_SPLIT = ROOT / "results/tables/direction_c/development_split.json"
COHORTS = {"cv": 240, "final": 30}
ARM_NAMES = {"A": "raw", "B": "scale", "C": "learned_no_confidence", "D": "scale_then_learned_no_confidence"}
GATE_MODEL = "learned_no_confidence"
GATE_PACKAGE = Path("models/learned_gate")
GATE_SHA256 = "36a6bc6163ea0c7ee4afe8ef9d59010208cd7fde9f7a1872cbc781d6cbfea767"
METHODS = ("absrel", "rmse", "delta1", "boundary_absrel", "nonboundary_absrel")
CONTRASTS = {"D-B": ("D", "B"), "D-C": ("D", "C"), "B-A": ("B", "A"), "C-A": ("C", "A")}
PARAMS = {"radius": 4, "epsilon": 0.0001, "alpha": 0.5}
SETTINGS = {"prediction_stride": 4, "prediction_jump": 0.05, "prediction_expansion": 3,
            "gt_jump_ratio": 1.10, "gt_expansion": 3}
SCALE = 0.94
SEED, DRAWS = 3208, 10000
LOG = logging.getLogger(__name__)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(previous, old, cache_root=ROOT):
    split = pilot.read_rows(previous / "split.csv")
    official = set(map(int, loadmat(old / "data/nyu/splits.mat", variable_names=["trainNdxs"])["trainNdxs"].ravel()))
    mapping = {int(r["matlab_id"]): r for r in split}
    cache = pilot.read_rows(previous / "development_prediction_manifest.csv")
    cache_by_id = {int(r["matlab_id"]): r for r in cache}
    chosen = {i: r for i, r in mapping.items() if r["role"] in COHORTS}
    if len(mapping) != len(split) or len(official) != 795 or official != set(mapping):
        raise ValueError("Input split is not exactly the official development set")
    if len(cache_by_id) != len(cache) or set(cache_by_id) != set(chosen):
        raise ValueError("CPU cache manifest does not cover exactly the selected IDs")
    for group in COHORTS:
        if sum(r["role"] == group for r in chosen.values()) != COHORTS[group]:
            raise ValueError(f"Wrong image count in {group}")
    if ({r["scene"] for r in chosen.values() if r["role"] == "cv"} &
            {r["scene"] for r in chosen.values() if r["role"] == "final"}):
        raise ValueError("Comparison and held-out scale scenes overlap")
    approved_sources = {"nyu_dev_sceneholdout_v1", "nyu_dev_60x60_v1", "new_cpu_fp32"}
    all_paths = set()
    for i, r in cache_by_id.items():
        path = pilot.prediction_cache_path(cache_root, r["path"]).resolve()
        if (r["source"] not in approved_sources or path.name != f"nyu_{i-1:04d}.npy"
                or "test654" in str(path).lower() or path in all_paths):
            raise ValueError(f"Unexpected CPU map source for {i}")
        all_paths.add(path)
    return mapping, chosen, cache_by_id


def overlap(mapping, chosen):
    historical = pilot.read_json(HISTORICAL_SPLIT)
    cohorts = {name: {i + 1 for i in historical[f"{name}_indices_zero_based"]}
               for name in ("tuning", "validation")}
    if (len(cohorts["tuning"]) != 600 or len(cohorts["validation"]) != 195
            or set.union(*cohorts.values()) != set(mapping) or set.intersection(*cohorts.values())):
        raise ValueError("Direction C historical development partition differs from official IDs")
    gate = pilot.read_json(ROOT / GATE_PACKAGE / "frozen_config.json")
    training = {i + 1 for split in ("inner_training_indices", "inner_validation_indices") for i in gate["selection"][split]}
    if training != cohorts["tuning"]:
        raise ValueError("Frozen gate training IDs differ from the recorded Direction C tuning split")
    rows = []
    layers = {}
    for group in COHORTS:
        group_ids = {i for i, r in chosen.items() if r["role"] == group}
        scenes = {mapping[i]["scene"] for i in group_ids}
        layers[group] = {}
        for name, ids in cohorts.items():
            common_ids = sorted(group_ids & ids)
            common_scenes = sorted(scenes & {mapping[i]["scene"] for i in ids})
            layers[group][name] = dict(images=len(common_ids), scene_groups=len(common_scenes),
                                       matlab_ids=common_ids, scenes=common_scenes)
        for i in sorted(group_ids):
            row = mapping[i]
            rows.append(dict(matlab_id=i, cohort=group, scene=row["scene"],
                             direction_c_prior_role="tuning" if i in cohorts["tuning"] else "validation",
                             scene_in_tuning=row["scene"] in layers[group]["tuning"]["scenes"],
                             scene_in_validation=row["scene"] in layers[group]["validation"]["scenes"]))
    return layers, rows


def freeze(previous, output):
    original = pilot.read_json(FREEZE_PATH)
    if original["filter"] != PARAMS or any(original["settings"][k] != v for k, v in SETTINGS.items()):
        raise ValueError("Pinned Direction C filter or candidate band settings differ")
    for relative, expected in original["identity"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Frozen Direction C source differs: {relative}")
    gate_path = ROOT / GATE_PACKAGE / "frozen_config.json"
    gate = pilot.read_json(gate_path)
    gate_weight = ROOT / GATE_PACKAGE / f"{GATE_MODEL}.joblib"
    if gate["model_sha256"][GATE_MODEL] != GATE_SHA256 or sha(gate_weight) != GATE_SHA256:
        raise ValueError("Frozen learned selector weight differs")
    identity = dict(original["identity"])
    for relative in ("src/improvement/learned_gate.py", "src/improvement/uncertainty_refinement.py"):
        identity[relative] = sha(ROOT / relative)
    config = dict(scale=SCALE, arms=ARM_NAMES, direction_c_filter=PARAMS, direction_c_bands=SETTINGS,
        learned_selector=dict(method=GATE_MODEL, weight_path=gate_weight.relative_to(ROOT).as_posix(),
                              weight_sha256=GATE_SHA256, config_path=gate_path.relative_to(ROOT).as_posix(),
                              config_sha256=sha(gate_path), training_images=600,
                              update_fraction=gate["config"]["update_fraction"], ramp_fraction=gate["config"]["ramp_fraction"]),
        direction_c_source_sha256=identity, crop=list(CROP), valid_gt="finite and strictly (0.001,10) m",
        clip_after_all_transforms=[MIN_DEPTH, MAX_DEPTH], grouping=COHORTS, aggregation="image-equal mean",
        dtype_protocol="Keep the original FP32 map in A and C. Compute 0.94 times raw in FP64 as previously scored. "
                       "Pass that exact scaled FP64 map into the local proposal and learned update for D. "
                       "Use FP32 RGB and cast input and proposal to FP32 for gate feature computation in C and D.",
        case_rule="Use the 240-image cohort. Take the upper middle row sorted by (D-B boundary delta, MATLAB ID) "
                  "among boundary gains with D whole-image AbsRel below A, and among boundary regressions separately.",
        input_sha256={name: sha(previous / name) for name in (
            "split.csv", "development_prediction_manifest.csv", "cv_per_image.csv", "final_per_image.csv")},
        historical_split_sha256=sha(HISTORICAL_SPLIT),
        bootstrap=dict(seed=SEED, draws=DRAWS, generator="PCG64", unit="paired capture scene",
                       statistic="Image-equal paired mean, weighted by image counts of sampled scene clusters"),
        software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      h5py=h5py.__version__, opencv=cv2.__version__, opencv_threads=1))
    pilot.write_json(output / "frozen_config.json", config)


def load_prediction(record, cache_root=ROOT):
    blob = pilot.prediction_cache_path(cache_root, record["path"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != record["sha256"]:
        raise ValueError(f"CPU prediction hash mismatch for {record['matlab_id']}")
    return pilot.check_prediction(np.load(io.BytesIO(blob), allow_pickle=False))


def previous_baseline(previous, chosen):
    refs = {}
    for role in COHORTS:
        name = "cv_per_image.csv" if role == "cv" else "final_per_image.csv"
        for row in pilot.read_rows(previous / name):
            if row["method"] not in ("raw", "fixed094"):
                continue
            i = int(row["matlab_id"])
            arm = "A" if row["method"] == "raw" else "B"
            key = (i, arm)
            if (chosen[i]["role"] != role or row["scene"] != chosen[i]["scene"] or key in refs
                    or float(row["scale"]) != (1 if arm == "A" else SCALE) or float(row["offset_m"]) != 0):
                raise ValueError(f"Prior reference does not match {key}")
            refs[key] = row
    if set(refs) != {(i, arm) for i in chosen for arm in ("A", "B")}:
        raise ValueError("Previous A/B coverage is incomplete")
    return refs


def local(depth, guide):
    weights = dc.boundary_weights(depth, SETTINGS)
    filtered = dc.guided_filter(guide, depth, PARAMS["radius"], PARAMS["epsilon"])
    output = dc.mix(depth, filtered, PARAMS["alpha"], weights)
    if not np.array_equal(output[weights == 0], depth[weights == 0]):
        raise ValueError("Local branch changed an out-of-support pixel")
    return output, weights


def load_fusion_gate():
    from scripts.apply_learned_gate import load_release_model

    frozen = pilot.read_json(ROOT / GATE_PACKAGE / "frozen_config.json")
    if (frozen["model_sha256"][GATE_MODEL] != GATE_SHA256
            or tuple(frozen["features"][:len(FEATURE_NAMES)]) != FEATURE_NAMES):
        raise ValueError("Unexpected learned selector release")
    return load_release_model(GATE_MODEL, frozen), frozen["config"]


def learned(depth, guide, guide_gradient, model, gate):
    candidate, band = local(depth, guide)
    y0, y1, x0, x1 = CROP
    crop = np.s_[y0:y1, x0:x1]
    active = (band[crop] > 0) & (depth[crop] > 0)
    delta = (candidate[crop] - depth[crop])[active]
    features = gate_features(depth.astype(np.float32, copy=False), candidate.astype(np.float32, copy=False),
                             guide, band, crop, active, guide_gradient)
    scores = model.predict(features) if features.size else np.empty(0)
    weights = budget_weights(scores, delta, gate["update_fraction"], gate["ramp_fraction"])
    refined, mass = apply_weights(depth, crop, active, delta, weights)
    target = gate["update_fraction"] * float(np.abs(delta).sum(dtype=np.float64))
    if abs(mass - target) > max(.0002, target * .00002):
        raise ValueError("The learned selector missed the frozen update budget")
    return refined, band


def mask_signature(crop_valid, gt_band):
    payload = np.packbits(crop_valid).tobytes() + np.packbits(gt_band).tobytes()
    return hashlib.sha256(payload).hexdigest()


def score(previous, old, chosen, cache, output, cache_root=ROOT, workers=1):
    from threadpoolctl import threadpool_limits

    refs = previous_baseline(previous, chosen)
    model, gate = load_fusion_gate()
    rows, diagnostics = [], []
    diffs = {arm: {m: 0.0 for m in METHODS[:3]} for arm in ("A", "B")}
    start = perf_counter()
    dataset = NYU(old / "data/nyu/nyu_depth_v2_labeled.mat")

    def score_one(i):
        item = chosen[i]
        rgb, truth = dataset.get(i - 1)
        a = load_prediction(cache[i], cache_root)
        b = SCALE * a.astype(np.float64)
        guide = dc.grayscale(rgb)
        guide_gradient = gradient(guide)
        c, support_c = learned(a, guide, guide_gradient, model, gate)
        d, support_d = learned(b, guide, guide_gradient, model, gate)
        crop, valid, edge, gt = dc.crop_masks(truth, SETTINGS)
        count = dict(valid_pixels=int(valid.sum()), boundary_pixels=int(edge.sum()),
                     nonboundary_pixels=int((~edge).sum()))
        sig = mask_signature(valid, edge)
        image_rows = []
        for arm, pred in zip(ARM_NAMES, (a, b, c, d), strict=True):
            full = evaluate_image(pred, truth)
            if full["valid_pixels"] != count["valid_pixels"]:
                raise ValueError(f"Inconsistent GT masks for {i} {arm}")
            error = dc.relative_errors(pred, crop, valid, gt)
            image_rows.append(dict(matlab_id=i, cohort=item["role"], scene=item["scene"], arm=arm,
                                   **full, boundary_absrel=dc.region_mean(error, edge),
                                   nonboundary_absrel=dc.region_mean(error, ~edge),
                                   boundary_pixels=count["boundary_pixels"], nonboundary_pixels=count["nonboundary_pixels"],
                                   gt_mask_sha256=sig))
        error = np.abs(d - c.astype(np.float64) * SCALE)
        diagnostic = dict(matlab_id=i, cohort=item["role"], scene=item["scene"],
            candidate_pixels_c=int(np.count_nonzero(support_c)), candidate_pixels_d=int(np.count_nonzero(support_d)),
            different_support_pixels=int(np.count_nonzero((support_c != 0) != (support_d != 0))),
            different_weight_pixels=int(np.count_nonzero(support_c != support_d)),
            max_depth_delta_m=float(error.max()), mean_depth_delta_m=float(error.mean()))
        return image_rows, diagnostic

    try:
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            for image_rows, diagnostic in pool.map(score_one, chosen):
                for image in image_rows[:2]:
                    arm, i = image["arm"], image["matlab_id"]
                    ref = refs[i, arm]
                    for m in METHODS[:3]:
                        diffs[arm][m] = max(diffs[arm][m], abs(image[m] - float(ref[m])))
                    if any(x > 1e-12 for x in diffs[arm].values()) or any(
                        image[k] != int(ref[k]) for k in ("valid_pixels", "pred_clipped_low", "pred_clipped_high")
                    ):
                        raise ValueError(f"Prior {arm} scores do not reproduce for MATLAB ID {i}: {diffs[arm]}")
                rows.extend(image_rows)
                diagnostics.append(diagnostic)
                if len(diagnostics) % 60 == 0:
                    print(f"Scored {len(diagnostics)}/{len(chosen)} development images", flush=True)
    finally:
        dataset.close()
    pilot.write_rows(output / "per_image.csv", rows)
    pilot.write_rows(output / "order_diagnostic.csv", diagnostics)
    return rows, diagnostics, diffs, perf_counter() - start


def statistics(values, scenes, higher):
    d = np.array(values)
    groups = defaultdict(list)
    for scene, value in zip(scenes, values, strict=True):
        groups[scene].append(value)
    sums = np.array([sum(groups[s]) for s in sorted(groups)])
    counts = np.array([len(groups[s]) for s in sorted(groups)])
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(counts), size=(DRAWS, len(counts)))
    means = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    oriented = -d if higher else d
    return dict(images=len(values), scenes=len(counts), mean=mean(values), median=median(values),
                wins=int((oriented < 0).sum()), losses=int((oriented > 0).sum()), ties=int((d == 0).sum()),
                ci_lo=float(lo), ci_hi=float(hi))


def summarize(rows, diagnostics, output):
    group_table, pair_table, scene_table, cases = [], [], [], {}
    for group in COHORTS:
        by_id = defaultdict(dict)
        for r in rows:
            if r["cohort"] == group:
                by_id[r["matlab_id"]][r["arm"]] = r
        for arm in ARM_NAMES:
            for metric in METHODS:
                values = [arms[arm][metric] for arms in by_id.values() if arms[arm][metric] is not None]
                group_table.append(dict(cohort=group, arm=arm, metric=metric, images=len(values), mean=mean(values)))
        for label in (*CONTRASTS, "interaction"):
            for metric in METHODS:
                grouped = defaultdict(list)
                values, scenes = [], []
                for arms in by_id.values():
                    if any(arms[a][metric] is None for a in ARM_NAMES):
                        continue
                    if label == "interaction":
                        value = (arms["D"][metric] - arms["B"][metric]) - (arms["C"][metric] - arms["A"][metric])
                    else:
                        a, b = CONTRASTS[label]
                        value = arms[a][metric] - arms[b][metric]
                    scene = arms["A"]["scene"]
                    values.append(value)
                    scenes.append(scene)
                    grouped[scene].append(value)
                pair_table.append(dict(cohort=group, contrast=label, metric=metric,
                                       **statistics(values, scenes, higher=metric == "delta1")))
                scene_table.extend(dict(cohort=group, contrast=label, metric=metric, scene=scene,
                                        images=len(v), delta_mean=mean(v)) for scene, v in sorted(grouped.items()))
        if group == "cv":
            for name in ("improvement", "regression"):
                pool = []
                for i, arms in by_id.items():
                    if arms["D"]["boundary_absrel"] is None:
                        continue
                    delta = arms["D"]["boundary_absrel"] - arms["B"]["boundary_absrel"]
                    if ((name == "improvement" and delta < 0 and arms["D"]["absrel"] < arms["A"]["absrel"])
                            or (name == "regression" and delta > 0)):
                        pool.append((delta, i))
                delta, i = sorted(pool)[len(pool) // 2]
                cases[name] = dict(matlab_id=i, boundary_delta_d_minus_b=delta, pool_images=len(pool), arms=by_id[i])
    pilot.write_rows(output / "by_cohort.csv", group_table)
    pilot.write_rows(output / "paired.csv", pair_table)
    pilot.write_rows(output / "by_scene.csv", scene_table)
    pilot.write_json(output / "cases.json", cases)
    return {g: dict(images=COHORTS[g],
                   max_order_delta_m=max(r["max_depth_delta_m"] for r in diagnostics if r["cohort"] == g),
                   mean_order_delta_m=mean(r["mean_depth_delta_m"] for r in diagnostics if r["cohort"] == g),
                   different_support_pixels=sum(r["different_support_pixels"] for r in diagnostics if r["cohort"] == g),
                   different_weight_pixels=sum(r["different_weight_pixels"] for r in diagnostics if r["cohort"] == g))
            for g in COHORTS}


def gate_holdout(rows, overlap_rows):
    held_out = {r["matlab_id"] for r in overlap_rows if r["direction_c_prior_role"] == "validation"}
    result = {}
    for group in COHORTS:
        members = defaultdict(dict)
        for r in rows:
            if r["cohort"] == group and r["matlab_id"] in held_out:
                members[r["matlab_id"]][r["arm"]] = r
        pairs = [r for r in members.values() if r["D"]["boundary_absrel"] is not None]
        differences = [r["D"]["boundary_absrel"] - r["B"]["boundary_absrel"] for r in pairs]
        result[group] = dict(images=len(members), c_training_images=COHORTS[group] - len(members),
                             boundary_absrel_delta_d_minus_b=mean(differences))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--old-clone", type=Path, default=OLD)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cache-root", type=Path, default=ROOT, help="Cache checkout or directory containing the calibration runs")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(filename=args.output / "run.log", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    cv2.setNumThreads(1)
    start = perf_counter()
    try:
        freeze(args.previous, args.output)
        LOG.info("Wrote frozen design and input/source hashes before scoring.")
        mapping, chosen, cache = load_manifest(args.previous, args.old_clone, args.cache_root)
        overlap_summary, overlap_rows = overlap(mapping, chosen)
        pilot.write_rows(args.output / "overlap_by_image.csv", overlap_rows)
        pilot.write_json(args.output / "direction_c_overlap.json", overlap_summary)
        rows, diagnostic, deviations, score_seconds = score(
            args.previous, args.old_clone, chosen, cache, args.output, args.cache_root, args.workers)
        order = summarize(rows, diagnostic, args.output)
        pilot.write_json(args.output / "summary.json",
                         dict(images=len(chosen), rows=len(rows), max_absdiff_from_prior_ab=deviations,
                              gate_image_holdout=gate_holdout(rows, overlap_rows), order_diagnostic=order,
                              score_seconds=score_seconds, elapsed_seconds=perf_counter()-start))
    except Exception:
        LOG.exception("Run failed")
        raise
    LOG.info("Scored %s rows. Prior A/B discrepancies: %s. Elapsed %.2f seconds.",
             len(rows), deviations, perf_counter() - start)
    print(f"Scored {len(rows)} rows in {perf_counter()-start:.2f}s: {args.output}", flush=True)


if __name__ == "__main__":
    main()

