"""Fit and test a single segmentation-distance feature under the frozen RGB update budget."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
import yaml

from scripts.apply_learned_gate import MODEL_PACKAGE as RGB_PACKAGE, load_release_model
from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .learned_gate import FEATURE_NAMES, gains, synthetic_checks
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, crop_masks, read_json, region_mean, write_rows
from .run_direction_c_learned_gate import CONFIG, CROP_SLICE, LearnedExperiment
from .run_direction_c_rgb_agreement import SCORES, all_scores
from .run_direction_c_seg import load_seg
from .seg_refinement import distance_from_boundary, label_boundaries


SEGMENTATION_CONFIG = ROOT / 'configs/direction_c_seg.yaml'
DEFAULT_OUTPUT = ROOT / 'outputs/improvement/direction_c_learned_seg_features_v1'
MODEL_PACKAGE = ROOT / 'models/learned_seg_boundary_features'
RGB_TABLES = ROOT / 'results/tables/direction_c_learned_gate'
BASE = 'learned_no_confidence'
FEATURES = ('semantic', 'instance')
METHODS = (BASE, *FEATURES)
DISTANCE_LIMITS = (3, 6)
LEAVES = 15
SAME_CLASS_BAND_PX = 3


def boundary_distances(labels):
    distance = distance_from_boundary(label_boundaries(labels))
    distance[labels < 0] = np.inf
    return distance


def distance_feature(distance, limit):
    return np.minimum(distance / np.float32(limit), np.float32(1.0))


def prepare(exp, index, manifest, read_masks, test=False):
    image = exp.prepare(index, manifest, test=test)
    masks, compute = read_masks(index)
    distances, times = {}, {}
    for method in FEATURES:
        start = perf_counter()
        distances[method] = boundary_distances(masks[method])
        times[method] = (perf_counter() - start) * 1000
    image.update(distances=distances, distance_ms=times, masks=masks, oneformer=compute)
    return image


def predict(exp, image, method, model, limit):
    if method == BASE:
        return exp.prediction(image, BASE, model)
    start = perf_counter()
    distances = image['distances'][method][CROP_SLICE][image['active']]
    features = np.column_stack((image['no_confidence'], distance_feature(distances, limit)))
    extra_ms = image['distance_ms'][method] + (perf_counter() - start) * 1000
    extended = image | {'no_confidence': features, 'feature_ms': image['feature_ms'] + extra_ms}
    return exp.prediction(extended, BASE, model)


def sample_training(exp, ids, manifest, masks):
    rng = np.random.default_rng(exp.cfg['seed'])
    features, distances, labels, groups, weights = [], {key: [] for key in FEATURES}, [], [], []
    for order, index in enumerate(ids, 1):
        image = prepare(exp, index, manifest, masks)
        active = image['active']
        truth = image['truth'][CROP_SLICE][active]
        eligible = np.flatnonzero(np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH))
        count = min(len(eligible), exp.cfg['samples_per_image'])
        if count:
            sample = rng.choice(eligible, count, replace=False)
            features.append(image['no_confidence'][sample])
            for method in FEATURES:
                distances[method].append(image['distances'][method][CROP_SLICE][active][sample])
            raw = image['raw'][CROP_SLICE][active][sample]
            local = image['local'][CROP_SLICE][active][sample]
            labels.append(gains(raw, local, truth[sample]))
            groups.append(np.full(count, index))
            weights.append(np.full(count, exp.cfg['samples_per_image'] / count))
        if order % 100 == 0 or order == len(ids):
            print(f'Sampled {order}/{len(ids)} training images', flush=True)
    return (np.concatenate(features), {name: np.concatenate(values) for name, values in distances.items()},
            np.concatenate(labels), np.concatenate(groups), np.concatenate(weights))


def fit(exp, samples, subset, method, limit):
    features, distances, labels, groups, weights = samples
    if method != BASE:
        features = np.column_stack((features, distance_feature(distances[method], limit)))
    # The archived fit uses all provided columns for its full-feature branch.
    return exp.fit((features, labels, groups, weights), subset, 'learned_full', LEAVES)


def choose_distance(exp, ids, prior, manifest, masks, samples):
    inner = prior['selection']['inner_validation_indices']
    training = ~np.isin(samples[3], inner)
    if set(samples[3][training]) != set(ids) - set(inner) or len(inner) != 120:
        raise ValueError('Unexpected 480/120 development split')
    grid = [(BASE, None), *((name, r) for name in FEATURES for r in DISTANCE_LIMITS)]
    models = {(name, r): fit(exp, samples, training, name, r) for name, r in grid}
    scores = {setting: [] for setting in grid}
    for order, index in enumerate(inner, 1):
        image = prepare(exp, index, manifest, masks)
        crop, valid, boundary, gt = crop_masks(image['truth'], exp.depth_cfg)
        for (name, radius), model in models.items():
            depth = predict(exp, image, name, model, radius)[0]
            error = np.abs(np.clip(depth[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
            if boundary.any():
                scores[name, radius].append(region_mean(error, boundary))
        if order % 40 == 0:
            print(f'Distance selection: {order}/{len(inner)} internal validation images', flush=True)
    means = {key: float(np.mean(values)) for key, values in scores.items()}
    selected = {BASE: None, **{name: min(DISTANCE_LIMITS, key=lambda r: (means[name, r], r)) for name in FEATURES}}
    rows = [dict(method=name, distance_px=radius, images=len(scores[name, radius]),
                 boundary_absrel=means[name, radius], selected=selected[name] == radius) for name, radius in grid]
    return selected, rows


def evaluate(exp, ids, manifest, masks, models, selected, stage):
    rows = []
    test = stage == 'test'
    for order, index in enumerate(ids, 1):
        image = prepare(exp, index, manifest, masks, test)
        raw, truth = image['raw'], image['truth']
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        labels = image['masks']
        thing = np.where(labels['instance'] >= 150, labels['instance'], -1)
        same_class = label_boundaries(thing, labels['semantic'])
        subset = (distance_from_boundary(same_class)[crop][valid] <= SAME_CLASS_BAND_PX) & boundary
        ratio = exp.cfg['depth_jump_ratio']
        texture = texture_opportunities(truth[crop], valid, image['texture_gradient'][crop],
                                        np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH),
                                        exp.cfg['flat_truth_relative_range'], ratio, exp.cfg['texture_gradient_percentile'])
        target = float(np.abs(image['delta']).sum(dtype=np.float64)) * exp.cfg['update_fraction']
        for method in METHODS:
            depth, _, mass, elapsed = predict(exp, image, method, models[method], selected[method])
            if not np.array_equal(depth[crop][~image['active']], raw[crop][~image['active']]):
                raise ValueError(f'Update escaped the shared candidate area in NYU #{index + 1}')
            clipped = np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH)
            errors = np.abs(np.clip(depth[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
            jumps = sum(int((a & b).sum()) for a, b in zip(texture, depth_jumps(clipped, ratio), strict=True))
            rows.append(dict(index_zero_based=index, matlab_index=index + 1, method=method,
                             **all_scores(depth, truth, crop, valid, boundary, gt),
                             same_class_boundary_absrel=region_mean(errors, subset), same_class_pixels=int(subset.sum()),
                             new_texture_jumps=jumps, texture_pairs=sum(int(mask.sum()) for mask in texture),
                             applied_update_m=mass, budget_error_m=abs(mass - target), postprocess_ms=elapsed,
                             oneformer_ms=image['oneformer']['ms'] if method != BASE else 0.0))
        if order % 50 == 0 or order == len(ids):
            print(f'{stage}: {order}/{len(ids)} images', flush=True)
    return rows


def summarize(rows):
    summary = []
    for method in METHODS:
        group = [row for row in rows if row['method'] == method]
        means = {}
        for key in (*SCORES, 'same_class_boundary_absrel', 'postprocess_ms', 'oneformer_ms'):
            values = [row[key] for row in group if row[key] is not None]
            means[key] = float(np.mean(values)) if values else None
        summary.append(dict(method=method, images=len(group), **means, same_class_images=sum(r['same_class_pixels'] > 0 for r in group),
                            same_class_pixels=sum(r['same_class_pixels'] for r in group),
                            new_texture_jumps=sum(r['new_texture_jumps'] for r in group),
                            texture_pairs=sum(r['texture_pairs'] for r in group),
                            p95_postprocess_ms=float(np.percentile([r['postprocess_ms'] for r in group], 95)),
                            max_budget_error_m=max(r['budget_error_m'] for r in group)))
    return summary


def paired(rows, seed):
    lookup = {(r['index_zero_based'], r['method']): r for r in rows}
    ids = sorted({r['index_zero_based'] for r in rows})
    rng = np.random.default_rng(seed)
    comparisons = []
    for method in FEATURES:
        for metric in (*SCORES, 'same_class_boundary_absrel'):
            pairs = [(lookup[i, method][metric], lookup[i, BASE][metric]) for i in ids]
            delta = np.array([a - b for a, b in pairs if a is not None and b is not None])
            if not delta.size:
                continue
            lo, hi = np.percentile(delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(axis=1), [2.5, 97.5])
            improvement = delta > 0 if metric == 'delta1' else delta < 0
            comparisons.append(dict(method=method, reference=BASE, metric=metric, images=len(delta),
                                    mean_delta=float(delta.mean()), ci95_low=float(lo), ci95_high=float(hi),
                                    improved=int(improvement.sum()), tied=int((delta == 0).sum()),
                                    worsened=int((~improvement & (delta != 0)).sum())))
    return comparisons


def check_baseline(rows, archived):
    with archived.open(newline='', encoding='utf-8') as stream:
        prior = {int(r['index_zero_based']): r for r in csv.DictReader(stream) if r['method'] == BASE}
    for row in rows:
        if row['method'] == BASE:
            expected = prior.pop(row['index_zero_based'])
            np.testing.assert_allclose([row[k] for k in SCORES], [float(expected[k]) for k in SCORES], rtol=1e-10)
            if row['new_texture_jumps'] != int(expected['new_texture_jumps']):
                raise ValueError(f"Baseline texture check failed for NYU #{row['matlab_index']}")
    if prior:
        raise ValueError('Reproduction did not cover every archived baseline image')


def identity_for(exp, segmentation_config):
    cache = ROOT / segmentation_config['segmentation_cache']
    inputs = (Path(__file__), SEGMENTATION_CONFIG, RGB_PACKAGE / 'frozen_config.json',
              RGB_PACKAGE / f'{BASE}.joblib', cache / 'model.json', cache / 'development_manifest.json',
              Path(__file__).with_name('seg_refinement.py'), Path(__file__).with_name('run_direction_c_seg.py'))
    return exp.frozen_identity() | {path.relative_to(ROOT).as_posix(): sha256(path) for path in inputs}


def run_development(exp, output, segmentation_config, prior, verify_archive):
    output.mkdir(parents=True, exist_ok=False)
    checks = synthetic_checks()
    labels = np.array([[1, 1, 2, -1, 2, 2]], dtype=np.int16)
    np.testing.assert_allclose(distance_feature(boundary_distances(labels), 3), [[1/3, 0, 0, 1, 2/3, 1]])
    checks['boundary_feature_with_void'] = True
    write_json(output / 'synthetic_checks.json', checks)
    manifest = exp.read_manifest('development')
    masks, _ = load_seg(segmentation_config, 'development', exp.development)
    ids = exp.design['tuning_indices_zero_based']
    samples = sample_training(exp, ids, manifest, masks)
    selected, grid = choose_distance(exp, ids, prior, manifest, masks, samples)
    write_rows(output / 'development_grid.csv', grid)
    print(f'Frozen distance limits: {selected}', flush=True)
    full = np.ones(samples[2].shape, dtype=bool)
    models = {name: fit(exp, samples, full, name, selected[name]) for name in METHODS}
    digests = {}
    for method, model in models.items():
        path = output / f'{method}.joblib'
        joblib.dump(model, path, compress=3)
        digests[method] = sha256(path)
    frozen = dict(identity=identity_for(exp, segmentation_config), selection=selected, candidate_distance_limits_px=DISTANCE_LIMITS,
                  max_leaf_nodes=LEAVES, training_samples=len(samples[2]), training_images=len(ids),
                  inner_validation_indices=prior['selection']['inner_validation_indices'],
                  validation_indices=exp.design['validation_indices_zero_based'],
                  base_features=FEATURE_NAMES, model_sha256=digests, sklearn=sklearn.__version__,
                  update_fraction=exp.cfg['update_fraction'], same_class_band_px=SAME_CLASS_BAND_PX)
    write_json(output / 'frozen_config.json', frozen)
    rows = evaluate(exp, frozen['validation_indices'], manifest, masks, models, selected, 'validation')
    if verify_archive:
        check_baseline(rows, RGB_TABLES / 'validation_metrics.csv')
    comparison = summarize(rows)
    write_rows(output / 'validation_metrics.csv', rows)
    write_rows(output / 'validation_comparison.csv', comparison)
    write_json(output / 'validation_summary.json', dict(methods=comparison, paired=paired(rows, exp.cfg['seed'])))


def load_frozen(exp, package):
    frozen = read_json(package / 'frozen_config.json')
    prior = read_json(RGB_PACKAGE / 'frozen_config.json')
    if (prior['config'] != exp.cfg or prior['selection']['max_leaf_nodes'][BASE] != LEAVES
            or frozen['max_leaf_nodes'] != LEAVES or frozen['update_fraction'] != exp.cfg['update_fraction']
            or frozen['same_class_band_px'] != SAME_CLASS_BAND_PX
            or tuple(frozen['base_features']) != tuple(FEATURE_NAMES)
            or frozen['validation_indices'] != exp.design['validation_indices_zero_based']
            or frozen['inner_validation_indices'] != prior['selection']['inner_validation_indices']):
        raise ValueError('Frozen boundary-distance settings or development split differ.')
    models = {method: load_release_model(method, frozen, package) for method in FEATURES}
    base_package = package if (package / f'{BASE}.joblib').is_file() else RGB_PACKAGE
    models[BASE] = load_release_model(BASE, frozen, base_package)
    return frozen, models


def run_test(exp, output, segmentation_config, package, verify_archive):
    if output != package:
        output.mkdir(parents=True, exist_ok=False)
    elif (output / 'test_summary.json').exists() or not (output / 'validation_summary.json').is_file():
        raise ValueError('Testing in a training directory requires completed validation and a fresh test stage.')
    frozen, models = load_frozen(exp, package)
    manifest = exp.read_manifest('test')
    if sha256(Path(exp.dataset.file.filename)) != manifest['identity']['dataset_sha256']:
        raise ValueError('NYU dataset digest mismatch')
    masks, segmentation = load_seg(segmentation_config, 'test', exp.test)
    rows = evaluate(exp, exp.test.tolist(), manifest, masks, models, frozen['selection'], 'test')
    if verify_archive:
        check_baseline(rows, RGB_TABLES / 'test_metrics.csv')
    comparison = summarize(rows)
    if not all(row['images'] == 654 for row in comparison):
        raise ValueError('Incomplete official test')
    write_rows(output / 'test_metrics.csv', rows)
    write_rows(output / 'test_comparison.csv', comparison)
    write_json(output / 'test_summary.json', dict(methods=comparison, paired=paired(rows, exp.cfg['seed']),
        official_test_images=654, archived_baseline_matched=verify_archive, frozen_sha256=sha256(package / 'frozen_config.json'),
        oneformer={key: segmentation[key] for key in ('gpu', 'mean_ms', 'peak_allocated_mib', 'timing_scope')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('development', 'test', 'all'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--model-package', type=Path, default=MODEL_PACKAGE,
                        help='Frozen weights for the test stage. The all stage uses newly trained weights.')
    parser.add_argument('--verify-archive', action='store_true', help='Compare the RGB scores to the published table.')
    args = parser.parse_args()
    segmentation = yaml.safe_load(SEGMENTATION_CONFIG.read_text(encoding='utf-8'))
    exp = LearnedExperiment(ROOT / CONFIG)
    try:
        prior = read_json(RGB_PACKAGE / 'frozen_config.json')
        if prior['config'] != exp.cfg or prior['sklearn'] != sklearn.__version__:
            raise ValueError('The released RGB baseline settings or environment differ from the current experiment')
        if prior['selection']['max_leaf_nodes'][BASE] != LEAVES or exp.cfg['update_fraction'] != .5:
            raise ValueError('The capacity and update budget must match the existing learned baseline')
        with threadpool_limits(limits=exp.cfg['threads']):
            if args.stage in ('development', 'all'):
                run_development(exp, args.output.resolve(), segmentation, prior, args.verify_archive)
            if args.stage in ('test', 'all'):
                package = args.output if args.stage == 'all' else args.model_package
                run_test(exp, args.output.resolve(), segmentation, package.resolve(), args.verify_archive)
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()
