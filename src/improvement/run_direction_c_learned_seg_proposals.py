"""Learn which semantic and instance depth proposals to apply under matched budgets."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import yaml

from scripts.apply_learned_gate import MODEL_PACKAGE as RGB_PACKAGE, load_release_model
from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .learned_gate import FEATURE_NAMES, apply_weights, budget_weights, gains, gate_features, gradient, synthetic_checks
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, relative_errors, write_rows
from .run_direction_c_learned_gate import CONFIG, CROP_SLICE
from .run_direction_c_rgb_agreement import SCORES, Experiment, all_scores
from .run_direction_c_seg import load_seg
from .seg_refinement import distance_from_boundary, label_boundaries, local_regions, refine, regional_candidates


SOURCES = ('semantic', 'instance')
METHODS = ('baseline', *(f'{source}_{mode}' for source in SOURCES for mode in ('full', 'uniform', 'learned')))
SEGMENTATION_CONFIG = ROOT / 'configs/direction_c_seg.yaml'
DEFAULT_OUTPUT = ROOT / 'outputs/improvement/direction_c_learned_seg_proposals_v1'
MODEL_PACKAGE = ROOT / 'models/learned_seg_proposals'
SEGMENTATION_TABLES = ROOT / 'results/tables/direction_c_seg'


@dataclass
class Proposal:
    full: np.ndarray
    active: np.ndarray
    delta: np.ndarray
    features: np.ndarray
    proposal_ms: float
    feature_ms: float


class ProposalExperiment(Experiment):
    def __init__(self, output, verify_archive=False):
        super().__init__(ROOT / CONFIG, output)
        self.verify_archive = verify_archive
        self.segmentation = yaml.safe_load(SEGMENTATION_CONFIG.read_text(encoding='utf-8'))
        self.seg_run = ROOT / self.segmentation['output_dir']
        segmentation_frozen = read_json(SEGMENTATION_TABLES / 'frozen_config.json')
        self.parameters = segmentation_frozen['selection']
        if self.segmentation != segmentation_frozen['settings'] or self.cfg['update_fraction'] != .5:
            raise ValueError('Expected the original segmentation settings and 50% modified-depth budget.')
        prior_gate = read_json(RGB_PACKAGE / 'frozen_config.json')
        if self.cfg != prior_gate['config'] or sklearn.__version__ != prior_gate['sklearn']:
            raise ValueError('Expected the released gate settings and scikit-learn version.')
        self.inner = prior_gate['selection']['inner_validation_indices']
        cache = ROOT / self.segmentation['segmentation_cache']
        frozen_inputs = (SEGMENTATION_CONFIG, SEGMENTATION_TABLES / 'frozen_config.json',
                         RGB_PACKAGE / 'frozen_config.json', cache / 'development_manifest.json',
                         cache / 'model.json', Path(__file__), Path(__file__).with_name('seg_refinement.py'),
                         Path(__file__).with_name('learned_gate.py'), Path(__file__).with_name('uncertainty_refinement.py'))
        self.identity.update({path.relative_to(ROOT).as_posix(): sha256(path) for path in frozen_inputs})

    def prepare(self, index, read_segmentation, test=False):
        rgb, truth = self.dataset.get(index)
        raw = self.depth(index, test)
        masks, compute = read_segmentation(index)
        start = perf_counter()
        weights = boundary_weights(raw, self.depth_cfg)
        weight_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        gray = grayscale(rgb)
        gradient_rgb = gradient(gray)
        gray_ms = (perf_counter() - start) * 1000
        proposals = {}
        for source in SOURCES:
            labels = masks[source]
            params = self.parameters[source]
            start = perf_counter()
            band, interior = local_regions(raw, labels, weights, self.segmentation['contour_band_px'],
                                           self.segmentation['interior_distance_px'])
            candidates = regional_candidates(raw, labels, band, interior, params['radius'], self.segmentation['min_samples'])
            full = refine(raw, weights, candidates, params['alpha'])
            active = full[CROP_SLICE] != raw[CROP_SLICE]
            delta = (full[CROP_SLICE] - raw[CROP_SLICE])[active]
            proposal_ms = weight_ms + (perf_counter() - start) * 1000
            if test and self.verify_archive:
                saved = np.load(self.seg_run / source / f'{index:06d}.npy', allow_pickle=False)
                np.testing.assert_array_equal(full, saved)
            start = perf_counter()
            features = gate_features(raw, full, gray, weights, CROP_SLICE, active, gradient_rgb)
            proposals[source] = Proposal(full, active, delta, features, proposal_ms,
                                         gray_ms + (perf_counter() - start) * 1000)
        return rgb, truth, raw, masks, compute, proposals, gradient_rgb[2]


def apply_budget(exp, raw, proposal, model=None):
    start = perf_counter()
    fraction = exp.cfg['update_fraction']
    elapsed_before = proposal.proposal_ms
    if model is None:
        coefficients = np.full(proposal.delta.shape, fraction, dtype=np.float32)
    else:
        scores = model.predict(proposal.features) if proposal.features.size else np.empty(0)
        coefficients = budget_weights(scores, proposal.delta, fraction, exp.cfg['ramp_fraction'])
        elapsed_before += proposal.feature_ms
    refined, mass = apply_weights(raw, CROP_SLICE, proposal.active, proposal.delta, coefficients)
    elapsed = elapsed_before + (perf_counter() - start) * 1000
    target = np.abs(proposal.delta).sum(dtype=np.float64) * fraction
    if abs(mass - target) > max(.0002, target * .00002):
        raise ValueError(f'Budget differs from its target: {mass} vs {target}')
    return refined, coefficients, mass, elapsed


def sample_training(exp, ids, masks):
    rng = {source: np.random.default_rng(exp.cfg['seed']) for source in SOURCES}
    samples = {source: ([], [], [], []) for source in SOURCES}
    for order, index in enumerate(ids, 1):
        _, truth, raw, _, _, proposals, _ = exp.prepare(index, masks)
        for source, proposal in proposals.items():
            gt = truth[CROP_SLICE][proposal.active]
            eligible = np.flatnonzero(np.isfinite(gt) & (gt > MIN_DEPTH) & (gt < MAX_DEPTH))
            count = min(len(eligible), exp.cfg['samples_per_image'])
            if count:
                sample = rng[source].choice(eligible, count, replace=False)
                features, target, groups, weights = samples[source]
                features.append(proposal.features[sample])
                original = raw[CROP_SLICE][proposal.active][sample]
                updated = proposal.full[CROP_SLICE][proposal.active][sample]
                target.append(gains(original, updated, gt[sample]))
                groups.append(np.full(count, index))
                weights.append(np.full(count, exp.cfg['samples_per_image'] / count))
        if order % 100 == 0 or order == len(ids):
            print(f'Sampled {order}/{len(ids)} training images', flush=True)
    return {source: tuple(np.concatenate(values) for values in columns) for source, columns in samples.items()}


def fit(exp, samples, keep, leaves):
    values, target, _, weights = samples
    cfg = exp.cfg
    model = HistGradientBoostingRegressor(max_leaf_nodes=leaves, max_iter=cfg['max_iter'], learning_rate=cfg['learning_rate'],
        min_samples_leaf=cfg['min_samples_leaf'], l2_regularization=cfg['l2_regularization'], early_stopping=False,
        random_state=cfg['seed'])
    return model.fit(values[keep], target[keep], sample_weight=weights[keep])


def choose_models(exp, samples, masks):
    candidates = {}
    choices = exp.cfg['max_leaf_nodes']
    for source in SOURCES:
        train = ~np.isin(samples[source][2], exp.inner)
        for leaves in choices:
            candidates[source, leaves] = fit(exp, samples[source], train, leaves)
    scores = {key: [] for key in candidates}
    for order, index in enumerate(exp.inner, 1):
        _, truth, raw, _, _, proposals, _ = exp.prepare(index, masks)
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        for (source, leaves), model in candidates.items():
            refined, _, _, _ = apply_budget(exp, raw, proposals[source], model)
            if boundary.any():
                scores[source, leaves].append(region_mean(relative_errors(refined, crop, valid, gt), boundary))
        if order % 40 == 0:
            print(f'Leaf selection: {order}/{len(exp.inner)} internal validation images', flush=True)
    means = {key: float(np.mean(values)) for key, values in scores.items()}
    selected = {source: min(choices, key=lambda leaves: (means[source, leaves], leaves)) for source in SOURCES}
    rows = [dict(source=source, max_leaf_nodes=leaves, images=len(scores[source, leaves]),
                 boundary_absrel=means[source, leaves], selected=selected[source] == leaves) for source, leaves in scores]
    return selected, rows


def evaluate(exp, ids, masks, models, stage):
    rows = []
    for order, index in enumerate(ids, 1):
        _, truth, raw, labels, compute, proposals, rgb_gradient = exp.prepare(index, masks, test=stage == 'test')
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        thing = np.where(labels['instance'] >= 150, labels['instance'], -1)
        same_class = label_boundaries(thing, labels['semantic'])
        subset = (distance_from_boundary(same_class)[crop][valid] <= exp.segmentation['contour_band_px']) & boundary
        cfg = exp.cfg
        ratio = cfg['depth_jump_ratio']
        texture = texture_opportunities(truth[crop], valid, rgb_gradient[crop], np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH),
                                        cfg['flat_truth_relative_range'], ratio, cfg['texture_gradient_percentile'])
        texture_count = sum(int(mask.sum()) for mask in texture)
        views = [('baseline', raw, 0., 0., 0., 0, 0.)]
        for source, proposal in proposals.items():
            available = float(np.abs(proposal.delta).sum(dtype=np.float64))
            covered = int((proposal.active[valid] & boundary).sum())
            views.append((f'{source}_full', proposal.full, available, 0., proposal.proposal_ms, covered, compute['ms']))
            for suffix, model in (('uniform', None), ('learned', models[source])):
                updated, _, mass, elapsed = apply_budget(exp, raw, proposal, model)
                if not np.array_equal(updated[crop][~proposal.active], raw[crop][~proposal.active]):
                    raise ValueError(f'Update escaped its proposal area in NYU #{index + 1}.')
                views.append((f'{source}_{suffix}', updated, mass, abs(mass - .5 * available), elapsed, covered, compute['ms']))
        for name, depth, mass, budget_error, elapsed, covered, seg_ms in views:
            errors = relative_errors(depth, crop, valid, gt)
            jumps = sum(int((a & b).sum()) for a, b in zip(texture, depth_jumps(np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH), ratio), strict=True))
            rows.append(dict(index_zero_based=index, matlab_index=index+1, method=name,
                             **all_scores(depth, truth, crop, valid, boundary, gt),
                             same_class_boundary_absrel=region_mean(errors, subset), same_class_pixels=int(subset.sum()),
                             covered_boundary_pixels=covered, applied_update_m=mass, budget_error_m=budget_error,
                             new_texture_jumps=jumps, texture_pairs=texture_count, postprocess_ms=elapsed, oneformer_ms=seg_ms))
        if order % 50 == 0 or order == len(ids):
            print(f'{stage}: {order}/{len(ids)} images', flush=True)
    return rows


def summarize(rows):
    summary = []
    for method in METHODS:
        group = [row for row in rows if row['method'] == method]
        means = {}
        for key in (*SCORES, 'same_class_boundary_absrel', 'applied_update_m', 'postprocess_ms', 'oneformer_ms'):
            values = [row[key] for row in group if row[key] is not None]
            means[key] = float(np.mean(values)) if values else None
        summary.append(dict(method=method, images=len(group), **means,
            covered_boundary_pixels=sum(r['covered_boundary_pixels'] for r in group), boundary_pixels=sum(r['boundary_pixels'] for r in group),
            same_class_pixels=sum(r['same_class_pixels'] for r in group), same_class_images=sum(r['same_class_pixels'] > 0 for r in group),
            new_texture_jumps=sum(r['new_texture_jumps'] for r in group), texture_pairs=sum(r['texture_pairs'] for r in group),
            max_budget_error_m=max(r['budget_error_m'] for r in group)))
    return summary


def paired(rows, seed):
    lookup = {(row['index_zero_based'], row['method']): row for row in rows}
    ids = sorted({row['index_zero_based'] for row in rows})
    rng = np.random.default_rng(seed)
    results = []
    for source in SOURCES:
        for key in (*SCORES, 'same_class_boundary_absrel'):
            pairs = [(lookup[i, f'{source}_learned'][key], lookup[i, f'{source}_uniform'][key]) for i in ids]
            delta = np.array([a-b for a,b in pairs if a is not None and b is not None])
            if delta.size:
                bootstrap = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(axis=1)
                lo, hi = np.percentile(bootstrap, [2.5, 97.5])
                better = delta > 0 if key == 'delta1' else delta < 0
                results.append(dict(source=source, metric=key, images=len(delta), mean_delta=float(delta.mean()),
                                    ci95_low=float(lo), ci95_high=float(hi), improved=int(better.sum()),
                                    tied=int((delta == 0).sum()), worsened=int((~better & (delta != 0)).sum())))
    return results


def verify_archived_arms(exp, rows):
    names = {'baseline': 'baseline', 'semantic_full': 'semantic', 'instance_full': 'instance'}
    with (SEGMENTATION_TABLES / 'test_metrics.csv').open(newline='', encoding='utf-8') as stream:
        reference = {(int(row['index_zero_based']), row['method']): row for row in csv.DictReader(stream)}
    for row in rows:
        if row['method'] in names:
            archived = reference[row['index_zero_based'], names[row['method']]]
            np.testing.assert_allclose([row[k] for k in SCORES], [float(archived[k]) for k in SCORES], rtol=1e-10, atol=1e-12)


def write_evaluation(exp, rows, stage, **metadata):
    comparison = summarize(rows)
    write_rows(exp.output / f'{stage}_metrics.csv', rows)
    write_rows(exp.output / f'{stage}_comparison.csv', comparison)
    write_json(exp.output / f'{stage}_summary.json', dict(methods=comparison, paired=paired(rows, exp.cfg['seed']), **metadata))


def development(exp):
    exp.output.mkdir(parents=True, exist_ok=False)
    write_json(exp.output / 'synthetic_checks.json', synthetic_checks())
    masks, _ = load_seg(exp.segmentation, 'development', exp.development)
    train = exp.design['tuning_indices_zero_based']
    validation = exp.design['validation_indices_zero_based']
    if len(set(exp.inner)) != 120 or not set(exp.inner).issubset(train):
        raise ValueError('Unexpected internal development split.')
    samples = sample_training(exp, train, masks)
    selected, grid = choose_models(exp, samples, masks)
    write_rows(exp.output / 'development_grid.csv', grid)
    print(f'Frozen leaf limits: {selected}', flush=True)
    models, hashes, sampling = {}, {}, {}
    for source, data in samples.items():
        _, target, groups, _ = data
        models[source] = fit(exp, data, np.ones(len(target), dtype=bool), selected[source])
        path = exp.output / f'{source}.joblib'
        joblib.dump(models[source], path, compress=3)
        hashes[source] = sha256(path)
        sampling[source] = dict(pixels=len(target), images=len(set(groups)), positive_gain=int((target > 0).sum()),
                                negative_gain=int((target < 0).sum()), tied_gain=int((target == 0).sum()))
    write_json(exp.output / 'frozen_config.json', dict(identity=exp.identity, sklearn=sklearn.__version__,
        selection=selected, segmentation_parameters=exp.parameters, config=exp.cfg, features=FEATURE_NAMES,
        training_indices=train, internal_validation_indices=exp.inner, validation_indices=validation,
        sampling=sampling, model_sha256=hashes))
    write_evaluation(exp, evaluate(exp, validation, masks, models, 'validation'), 'validation')


def load_frozen(exp, package):
    frozen = read_json(package / 'frozen_config.json')
    if (frozen['config'] != exp.cfg or frozen['segmentation_parameters'] != exp.parameters
            or tuple(frozen['features']) != tuple(FEATURE_NAMES)
            or frozen['training_indices'] != exp.design['tuning_indices_zero_based']
            or frozen['validation_indices'] != exp.design['validation_indices_zero_based']
            or frozen['internal_validation_indices'] != exp.inner):
        raise ValueError('The frozen proposal model does not match the experiment settings or development split.')
    return frozen, {name: load_release_model(name, frozen, package) for name in SOURCES}


def test(exp, package):
    if exp.output != package:
        exp.output.mkdir(parents=True, exist_ok=False)
    elif (exp.output / 'test_summary.json').exists() or not (exp.output / 'validation_summary.json').is_file():
        raise ValueError('Testing in a training directory requires completed validation and a fresh test stage.')
    _, models = load_frozen(exp, package)
    baseline = read_json(exp.baseline / 'manifest.json')
    if sha256(Path(exp.dataset.file.filename)) != baseline['dataset_sha256']:
        raise ValueError('NYU dataset hash changed.')
    masks, inference = load_seg(exp.segmentation, 'test', exp.test)
    rows = evaluate(exp, exp.test.tolist(), masks, models, 'test')
    if len(rows) != 654 * len(METHODS):
        raise ValueError('Incomplete official test.')
    if exp.verify_archive:
        verify_archived_arms(exp, rows)
    write_evaluation(exp, rows, 'test', official_test_images=654, archived_full_proposals_matched=exp.verify_archive,
        archived_reference_metrics_matched=exp.verify_archive, frozen_sha256=sha256(package / 'frozen_config.json'),
        oneformer={key: inference[key] for key in ('gpu', 'mean_ms', 'peak_allocated_mib', 'timing_scope')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('development', 'test', 'all'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--model-package', type=Path, default=MODEL_PACKAGE,
                        help='Frozen weights for the test stage. The all stage uses newly trained weights.')
    parser.add_argument('--verify-archive', action='store_true',
                        help='Compare against the archived full segmentation candidates and scores.')
    args = parser.parse_args()
    exp = ProposalExperiment(args.output.resolve(), args.verify_archive)
    try:
        with threadpool_limits(limits=exp.cfg['threads']):
            if args.stage in ('development', 'all'):
                development(exp)
            if args.stage in ('test', 'all'):
                test(exp, exp.output if args.stage == 'all' else args.model_package.resolve())
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()
