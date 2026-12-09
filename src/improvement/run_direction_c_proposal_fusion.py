"""Compare RGB and segmentation proposals at the same per-image depth update budget."""

import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.apply_learned_gate import MODEL_PACKAGE as RGB_PACKAGE, load_release_model
from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .edge_refinement import guided_filter, mix
from .learned_gate import apply_weights, budget_weights, gate_features, gradient, synthetic_checks
from .rgb_edge_agreement import depth_jumps, texture_opportunities
from .run_direction_c import ROOT, boundary_weights, crop_masks, grayscale, read_json, region_mean, relative_errors, write_rows
from .run_direction_c_learned_gate import CROP_SLICE
from .run_direction_c_learned_seg_proposals import MODEL_PACKAGE as PROPOSAL_PACKAGE
from .run_direction_c_learned_seg_proposals import Proposal, ProposalExperiment, load_frozen
from .run_direction_c_rgb_agreement import SCORES, all_scores
from .run_direction_c_seg import load_seg
from .seg_refinement import distance_from_boundary, label_boundaries


ARMS = {'rgb': ('rgb',), 'rgb_semantic': ('rgb', 'semantic'), 'rgb_instance': ('rgb', 'instance'),
        'rgb_semantic_instance': ('rgb', 'semantic', 'instance')}
SOURCES = ARMS['rgb_semantic_instance']
BASE_MODEL = 'learned_no_confidence'
OUTPUT = ROOT / 'outputs/improvement/direction_c_proposal_fusion_v1'
RGB_TABLES = ROOT / 'results/tables/direction_c_learned_gate'


def rgb_proposal(exp, rgb, raw, index, test):
    gray = grayscale(rgb)
    weights = boundary_weights(raw, exp.depth_cfg)
    params = exp.filter
    full = mix(raw, guided_filter(gray, raw, params['radius'], params['epsilon']), params['alpha'], weights)
    if test:
        reference = np.load(exp.rgb_run / f'test_refined_depth/{index:06d}.npy', allow_pickle=False)
        np.testing.assert_array_equal(full, reference)
    active = (weights[CROP_SLICE] > 0) & (raw[CROP_SLICE] > 0)
    delta = (full[CROP_SLICE] - raw[CROP_SLICE])[active]
    features = gate_features(raw, full, gray, weights, CROP_SLICE, active, gradient(gray))
    return Proposal(full, active, delta, features, 0., 0.)


def dense_maps(proposals, models):
    shape = proposals['rgb'].active.shape
    scores = np.full((len(SOURCES), *shape), -np.inf, dtype=np.float64)
    deltas = np.zeros(scores.shape, dtype=np.float32)
    for slot, source in enumerate(SOURCES):
        proposal = proposals[source]
        if proposal.active.any():
            scores[slot][proposal.active] = models[source].predict(proposal.features)
            deltas[slot][proposal.active] = proposal.delta
    return scores, deltas


def winners(scores, deltas, sources):
    index = [SOURCES.index(source) for source in sources]
    best = np.argmax(scores[index], axis=0)
    chosen = np.asarray(index)[best]
    winner_score = np.take_along_axis(scores, chosen[None], axis=0)[0]
    active = np.isfinite(winner_score)
    delta = np.take_along_axis(deltas, chosen[None], axis=0)[0][active]
    return active, delta, winner_score[active], chosen[active]


def apply_arm(raw, scores, deltas, sources, budget, ramp):
    active, delta, chosen_scores, source_ids = winners(scores, deltas, sources)
    available = float(np.abs(delta).sum(dtype=np.float64))
    fallback = budget > available + 1e-7
    if fallback:
        active, delta, chosen_scores, source_ids = winners(scores, deltas, ('rgb',))
        available = float(np.abs(delta).sum(dtype=np.float64))
    fraction = min(budget / available, 1.) if available else 0.
    weights = budget_weights(chosen_scores, delta, fraction, ramp)
    fused, mass = apply_weights(raw, CROP_SLICE, active, delta, weights)
    if abs(mass-budget) > max(.0002, budget*.00002):
        raise ValueError(f'Image budget mismatch: {mass} vs {budget}')
    changes = np.abs(fused[CROP_SLICE][active] - raw[CROP_SLICE][active])
    source_mass = {name: float(changes[source_ids == i].sum(dtype=np.float64)) for i, name in enumerate(SOURCES)}
    return fused, mass, source_mass, fallback


def evaluate(exp, ids, masks, models, stage):
    rows = []
    test = stage == 'test'
    for order, index in enumerate(ids, 1):
        rgb, truth, raw, labels, compute, proposals, gray_gradient = exp.prepare(index, masks, test=test)
        proposals['rgb'] = rgb_proposal(exp, rgb, raw, index, test)
        scores, deltas = dense_maps(proposals, models)
        budget = float(np.abs(proposals['rgb'].delta).sum(dtype=np.float64)) * exp.cfg['update_fraction']
        crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
        things = np.where(labels['instance'] >= 150, labels['instance'], -1)
        same_class = label_boundaries(things, labels['semantic'])
        subset = (distance_from_boundary(same_class)[crop][valid] <= exp.segmentation['contour_band_px']) & boundary
        cfg = exp.cfg
        ratio = cfg['depth_jump_ratio']
        texture = texture_opportunities(truth[crop], valid, gray_gradient[crop], np.clip(raw[crop], MIN_DEPTH, MAX_DEPTH),
                                        cfg['flat_truth_relative_range'], ratio, cfg['texture_gradient_percentile'])
        texture_count = sum(int(pair.sum()) for pair in texture)
        for method, sources in ARMS.items():
            depth, mass, by_source, fallback = apply_arm(raw, scores, deltas, sources, budget, cfg['ramp_fraction'])
            errors = relative_errors(depth, crop, valid, gt)
            clipped = np.clip(depth[crop], MIN_DEPTH, MAX_DEPTH)
            jumps = sum(int((a & b).sum()) for a, b in zip(texture, depth_jumps(clipped, ratio), strict=True))
            rows.append(dict(index_zero_based=index, matlab_index=index+1, method=method,
                **all_scores(depth, truth, crop, valid, boundary, gt),
                same_class_boundary_absrel=region_mean(errors, subset), same_class_pixels=int(subset.sum()),
                new_texture_jumps=jumps, texture_pairs=texture_count, target_m=budget, applied_update_m=mass,
                **{f'{source}_update_m': value for source, value in by_source.items()},
                budget_error_m=abs(mass-budget), fallback_to_rgb=fallback, oneformer_ms=compute['ms'] if len(sources)>1 else 0.))
        if order % 50 == 0 or order == len(ids):
            print(f'{stage}: {order}/{len(ids)} images', flush=True)
    return rows


def verify_rgb(rows, archived):
    with archived.open(newline='', encoding='utf-8') as stream:
        prior = {int(row['index_zero_based']): row for row in csv.DictReader(stream) if row['method'] == BASE_MODEL}
    for row in rows:
        if row['method'] == 'rgb':
            expected = prior.pop(row['index_zero_based'])
            np.testing.assert_allclose([row[key] for key in (*SCORES, 'applied_update_m')],
                                       [float(expected[key]) for key in (*SCORES, 'applied_update_m')], rtol=1e-10, atol=1e-12)
            if row['new_texture_jumps'] != int(expected['new_texture_jumps']):
                raise ValueError('The replayed RGB texture count does not match its archive.')
    if prior:
        raise ValueError('Some archived RGB results are missing.')


def summarize(rows, seed):
    summary = []
    by_image = {(row['index_zero_based'], row['method']): row for row in rows}
    ids = sorted({row['index_zero_based'] for row in rows})
    rng = np.random.default_rng(seed)
    comparisons = []
    for method in ARMS:
        group = [by_image[index, method] for index in ids]
        means = {}
        for key in (*SCORES, 'same_class_boundary_absrel', 'oneformer_ms', 'applied_update_m'):
            values = [row[key] for row in group if row[key] is not None]
            means[key] = float(np.mean(values)) if values else None
        source_mass = {source: sum(row[f'{source}_update_m'] for row in group) for source in SOURCES}
        total = sum(source_mass.values())
        summary.append(dict(method=method, images=len(group), **means,
            source_budget_share={source: value/total if total else 0. for source, value in source_mass.items()},
            same_class_images=sum(row['same_class_pixels']>0 for row in group),
            same_class_pixels=sum(row['same_class_pixels'] for row in group),
            new_texture_jumps=sum(row['new_texture_jumps'] for row in group),
            fallback_images=sum(row['fallback_to_rgb'] for row in group),
            max_budget_error_m=max(row['budget_error_m'] for row in group)))
        if method == 'rgb':
            continue
        for key in (*SCORES, 'same_class_boundary_absrel'):
            valid = [(r[key], by_image[r['index_zero_based'], 'rgb'][key]) for r in group if r[key] is not None]
            delta = np.array([a-b for a,b in valid if b is not None])
            if delta.size:
                ci = np.percentile(delta[rng.integers(len(delta), size=(2000,len(delta)))].mean(axis=1), [2.5,97.5])
                wins = delta > 0 if key=='delta1' else delta < 0
                comparisons.append(dict(method=method, reference='rgb', metric=key, images=len(delta),
                    delta=float(delta.mean()), ci95_low=float(ci[0]), ci95_high=float(ci[1]), improved=int(wins.sum()),
                    tied=int((delta==0).sum()), worsened=int((~wins & (delta!=0)).sum())))
    return summary, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--proposal-package', type=Path, default=PROPOSAL_PACKAGE)
    parser.add_argument('--rgb-package', type=Path, default=RGB_PACKAGE)
    parser.add_argument('--verify-archive', action='store_true',
                        help='Compare against the archived candidates and RGB scores.')
    args = parser.parse_args()
    exp = ProposalExperiment(args.output, args.verify_archive)
    try:
        _, models = load_frozen(exp, args.proposal_package)
        rgb_frozen = read_json(args.rgb_package / 'frozen_config.json')
        if rgb_frozen['config'] != exp.cfg:
            raise ValueError('The RGB model and proposal models must share the same update settings.')
        models['rgb'] = load_release_model(BASE_MODEL, rgb_frozen, args.rgb_package)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'synthetic_checks.json', synthetic_checks())
        write_json(args.output / 'frozen_config.json', dict(arms=ARMS, common_budget_fraction_of_full_rgb=.5,
            winner='Highest predicted AbsRel gain for a full proposal; RGB wins exact ties, then semantic.',
            budget_fallback='Use the original RGB candidates if the selected proposals cannot reach the budget.',
            rgb_frozen_sha256=sha256(args.rgb_package / 'frozen_config.json'),
            segmentation_frozen_sha256=sha256(args.proposal_package / 'frozen_config.json'),
            script_sha256=sha256(Path(__file__))))
        with threadpool_limits(limits=exp.cfg['threads']):
            for stage, split, expected_ids, ids in (
                    ('validation', 'development', exp.development, exp.design['validation_indices_zero_based']),
                    ('test', 'test', exp.test, exp.test.tolist())):
                masks, inference = load_seg(exp.segmentation, split, expected_ids)
                if stage == 'test' and sha256(Path(exp.dataset.file.filename)) != read_json(exp.baseline / 'manifest.json')['dataset_sha256']:
                    raise ValueError('NYU dataset hash changed.')
                rows = evaluate(exp, ids, masks, models, stage)
                if args.verify_archive:
                    verify_rgb(rows, RGB_TABLES / f'{stage}_metrics.csv')
                summary, comparisons = summarize(rows, exp.cfg['seed'])
                write_rows(args.output / f'{stage}_metrics.csv', rows)
                table = []
                for row in summary:
                    columns = {key: value for key, value in row.items() if key != 'source_budget_share'}
                    columns.update({f'{source}_budget_share': share for source, share in row['source_budget_share'].items()})
                    table.append(columns)
                write_rows(args.output / f'{stage}_comparison.csv', table)
                write_json(args.output / f'{stage}_summary.json', dict(images=len(ids), methods=summary, paired=comparisons,
                    rgb_archive_reproduced=args.verify_archive,
                    oneformer={key:inference[key] for key in ('gpu','mean_ms','peak_allocated_mib','timing_scope')}))
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()
