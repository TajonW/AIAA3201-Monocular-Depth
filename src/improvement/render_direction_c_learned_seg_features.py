"""Render paired success and failure cases for the feature selected on development data."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from threadpoolctl import threadpool_limits
import yaml

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .render_direction_c import panel
from .run_direction_c import ROOT, crop_masks, read_json
from .run_direction_c_learned_gate import CONFIG, CROP_SLICE, LearnedExperiment
from .run_direction_c_learned_seg_features import (BASE, MODEL_PACKAGE, FEATURES, SEGMENTATION_CONFIG,
    distance_feature, load_frozen, predict, prepare)
from .run_direction_c_seg import load_seg


def render(exp, index, method, manifest, masks, models, selected, output, delta, label):
    image = prepare(exp, index, manifest, masks, test=True)
    raw = image['raw']
    truth = image['truth']
    baseline, old_weight, _, _ = predict(exp, image, BASE, models[BASE], None)
    enhanced, new_weight, _, _ = predict(exp, image, method, models[method], selected[method])
    crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
    error_before, error_after = (np.abs(np.clip(depth[crop][valid].astype(np.float64), MIN_DEPTH, MAX_DEPTH) - gt) / gt
                                 for depth in (baseline, enhanced))
    gain = error_before - error_after
    np.testing.assert_allclose(-gain[boundary].mean(), delta, rtol=1e-10, atol=1e-12)
    direction = 1 if label == 'largest_gain' else -1
    score = np.zeros(valid.shape, np.float32)
    score[valid] = np.where(boundary, np.maximum(direction * gain, 0), 0)
    smooth = cv2.boxFilter(score, -1, (51, 51), normalize=False)
    row, column = np.unravel_index(smooth.argmax(), smooth.shape)
    row, column = int(row + crop[0].start), int(column + crop[1].start)
    left = int(np.clip(column - 105, 0, raw.shape[1] - 211))
    top = int(np.clip(row - 73, 0, raw.shape[0] - 147))
    roi = np.s_[top:top+147, left:left+211]
    gain_map = np.full(raw.shape, np.nan, np.float32)
    gain_map[crop][valid] = np.where(boundary, gain, np.nan)
    gates = [np.zeros(raw.shape, np.float32) for _ in range(2)]
    for gate, values in zip(gates, (old_weight, new_weight), strict=True):
        gate[CROP_SLICE][image['active']] = values
    gt_display = np.where(np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH), truth, np.nan)
    lo, hi = np.nanpercentile(np.stack((gt_display[roi], baseline[roi], enhanced[roi])), [2, 98])
    depth_style = dict(cmap='magma_r', vmin=lo, vmax=max(hi, lo + .05))
    values = np.abs(gain_map[roi][np.isfinite(gain_map[roi])])
    gain_limit = max(float(np.percentile(values, 98)), .001)

    figure = plt.figure(figsize=(13.3, 6.3), layout='constrained')
    grid = figure.add_gridspec(3, 4, height_ratios=(1, 1, .06))
    axes = [[figure.add_subplot(grid[r, c]) for c in range(4)] for r in range(2)]
    figure.suptitle(f'NYU #{index + 1} · {method.capitalize()} boundary feature ({selected[method]} px) · Boundary AbsRel Δ {delta:+.5f}',
                    fontsize=15)
    panel(axes[0][0], image['rgb'][roi], 'RGB crop')
    depth_view = panel(axes[0][1], gt_display[roi], 'Filled ground truth', **depth_style)
    panel(axes[0][2], baseline[roi], 'Existing learned selector', **depth_style)
    panel(axes[0][3], enhanced[roi], f'Selector with {method} feature', **depth_style)
    proximity = 1 - distance_feature(image['distances'][method][roi], selected[method])
    panel(axes[1][0], proximity, f'{method.capitalize()} boundary proximity', cmap='viridis', vmin=0, vmax=1)
    panel(axes[1][1], gates[0][roi], 'Existing selector weight', cmap='viridis', vmin=0, vmax=1)
    weight_view = panel(axes[1][2], gates[1][roi], 'New selector weight', cmap='viridis', vmin=0, vmax=1)
    gain_view = panel(axes[1][3], gain_map[roi], 'Boundary AbsRel gain', cmap='RdBu', vmin=-gain_limit, vmax=gain_limit)
    figure.colorbar(depth_view, cax=figure.add_subplot(grid[2, :2]), orientation='horizontal', label='Depth (m)')
    figure.colorbar(weight_view, cax=figure.add_subplot(grid[2, 2]), orientation='horizontal', label='Proximity or weight')
    figure.colorbar(gain_view, cax=figure.add_subplot(grid[2, 3]), orientation='horizontal', label='Positive = lower error')
    path = output / f'nyu_{index+1:04d}_{label}.png'
    figure.savefig(path, dpi=185)
    plt.close(figure)
    return dict(matlab_index=index + 1, method=method, boundary_absrel_delta=delta, figure=path.name,
                roi_xyxy_exclusive=[left, top, left+211, top+147])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/tables/direction_c_learned_seg_features')
    parser.add_argument('--model-package', type=Path, default=MODEL_PACKAGE)
    parser.add_argument('--validation-dir', type=Path, help='Validation tables when evaluating a separate frozen package.')
    parser.add_argument('--figures', type=Path, default=ROOT / 'outputs/figures/direction_c_learned_seg_features')
    args = parser.parse_args()
    segmentation = yaml.safe_load(SEGMENTATION_CONFIG.read_text(encoding='utf-8'))
    exp = LearnedExperiment(ROOT / CONFIG)
    try:
        frozen, models = load_frozen(exp, args.model_package)
        frozen_digest = sha256(args.model_package / 'frozen_config.json')
        if read_json(args.run_dir / 'test_summary.json')['frozen_sha256'] != frozen_digest:
            raise ValueError('Figures require the completed test with the same frozen settings')
        validation_dir = args.validation_dir or args.run_dir
        validation = read_json(validation_dir / 'validation_summary.json')['methods']
        method = min((r for r in validation if r['method'] in FEATURES), key=lambda r: r['boundary_absrel'])['method']
        with (args.run_dir / 'test_metrics.csv').open(newline='', encoding='utf-8') as stream:
            metrics = {(int(r['index_zero_based']), r['method']): float(r['boundary_absrel'])
                       for r in csv.DictReader(stream) if r['boundary_absrel']}
        deltas = [(metrics[index, method] - metrics[index, BASE], index) for index in exp.test.tolist()
                  if (index, method) in metrics and (index, BASE) in metrics]
        manifest = exp.read_manifest('test')
        masks, _ = load_seg(segmentation, 'test', exp.test)
        args.figures.mkdir(parents=True, exist_ok=False)
        with threadpool_limits(limits=exp.cfg['threads']):
            cases = [render(exp, index, method, manifest, masks, models, frozen['selection'], args.figures, delta, label)
                     for label, (delta, index) in zip(('largest_gain','largest_regression'), (min(deltas),max(deltas)), strict=True)]
        write_json(args.figures / 'figure_cases.json', dict(selection='Lowest boundary AbsRel among augmented methods on 195 development-validation images; test extremes are illustrative.', cases=cases))
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()
