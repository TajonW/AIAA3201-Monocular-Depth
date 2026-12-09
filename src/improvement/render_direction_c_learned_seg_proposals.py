"""Show the best and worst paired boundary changes for both proposal sources."""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from threadpoolctl import threadpool_limits

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from src.monocular.run_framewise import sha256, write_json
from .render_direction_c import panel
from .run_direction_c import ROOT, crop_masks, read_json, relative_errors
from .run_direction_c_learned_gate import CROP_SLICE
from .run_direction_c_learned_seg_proposals import MODEL_PACKAGE, SOURCES, ProposalExperiment, apply_budget, load_frozen
from .run_direction_c_seg import load_seg


def render(exp, masks, source, model, index, delta, label, directory):
    rgb, truth, raw, _, _, proposals, _ = exp.prepare(index, masks, test=True)
    proposal = proposals[source]
    uniform, uniform_weights, _, _ = apply_budget(exp, raw, proposal)
    learned, learned_weights, _, _ = apply_budget(exp, raw, proposal, model)
    crop, valid, boundary, gt = crop_masks(truth, exp.depth_cfg)
    gain = relative_errors(uniform, crop, valid, gt) - relative_errors(learned, crop, valid, gt)
    np.testing.assert_allclose(-gain[boundary].mean(), delta, atol=1e-12, rtol=1e-10)
    direction = 1 if label == 'best' else -1
    score = np.zeros(valid.shape, np.float32)
    score[valid] = np.where(boundary, np.maximum(direction * gain, 0), 0)
    window = cv2.boxFilter(score, -1, (51, 51), normalize=False)
    row, col = np.unravel_index(window.argmax(), score.shape)
    top = int(np.clip(row + crop[0].start - 73, 0, 333))
    left = int(np.clip(col + crop[1].start - 105, 0, 429))
    roi = np.s_[top:top+147, left:left+211]
    gain_map = np.full(raw.shape, np.nan, np.float32)
    gain_map[crop][valid] = np.where(boundary, gain, np.nan)
    weights = [np.zeros(raw.shape, np.float32) for _ in range(2)]
    for weight, values in zip(weights, (uniform_weights, learned_weights), strict=True):
        weight[CROP_SLICE][proposal.active] = values
    truth_display = np.where(np.isfinite(truth) & (truth > MIN_DEPTH) & (truth < MAX_DEPTH), truth, np.nan)
    lo, hi = np.nanpercentile(np.stack((truth_display[roi], uniform[roi], learned[roi])), [2, 98])
    depth_style = dict(cmap='magma_r', vmin=lo, vmax=max(hi, lo+.05))
    proposal_delta = (proposal.full-raw)[roi]
    proposal_limit = max(.01, float(np.abs(proposal_delta).max()))
    finite = gain_map[roi][np.isfinite(gain_map[roi])]
    gain_limit = max(.001, float(np.percentile(np.abs(finite), 98)))

    figure = plt.figure(figsize=(13.3, 6.3), layout='constrained')
    grid = figure.add_gridspec(3, 4, height_ratios=(1, 1, .06))
    axes = [[figure.add_subplot(grid[r, c]) for c in range(4)] for r in range(2)]
    figure.suptitle(f'NYU #{index+1} · {source.capitalize()} proposals · Learned vs. uniform at 50% budget · Boundary AbsRel Δ {delta:+.5f}',
                    fontsize=14)
    panel(axes[0][0], rgb[roi], 'RGB crop')
    depth_map = panel(axes[0][1], truth_display[roi], 'Filled ground truth', **depth_style)
    panel(axes[0][2], uniform[roi], 'Uniform selection depth', **depth_style)
    panel(axes[0][3], learned[roi], 'Learned selection depth', **depth_style)
    proposal_map = panel(axes[1][0], proposal_delta, 'Full proposed depth change', cmap='coolwarm',
                         vmin=-proposal_limit, vmax=proposal_limit)
    panel(axes[1][1], weights[0][roi], 'Uniform update weight', cmap='viridis', vmin=0, vmax=1)
    weight_map = panel(axes[1][2], weights[1][roi], 'Learned update weight', cmap='viridis', vmin=0, vmax=1)
    error_map = panel(axes[1][3], gain_map[roi], 'Boundary AbsRel gain', cmap='RdBu', vmin=-gain_limit, vmax=gain_limit)
    for column, (artist, text) in enumerate(((depth_map, 'Depth (m)'), (proposal_map, 'Proposed change (m)'),
                                            (weight_map, 'Update coefficient'), (error_map, 'Positive = lower error'))):
        figure.colorbar(artist, cax=figure.add_subplot(grid[2, column]), orientation='horizontal', label=text)
    path = directory / f'{source}_nyu_{index+1:04d}_{label}.png'
    figure.savefig(path, dpi=185)
    plt.close(figure)
    return dict(source=source, matlab_index=index+1, rank=label, boundary_absrel_delta=delta,
                crop_xyxy_exclusive=[left, top, left+211, top+147], figure=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/tables/direction_c_learned_seg_proposals')
    parser.add_argument('--model-package', type=Path, default=MODEL_PACKAGE)
    parser.add_argument('--figures', type=Path, default=ROOT / 'outputs/figures/direction_c_learned_seg_proposals')
    args = parser.parse_args()
    exp = ProposalExperiment(args.figures)
    try:
        _, models = load_frozen(exp, args.model_package)
        if sha256(args.model_package / 'frozen_config.json') != read_json(args.run_dir / 'test_summary.json')['frozen_sha256']:
            raise ValueError('The completed test and the frozen configuration must match.')
        with (args.run_dir / 'test_metrics.csv').open(newline='', encoding='utf-8') as stream:
            results = {(int(r['index_zero_based']), r['method']): float(r['boundary_absrel'])
                       for r in csv.DictReader(stream) if r['boundary_absrel']}
        masks, _ = load_seg(exp.segmentation, 'test', exp.test)
        args.figures.mkdir(parents=True, exist_ok=False)
        cases = []
        with threadpool_limits(limits=exp.cfg['threads']):
            for source in SOURCES:
                learned, uniform = f'{source}_learned', f'{source}_uniform'
                deltas = [(results[index, learned] - results[index, uniform], index) for index in exp.test.tolist()
                          if (index, learned) in results and (index, uniform) in results]
                for label, (delta, index) in (('best', min(deltas)), ('worst', max(deltas))):
                    cases.append(render(exp, masks, source, models[source], index, delta, label, args.figures))
        write_json(args.figures / 'figure_cases.json', dict(cases=cases, selection='Each route selects its lowest and highest learned-minus-uniform boundary AbsRel from the frozen test.'))
    finally:
        exp.dataset.close()


if __name__ == '__main__':
    main()
