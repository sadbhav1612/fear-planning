"""Reliability diagram of both hazard heads (the paper's Q1 calibration
figure), one column wide: predicted risk against realised discounted
failure, pooled over seeds (dot) with the range over seeds (bar), the
diagonal as perfect calibration. Below the diagonal the head is cautious.

Input: the JSON written by chaser/scripts/hazard_calibration.py.

Usage (from the flightmare root):
  python -I chaser/paper/fig_calibration.py \
      chaser/saved/calibration_v5_fearS_s0-9.json --out chaser/paper/figures/calibration.pdf
"""

import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

MARK = '#2a78d6'   # categorical slot 1 (validated: 4.4:1 on white)
MUTED = '#6b7280'  # reference line, notes (4.8:1)
INK = '#1f2937'    # text (14.7:1)
TITLE = {'crash': r'crash head ($\gamma_{\mathrm{c}} = 0.995$)',
         'tag': r'tag head ($\gamma_{\mathrm{tag}} = 0.98$)'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('calibration_json')
    p.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 'figures', 'calibration.pdf'))
    p.add_argument('--min_steps', type=int, default=200,
                   help='bins with fewer pooled steps are not drawn')
    args = p.parse_args()
    with open(args.calibration_json) as f:
        cal = json.load(f)

    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'axes.edgecolor': MUTED, 'axes.linewidth': 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.85), sharey=True)
    for ax, head in zip(axes, ('crash', 'tag')):
        pooled = cal['pooled'][head]
        total = sum(r['steps'] for r in pooled['rows'])
        ax.plot([0, 1], [0, 1], ls='--', lw=0.8, color=MUTED, zorder=1)
        for r in pooled['rows']:
            if r['steps'] < args.min_steps:
                continue
            per_seed = [x['realised'] for run in cal['runs'].values()
                        for x in run[head]['rows'] if x['lo'] == r['lo']]
            if len(per_seed) > 1:
                ax.plot([r['predicted']] * 2, [min(per_seed), max(per_seed)],
                        color=MARK, lw=1.0, alpha=0.55, solid_capstyle='round', zorder=2)
            ax.plot(r['predicted'], r['realised'], 'o', ms=3.6, color=MARK,
                    mec='white', mew=0.6, zorder=3)
        low = sum(r['steps'] for r in pooled['rows'] if r['hi'] <= 0.3) / total
        ax.text(0.04, 0.95, f'ECE {pooled["ece"]:.3f}\n{100 * low:.1f}% of steps\nbelow 0.3',
                transform=ax.transAxes, va='top', fontsize=6.3, color=INK)
        ax.text(0.97, 0.04, 'cautious', transform=ax.transAxes, ha='right',
                fontsize=6.3, color=MUTED, style='italic')
        ax.set_title(TITLE[head], fontsize=7, color=INK, pad=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(alpha=0.25, lw=0.4, color=MUTED)
        ax.set_xlabel('predicted risk')
    axes[0].set_ylabel('realised')
    fig.tight_layout(pad=0.3, w_pad=0.8)
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(os.path.splitext(args.out)[0] + '.png', dpi=220)
    print('written', args.out)


if __name__ == '__main__':
    main()
