"""Reliability diagram of both hazard heads (the paper's Q1 calibration
figure), one column wide: predicted risk against realised discounted
failure, pooled over seeds (dot) with the range over seeds (bar), the
diagonal as perfect calibration. Below the diagonal (shaded) the head is
cautious.

Input: the JSON written by chaser/scripts/hazard_calibration.py.

Usage (from the flightmare root):
  python -I chaser/paper/fig_calibration.py \
      chaser/saved/calibration_v6_fearS_s0-9.json --out chaser/paper/figures/calibration.pdf
"""

import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use('Agg')
# TrueType (Type 42) fonts in PDFs: the AAAI kit forbids Type 3 fonts
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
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

    # Style: serif
    # text at 8 pt, square panels, ticks inward on all four sides, the panel
    # label under each x axis and the legend above the panels.
    from matplotlib.lines import Line2D
    from matplotlib.ticker import AutoMinorLocator
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif',
                         'mathtext.fontset': 'dejavuserif', 'axes.linewidth': 0.9})
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95), facecolor='white')
    for ax, head, tag in zip(axes, ('crash', 'tag'), ('a', 'b')):
        ax.set_box_aspect(1)
        pooled = cal['pooled'][head]
        total = sum(r['steps'] for r in pooled['rows'])
        ax.fill_between([0, 1], [0, 0], [0, 1], color='#ececec', lw=0, zorder=0)
        ax.plot([0, 1], [0, 1], ls='--', lw=0.9, color='#404040', zorder=1)
        for r in pooled['rows']:
            if r['steps'] < args.min_steps:
                continue
            per_seed = [x['realised'] for run in cal['runs'].values()
                        for x in run[head]['rows'] if x['lo'] == r['lo']]
            if len(per_seed) > 1:
                ax.plot([r['predicted']] * 2, [min(per_seed), max(per_seed)],
                        color=MARK, lw=1.1, alpha=0.6, solid_capstyle='butt', zorder=2)
            ax.plot(r['predicted'], r['realised'], 'o', ms=3.4, color=MARK,
                    mec='white', mew=0.5, zorder=3)
        low = sum(r['steps'] for r in pooled['rows'] if r['hi'] <= 0.3) / total
        print(f'{head}: ECE {pooled["ece"]:.3f}, {100 * low:.1f}% of steps below 0.3')
        ax.text(0.05, 0.95, f'ECE {pooled["ece"]:.3f}', transform=ax.transAxes,
                va='top', fontsize=7)
        ax.text(0.95, 0.05, 'cautious', transform=ax.transAxes, ha='right',
                fontsize=6.8, color='#606060', style='italic')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_yticklabels(['0', '0.5', '1'])
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which='major', direction='in', length=3.2, width=0.8,
                       top=True, right=True, labelsize=7.5)
        ax.tick_params(which='minor', direction='in', length=1.6, width=0.6,
                       top=True, right=True)
        ax.set_xlabel(f'({tag}) Predicted {head} risk', labelpad=2)
    axes[0].set_ylabel('Realized risk', labelpad=2)
    handles = [Line2D([], [], ls='', marker='o', ms=3.4, color=MARK, mec='white',
                      mew=0.5, label='pooled'),
               Line2D([], [], color=MARK, lw=1.1, alpha=0.6, label='range over seeds'),
               Line2D([], [], color='#404040', lw=0.9, ls='--', label='calibrated')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, fontsize=7.2,
               bbox_to_anchor=(0.54, 1.02), handlelength=1.6, columnspacing=0.9,
               handletextpad=0.35)
    fig.subplots_adjust(left=0.125, right=0.965, top=0.86, bottom=0.205, wspace=0.3)
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, facecolor='white')
    fig.savefig(os.path.splitext(args.out)[0] + '.png', dpi=400, facecolor='white')
    print('written', args.out)


if __name__ == '__main__':
    main()
