"""Figure: the route policies on the fresh test races (the races of the
paper's route-policy table), one column wide: serif text at 8 pt,
ticks inward on all four sides, panel labels under the x axes, legend above.

(a) Evasion time against the chaser's strength, mean over the 10 seeds with
    a +-1 standard-error band; the end-to-end racers are separate runs with
    the same settings.
(b) Paired per seed: the planner's evasion time minus each route rule's,
    averaged over the strengths of the table (0.3, 1.2, 1.4, 1.6), one dot
    per seed, a black tick at the mean and a bar for the 95% t-interval;
    above each column, the seeds on which the planner evades longer. The
    end-to-end racers are not paired with the planner (separate training
    runs), so they appear only in (a).

The numbers printed for (b) must match the text: +10.7 (10/10) against the
standard route, +7.3 (10/10) random, +1.4 (9/10) shortcut, +0.9 (7/10) gap
rule.

Usage (from the flightmare root):
  python -I chaser/paper/fig_strengths.py \\
      --out chaser/paper/figures/strengths.pdf
"""

import argparse
import glob
import json
import os
import re

import matplotlib
import numpy as np

matplotlib.use('Agg')
# TrueType (Type 42) fonts in PDFs: the AAAI kit forbids Type 3 fonts
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = os.path.join(os.path.dirname(HERE), 'saved')
STRENGTHS = [0.3, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2]
TABLE_STRENGTHS = [0.3, 1.2, 1.4, 1.6]
# (key, label, colour, dash, zorder); colours and dashes as in the other
# papers' figures, magenta for the method.
SERIES = [
    ('fixed:0', 'Standard', 'k', '-', 2),
    ('random:0.5', 'Random', 'r', '--', 3),
    ('fixed:1', 'Shortcut', 'b', ':', 4),
    ('gap:16', 'Gap rule', 'g', '-.', 5),
    ('e2e', 'End-to-end', '#ff8c00', (0, (5, 1.2)), 1),
    ('planner_long:0', 'Planner (ours)', 'm', (0, (4, 1, 1, 1, 1, 1)), 6),
]
PAIRED = ['fixed:0', 'random:0.5', 'fixed:1', 'gap:16']


def seed_of(p):
    return int(re.search(r'_s(\d+)', p).group(1))


def load():
    """per[policy][seed][strength] = mean evasion time of that seed's races."""
    per = {k: {} for k, *_ in SERIES}
    for d in glob.glob(os.path.join(SAVED, 'planner_confirm_sk6_w05_s*')):
        s = seed_of(d)
        for r in json.load(open(os.path.join(d, 'planner_start.json')))['rows']:
            if r['policy'] in per and r['strength'] in STRENGTHS:
                per[r['policy']].setdefault(s, {})[r['strength']] = r['time_alive']
    for f in glob.glob(os.path.join(SAVED, 'e2e6_w05_s*', 'eval', 'summary_start.json')):
        s = seed_of(f)
        for r in json.load(open(f))['rows']:
            if r.get('strength') in STRENGTHS:
                per['e2e'].setdefault(s, {})[r['strength']] = r['time_alive']
    for k in per:
        assert len(per[k]) == 10 and all(len(v) == len(STRENGTHS) for v in per[k].values()), k
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'figures', 'strengths.pdf'))
    args = ap.parse_args()
    per = load()
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif',
                         'mathtext.fontset': 'dejavuserif', 'axes.linewidth': 0.9})
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(3.45, 2.1), facecolor='white',
                                   gridspec_kw={'width_ratios': [1.15, 1]})

    # ------------------------------------------------------------- left
    for key, label, col, ls, z in SERIES:
        seeds = sorted(per[key])
        M = np.array([[per[key][s][k] for k in STRENGTHS] for s in seeds])
        mu = M.mean(0)
        se = M.std(0, ddof=1) / np.sqrt(len(seeds))
        axL.fill_between(STRENGTHS, mu - se, mu + se, color=col, alpha=0.10, lw=0, zorder=z)
        axL.plot(STRENGTHS, mu, color=col, ls=ls, lw=1.6 if key.startswith('planner') else 1.2,
                 label=label, zorder=z + 10)
    axL.set_xlim(0.2, 2.3)
    axL.set_ylim(0, 40)
    axL.set_xticks([0.5, 1.0, 1.5, 2.0])
    axL.set_xticklabels(['0.5', '1', '1.5', '2'])
    axL.set_xlabel(r'(a) Chaser strength $\kappa$', labelpad=2)
    axL.set_ylabel('Evasion time [s]', labelpad=2)

    # ------------------------------------------------------------ right
    rng = np.random.default_rng(0)
    colours = {k: c for k, _, c, _, _ in SERIES}
    seeds = sorted(per['planner_long:0'])
    print('planner minus rule, mean over strengths', TABLE_STRENGTHS)
    top = 0.0
    for j, key in enumerate(PAIRED):
        d = np.array([np.mean([per['planner_long:0'][s][k] for k in TABLE_STRENGTHS])
                      - np.mean([per[key][s][k] for k in TABLE_STRENGTHS]) for s in seeds])
        n_better = int((d > 0).sum())
        mean = d.mean()
        half = 2.262 * d.std(ddof=1) / np.sqrt(len(d))  # t(0.975, 9)
        print(f'  {key:12s} {mean:+.1f} s, better in {n_better}/10, 95% CI +-{half:.1f}')
        x = rng.uniform(-0.16, 0.06, len(d)) + j
        axR.plot(x, d, 'o', ms=2.6, color=colours[key], mec='white', mew=0.3, zorder=4)
        axR.plot([j - 0.17, j + 0.07], [mean, mean], color='k', lw=1.6, zorder=5)
        axR.errorbar(j + 0.2, mean, yerr=half, fmt='none', ecolor=colours[key],
                     elinewidth=1.0, capsize=1.6, capthick=0.9, zorder=5)
        top = max(top, d.max(), mean + half)
        axR.text(j, 1.0, f'{n_better}/10', transform=axR.get_xaxis_transform(),
                 ha='center', va='bottom', fontsize=6.2)
    axR.axhline(0, color='k', lw=0.9, zorder=3)
    axR.set_xlim(-0.55, len(PAIRED) - 0.45)
    axR.set_ylim(-6, top + 3)
    axR.set_xticks(range(len(PAIRED)))
    axR.set_xticklabels([])
    axR.set_ylabel(r'Planner $-$ rule [s]', labelpad=2)
    axR.set_xlabel('(b) Paired, per seed', labelpad=2)
    axR.text(0.97, 0.975, 'planner longer', transform=axR.transAxes, ha='right',
             va='top', fontsize=6.3, color='#606060', bbox=dict(fc='white', ec='none', pad=0.4))
    axR.text(0.97, 0.025, 'planner shorter', transform=axR.transAxes, ha='right',
             va='bottom', fontsize=6.3, color='#606060', bbox=dict(fc='white', ec='none', pad=0.4))
    axR.grid(axis='y', color='#d9d9d9', lw=0.6, zorder=0)
    axR.set_axisbelow(True)

    for ax in (axL, axR):
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which='major', direction='in', length=3.2, width=0.8,
                       top=True, right=True, labelsize=7.5)
        ax.tick_params(which='minor', direction='in', length=1.6, width=0.6,
                       top=True, right=True)
    axL.xaxis.set_minor_locator(AutoMinorLocator(2))
    axR.tick_params(axis='x', which='both', top=False)

    handles, labels = axL.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=7.0,
               bbox_to_anchor=(0.53, 1.015), handlelength=2.2, columnspacing=0.9,
               handletextpad=0.35, labelspacing=0.2)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.785, bottom=0.165, wspace=0.42)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, facecolor='white')
    fig.savefig(os.path.splitext(args.out)[0] + '.png', dpi=400, facecolor='white')
    print('written', args.out)


if __name__ == '__main__':
    main()
