"""Q1 table for the paper: per-seed metrics of the racers, mean +- sample sd
over seeds, and tests of the fear critic against PPO with the same inputs
(aware) and against the calm racer (unaware).

The unit of analysis is the training seed (ICAPS-27 reproducibility rules):
one value per seed and metric, Welch's t-test and the Mann-Whitney U test
(two-sided), Holm-corrected over the metrics of each comparison.

Metrics per run, from its eval/ summaries (newest run per seed):
  evasion@s   time alive from the start line at chaser strength s (s of 30)
  tagged@s    share of those races ended by a tag
  crashed@s   share ended by ANY crash (gate frame, ground, arena, stall);
              summarize_arms.py counts gate-frame crashes only
  gates/s     mean over all evaluated strengths
  leash@g     P(crash) per gate with the chaser held at g m of trail

Usage (from the flightmare root):
  python chaser/scripts/q1_table.py v5 \
      [--strengths 0.3 1.4 1.6] [--gaps 2 18] [--tex chaser/paper/q1_table.tex]
"""

import argparse
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_arms import load, runs_of  # noqa: E402

CRASH_OUTCOMES = ('gate_crash', 'ground', 'box_exit', 'stalled')
LABEL = {'unaware': 'calm', 'blind': 'blind', 'aware': 'aware', 'fearS': 'fear'}


def tex_label(k):
    what, _, at = k.partition('@')
    return {'evasion': f'evasion time, $\\kappa={at}$ (s)',
            'tagged': f'tagged, $\\kappa={at}$ (\\%)',
            'crashed': f'crashed, $\\kappa={at}$ (\\%)',
            'leash': f'crash per gate, {at}\\,m behind (\\%)',
            'gates/s': 'gates per second'}.get(what, k)


def metrics(run, strengths, gaps):
    out = {}
    start = load(os.path.join(run, 'eval', 'summary_start.json')) or {}
    rows = {round(r['strength'], 2): r for r in start.get('rows', [])}
    for s in strengths:
        r = rows.get(round(s, 2))
        if r is None:
            continue
        n = sum(r['outcomes'].values())
        out[f'evasion@{s:g}'] = r['time_alive']
        out[f'tagged@{s:g}'] = r['outcomes'].get('caught', 0) / n
        out[f'crashed@{s:g}'] = sum(r['outcomes'].get(k, 0) for k in CRASH_OUTCOMES) / n
    if rows:
        out['gates/s'] = float(np.mean([r['gates_per_s'] for r in rows.values()]))
    leash = load(os.path.join(run, 'eval', 'summary_leash_start.json')) or {}
    lrows = {round(r['leash'], 1): r for r in leash.get('rows', [])}
    for g in gaps:
        r = lrows.get(round(g, 1))
        if r is not None:
            out[f'leash@{g:g}'] = r['crash_prob']
    return out


def holm(p):
    """Holm-adjusted p-values, same order as p (nan, i.e. identical samples,
    counts as p = 1)."""
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt(v, pct, name=''):
    v = np.asarray(v, float) * (100 if pct else 1)
    if name == 'gates/s':
        d = 2
    elif pct:
        d = 1 if np.abs(v).max() < 10 else 0  # small rates keep a decimal
    else:
        d = 1
    return f'{v.mean():.{d}f}+-{v.std(ddof=1):.{d}f}' if len(v) > 1 else f'{v[0]:.{d}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prefix')
    ap.add_argument('--arms', nargs='+', default=['unaware', 'blind', 'aware', 'fearS'])
    ap.add_argument('--strengths', type=float, nargs='+', default=[0.3, 1.4, 1.6])
    ap.add_argument('--gaps', type=float, nargs='+', default=[2, 18])
    ap.add_argument('--compare', nargs='+', default=['fearS:aware', 'fearS:unaware'])
    ap.add_argument('--metrics', nargs='+', default=None,
                    help='report (and Holm-correct over) only these, in this order')
    ap.add_argument('--tex', default=None)
    args = ap.parse_args()

    runs = {a: runs_of(args.prefix, a) for a in args.arms}
    vals = {a: {} for a in args.arms}  # arm -> metric -> [per seed]
    for a in args.arms:
        for seed in sorted(runs[a]):
            for k, v in metrics(runs[a][seed], args.strengths, args.gaps).items():
                vals[a].setdefault(k, []).append(v)
    names = list(dict.fromkeys(k for a in args.arms for k in vals[a]))
    if args.metrics:
        missing = [k for k in args.metrics if k not in names]
        if missing:
            raise SystemExit(f'unknown metrics {missing}; have {names}')
        names = args.metrics
    pct = {k: not (k.startswith('evasion') or k == 'gates/s') for k in names}
    print('seeds: ' + ', '.join(f'{a} {sorted(runs[a])}' for a in args.arms))
    print('mean +- sample sd over seeds (shares in %)')
    print(f'{"metric":<12}' + ''.join(f'{a:>14}' for a in args.arms))
    for k in names:
        print(f'{k:<12}' + ''.join(f'{fmt(vals[a][k], pct[k], k) if k in vals[a] else "-":>14}'
                                   for a in args.arms))

    for pair in args.compare:
        x, y = pair.split(':')
        common = [k for k in names if k in vals[x] and k in vals[y]]
        pw = [stats.ttest_ind(vals[x][k], vals[y][k], equal_var=False).pvalue for k in common]
        pm = [stats.mannwhitneyu(vals[x][k], vals[y][k], alternative='two-sided').pvalue
              for k in common]
        hw, hm = holm(pw), holm(pm)
        print(f'\n{x} vs {y} (n = {len(runs[x])} vs {len(runs[y])} seeds; '
              f'p two-sided, Holm over {len(common)} metrics)')
        print(f'{"metric":<12} {"difference":>11} {"Welch p":>9} {"(Holm)":>8} {"M-W p":>8} {"(Holm)":>8}')
        for k, a, b, c, d in zip(common, pw, hw, pm, hm):
            diff = np.mean(vals[x][k]) - np.mean(vals[y][k])
            diff *= 100 if pct[k] else 1
            flag = ' *' if b < 0.05 else ''
            print(f'{k:<12} {diff:>+11.2f} {a:>9.4f} {b:>8.4f} {c:>8.4f} {d:>8.4f}{flag}')

    if args.tex:
        lines = [r'\begin{tabular}{@{}l' + 'c' * len(args.arms) + '@{}}', r'\toprule',
                 ' & '.join(['Metric'] + [LABEL.get(a, a) for a in args.arms]) + r' \\',
                 r'\midrule']
        for k in names:
            cells = [fmt(vals[a][k], pct[k], k).replace('+-', r' $\pm$ ') if k in vals[a] else '--'
                     for a in args.arms]
            lines.append(' & '.join([tex_label(k)] + cells) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}']
        with open(args.tex, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'\nLaTeX rows written to {args.tex}')


if __name__ == '__main__':
    main()
