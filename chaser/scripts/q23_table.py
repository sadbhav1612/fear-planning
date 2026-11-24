"""Q2-Q3 tables for the paper from eval_planner.py outputs, one directory per
training seed (planner_eval_*/planner_start.json and planner_visits_start.csv).

Per policy and seed: evasion time averaged over --strengths (the planner
must work without knowing the chaser), gates/s, share of shortcut visits,
and the shortfall ("regret") against that seed's best policy. Over seeds:
mean +- sample sd, the worst seed, and tests of the --primary policies
against every baseline, PAIRED by seed because every policy of a seed flies
the same skill (paired t and Wilcoxon signed-rank, two-sided, Holm over the
comparisons of each primary policy; the unit of analysis is the seed).

Q2, the budget: for planner:<d> and every seed, the share of fork visits at
which the chosen route was predicted feasible (risk <= d) and, over those,
the predicted risk and the realised discounted failure y (with the censoring
upper bound), which Proposition 2 bounds by d + eps. fixed:<r> visits give
the skill's calibration on each route.

Usage (from the flightmare root):
  python chaser/scripts/q23_table.py \
      chaser/saved/planner_eval_sd10_w05_s* [--strengths 0.3 1.2 1.4 1.6] \
      [--primary planner:0 planner:0.2] [--tex FILE]
"""

import argparse
import csv
import json
import os

import numpy as np
from scipy import stats


def holm(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def ms(v, d=1):
    v = np.asarray(v, float)
    return f'{v.mean():.{d}f}+-{v.std(ddof=1):.{d}f}' if len(v) > 1 else f'{v[0]:.{d}f}'


def tex_ms(v, d=1):
    return ms(v, d).replace('+-', r' $\pm$ ')


def tex_name(p):
    kind, _, val = p.partition(':')
    if p == 'fixed:0':
        return 'standard route'
    if p == 'fixed:1':
        return 'shortcut'
    if kind == 'random':
        return f'random ($p={val}$)'
    if kind == 'gap':
        return f'gap rule ($g={val}$\\,m)'
    if kind in ('planner', 'replan'):
        return f'{kind} ($\\delta={val}$)'
    return p


def load_seed(d, strengths, mode='start'):
    J = json.load(open(os.path.join(d, f'planner_{mode}.json')))
    rows = {(r['policy'], round(r['strength'], 2)): r for r in J['rows']}
    pols = list(dict.fromkeys(r['policy'] for r in J['rows']))
    out = {}
    for p in pols:
        rs = [rows[(p, round(s, 2))] for s in strengths if (p, round(s, 2)) in rows]
        if len(rs) != len(strengths):
            continue
        sf = [r['shortcut_frac'] for r in rs if r['shortcut_frac'] is not None]
        out[p] = dict(evasion=float(np.mean([r['time_alive'] for r in rs])),
                      gates=float(np.mean([r['gates_per_s'] for r in rs])),
                      tagged=float(np.mean([r['caught'] for r in rs])),
                      crashed=float(np.mean([r['crash'] for r in rs])),
                      shortcut=float(np.mean(sf)) if sf else float('nan'))
    visits = list(csv.DictReader(open(os.path.join(d, f'planner_visits_{mode}.csv'))))
    return out, visits


def budget(visits, policy, horizon=None):
    """(share feasible, mean predicted, mean y, mean y upper) over feasible.
    horizon: '' short heads, '_long' long heads, '_cal' recalibrated long
    risk; default: the planner's own (planner_long_cal:<d> -> '_cal',
    planner_long:<d> -> '_long'), short for the baselines."""
    if horizon is None:
        horizon = ('_cal' if policy.startswith('planner_long_cal') else
                   '_long' if policy.startswith('planner_long') else '')
    ycol = 'y_long' if horizon in ('_long', '_cal') else 'y'
    vs = [v for v in visits if v['policy'] == policy and int(v['route']) >= 0]
    if not vs:
        return None
    pr = np.array([float(v[f'risk{v["route"]}{horizon}']) for v in vs])
    y = np.array([float(v[ycol]) for v in vs])
    up = y + np.array([float(v[f'{ycol}_tail']) for v in vs])
    delta = float(policy.split(':')[1]) if policy.startswith(('planner', 'replan')) else np.inf
    f = pr <= delta
    if not f.any():
        return (0.0, np.nan, np.nan, np.nan)
    return (float(f.mean()), float(pr[f].mean()), float(y[f].mean()), float(up[f].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--strengths', type=float, nargs='+', default=[0.3, 1.2, 1.4, 1.6])
    ap.add_argument('--primary', nargs='+', default=['planner:0', 'planner:0.2'])
    ap.add_argument('--mode', default='start', help='start | flying (eval_planner --mode)')
    ap.add_argument('--tex', default=None)
    args = ap.parse_args()

    seeds = [load_seed(d, args.strengths, args.mode) for d in args.dirs]
    pols = [p for p in seeds[0][0] if all(p in s[0] for s in seeds)]
    M = {p: {k: [s[0][p][k] for s in seeds] for k in seeds[0][0][p]} for p in pols}
    best = [max(s[0][p]['evasion'] for p in pols) for s in seeds]
    for p in pols:
        M[p]['regret'] = [b - s[0][p]['evasion'] for b, s in zip(best, seeds)]

    print(f'{len(seeds)} seeds; mean over strengths {args.strengths}; mean +- sd over seeds')
    print(f'{"policy":<14} {"evasion s":>11} {"worst seed":>10} {"regret s":>10} {"max regret":>10} '
          f'{"gates/s":>11} {"tagged %":>9} {"crashed %":>9} {"shortcut":>9}')
    for p in pols:
        m = M[p]
        print(f'{p:<14} {ms(m["evasion"]):>11} {min(m["evasion"]):>10.1f} {ms(m["regret"]):>10} '
              f'{max(m["regret"]):>10.1f} {ms(m["gates"], 2):>11} {100 * np.mean(m["tagged"]):>9.0f} '
              f'{100 * np.mean(m["crashed"]):>9.0f} {np.nanmean(m["shortcut"]):>9.2f}')

    for prim in args.primary:
        if prim not in M:
            print(f'\n(primary {prim} not evaluated)')
            continue
        # PAIRED over seeds: every policy of a seed flies the same skill, so
        # the per-seed difference removes the (large) skill-to-skill spread.
        others = [p for p in pols if p != prim and not p.startswith(('planner', 'replan'))]
        diffs = [np.array(M[prim]['evasion']) - np.array(M[o]['evasion']) for o in others]
        pt = [stats.ttest_rel(M[prim]['evasion'], M[o]['evasion']).pvalue for o in others]
        pwx = []
        for dd in diffs:
            try:
                pwx.append(stats.wilcoxon(dd).pvalue)
            except ValueError:  # all differences zero
                pwx.append(1.0)
        print(f'\n{prim} vs baselines, PAIRED by seed: mean difference (s) [seeds better/worse], '
              f'p two-sided, Holm over {len(others)}')
        for o, dd, a, b, c, d in zip(others, diffs, pt, holm(pt), pwx, holm(pwx)):
            print(f'  vs {o:<11} {dd.mean():>+6.1f} [{int((dd > 0).sum())}/{int((dd < 0).sum())}]  '
                  f'paired t {a:.4f} (Holm {b:.4f})  Wilcoxon {c:.4f} (Holm {d:.4f})'
                  f'{" *" if b < 0.05 else ""}')

    print('\nQ2 budget: share of visits feasible | over feasible: predicted, realised y (upper), '
          'mean +- sd over seeds')
    has_long = all(np.isfinite(float(v['risk0_long'])) for v in seeds[0][1][:50]) \
        if seeds[0][1] and 'risk0_long' in seeds[0][1][0] else False
    rows = [(p, None) for p in pols if p.startswith('planner')]
    for p in [p for p in pols if p.startswith('fixed')]:  # each route's calibration
        rows += [(p, '')] + ([(p, '_long')] if has_long else [])
    for p, hz in rows:
        b = [budget(s[1], p, hz) for s in seeds]
        b = [x for x in b if x is not None]
        if not b:
            print(f'  {p:<18} no fork visits')
            continue
        cols = list(zip(*b))
        ok = [np.isfinite(x) for x in cols[2]]
        fe = ms(cols[0], 2)
        label = p + (' long' if hz == '_long' else '')
        if any(ok):
            pick = lambda c: [x for x, k in zip(c, ok) if k]  # noqa: E731
            print(f'  {label:<18} {fe:>11} | {ms(pick(cols[1]), 3):>13} {ms(pick(cols[2]), 3):>13} '
                  f'({ms(pick(cols[3]), 3)})  worst seed y {max(pick(cols[2])):.3f}')
        else:
            print(f'  {label:<18} {fe:>11} | never feasible (least-risk routing)')

    if args.tex:
        lines = [r'\begin{tabular}{@{}lccccc@{}}', r'\toprule',
                 r'Route policy & evasion (s) & worst & regret (s) & gates/s & shortcut \\',
                 r'\midrule']
        for p in pols:
            m = M[p]
            cells = [tex_name(p), tex_ms(m['evasion']), f'{min(m["evasion"]):.1f}',
                     tex_ms(m['regret']), tex_ms(m['gates'], 2), f'{np.nanmean(m["shortcut"]):.2f}']
            lines.append(' & '.join(cells) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}']
        with open(args.tex, 'w') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'\nLaTeX rows written to {args.tex}')


if __name__ == '__main__':
    main()
