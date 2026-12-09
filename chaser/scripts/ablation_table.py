"""Table of planner ablations for the paper (Table "Ablations of the planner"),
from the evaluation races of the fork campaign (planner_eval_sk6_w05_s*,
eval_planner --seed 0; the ablations added by ablations_v6_eval.sh).

Per variant, over the 10 training seeds: evasion time averaged over chaser
strengths 0.3, 1.2, 1.4, 1.6 (mean +- sd), the worst seed, the shortcut share,
and the difference to the planner (planner_long:0) PAIRED by seed, since
every policy of a seed flies the same skill on the same races: mean
difference (s), [seeds where the variant is better / worse], paired t-test and
Wilcoxon signed-rank p (two-sided), each also Holm-corrected over the
variants listed.

Usage (from the flightmare root):
  python chaser/scripts/ablation_table.py
"""

import argparse
import glob
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from q23_table import holm, load_seed  # noqa: E402

SAVED = os.path.join(os.path.dirname(HERE), 'saved')
VARIANTS = [
    ('planner:0', 'w/o long-horizon heads'),
    ('planner_long_cal:0', 'w/ recalibration'),
    ('planner_long_crash:0', 'crash risk only'),
    ('planner_long_tag:0', 'tag risk only'),
    ('planner_long:1', 'w/o risk (progress only)'),
    ('random:0.5', 'w/o risk (random route)'),
    ('replan_long:0', 're-plan every step'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', nargs='+',
                    default=sorted(glob.glob(os.path.join(SAVED, 'planner_eval_sk6_w05_s*'))))
    ap.add_argument('--strengths', type=float, nargs='+', default=[0.3, 1.2, 1.4, 1.6])
    ap.add_argument('--ref', default='planner_long:0')
    args = ap.parse_args()
    seeds = [load_seed(d, args.strengths)[0] for d in args.dirs]
    have = [(p, name) for p, name in VARIANTS if all(p in s for s in seeds)]
    missing = [p for p, _ in VARIANTS if (p, dict(VARIANTS)[p]) not in have]
    ref = np.array([s[args.ref]['evasion'] for s in seeds])
    print(f'{len(seeds)} seeds, strengths {args.strengths}; reference {args.ref}: '
          f'{ref.mean():.1f} +- {ref.std(ddof=1):.1f}, worst {ref.min():.1f}, shortcut '
          f'{np.mean([s[args.ref]["shortcut"] for s in seeds]):.2f}')
    if missing:
        print('not (yet) evaluated in every seed:', ' '.join(missing))
    rows, pt, pw = [], [], []
    for p, name in have:
        e = np.array([s[p]['evasion'] for s in seeds])
        d = e - ref
        t = stats.ttest_rel(e, ref).pvalue
        try:
            w = stats.wilcoxon(d).pvalue
        except ValueError:  # all differences zero
            w = 1.0
        rows.append((p, name, e, d, np.nanmean([s[p]['shortcut'] for s in seeds]),
                     np.mean([s[p]['tagged'] for s in seeds]),
                     np.mean([s[p]['crashed'] for s in seeds])))
        pt.append(t)
        pw.append(w)
    print(f'{"variant":<26} {"evasion s":>11} {"worst":>6} {"shortcut":>8} {"tag%":>5} '
          f'{"crash%":>6} {"vs planner":>11} {"[b/w]":>7} {"t p":>7} {"(Holm)":>7} '
          f'{"Wx p":>7} {"(Holm)":>7}')
    for (p, name, e, d, sc, tg, cr), a, ah, b, bh in zip(rows, pt, holm(pt), pw, holm(pw)):
        print(f'{name:<26} {e.mean():>5.1f}+-{e.std(ddof=1):<4.1f} {e.min():>6.1f} {sc:>8.2f} '
              f'{100 * tg:>5.0f} {100 * cr:>6.0f} {d.mean():>+11.1f} '
              f'{f"[{int((d > 0).sum())}/{int((d < 0).sum())}]":>7} {a:>7.3f} {ah:>7.3f} '
              f'{b:>7.3f} {bh:>7.3f}')


if __name__ == '__main__':
    main()
