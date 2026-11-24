"""Pool evaluations over seeds: mean +- sd per arm (and the n behind it).

Reads RUN/eval/summary_{start,flying}.json and summary_leash_start.json of
every run named <prefix>_<arm>_s<seed>_* (the newest run per seed).

Usage (from the flightmare root):
  python chaser/scripts/summarize_arms.py fk2
  ... summarize_arms.py fk2 --arms unaware blind aware fearS
"""

import argparse
import glob
import json
import os
import re

import numpy as np

SAVED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'saved')


def runs_of(prefix, arm):
    newest = {}
    for d in sorted(glob.glob(os.path.join(SAVED, f'{prefix}_{arm}_s*_*'))):
        m = re.match(rf'{re.escape(prefix)}_{re.escape(arm)}_s(\d+)_', os.path.basename(d))
        if m and os.path.isdir(os.path.join(d, 'eval')):
            newest[int(m.group(1))] = d  # sorted: the last one per seed wins
    return newest


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fmt(vals, digits=1, pct=False):
    v = np.array([x for x in vals if x is not None], float)
    if len(v) == 0:
        return '-'
    if pct:
        v = 100 * v
    return f'{v.mean():.{digits}f}+-{v.std():.{digits}f}' if len(v) > 1 else f'{v[0]:.{digits}f}'


def per_strength(arms, runs, mode, key, digits=1, pct=False, title=''):
    keys = None
    rows = {}
    for arm in arms:
        by_s = {}
        for d in runs[arm].values():
            s = load(os.path.join(d, 'eval', f'summary_{mode}.json'))
            for r in (s or {}).get('rows', []):
                by_s.setdefault(r['strength'], []).append(r.get(key))
        rows[arm] = by_s
        keys = sorted(by_s) if keys is None else sorted(set(keys) | set(by_s))
    print(f'\n{title} ({mode}; mean+-sd over seeds)')
    print(f'{"arm":<9}' + ''.join(f'{k:>13.2f}' for k in keys))
    for arm in arms:
        print(f'{arm:<9}' + ''.join(f'{fmt(rows[arm].get(k, []), digits, pct):>13}' for k in keys))


def leash(arms, runs, key, digits, pct, title, sub=None):
    print(f'\n{title} (leash test, Chaser held at that trail gap; mean+-sd)')
    gaps = None
    rows = {}
    for arm in arms:
        by_g = {}
        for d in runs[arm].values():
            s = load(os.path.join(d, 'eval', 'summary_leash_start.json'))
            for r in (s or {}).get('rows', []):
                v = (r.get(sub) or {}).get(key) if sub else r.get(key)
                by_g.setdefault(r['leash'], []).append(v)
        rows[arm] = by_g
        gaps = sorted(by_g) if gaps is None else sorted(set(gaps) | set(by_g))
    print(f'{"arm":<9}' + ''.join(f'{g:>13.0f}' for g in gaps))
    for arm in arms:
        print(f'{arm:<9}' + ''.join(f'{fmt(rows[arm].get(g, []), digits, pct):>13}' for g in gaps))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('prefix')
    p.add_argument('--arms', nargs='+', default=['unaware', 'blind', 'aware', 'fearS'])
    args = p.parse_args()
    runs = {arm: runs_of(args.prefix, arm) for arm in args.arms}
    print('seeds per arm: ' + ', '.join(f'{a} {sorted(r)}' for a, r in runs.items()))
    per_strength(args.arms, runs, 'start', 'time_alive', title='time alive, s of 30')
    per_strength(args.arms, runs, 'flying', 'time_alive', title='time alive, s of 30')
    per_strength(args.arms, runs, 'start', 'caught', pct=True, digits=0, title='caught, %')
    per_strength(args.arms, runs, 'start', 'crash', pct=True, digits=0, title='gate crash, %')
    per_strength(args.arms, runs, 'start', 'gates_per_s', digits=2, title='gates/s')
    leash(args.arms, runs, 'crash_prob', 1, True, 'P(crash) per gate, %')
    leash(args.arms, runs, 'speed_mean', 1, False, 'speed at gates, m/s')
    per_strength(args.arms, runs, 'start', 'shortcut_frac', 2, title='P(shortcut) at the fork')
    leash(args.arms, runs, 'shortcut_frac', 2, False, 'P(shortcut) at the fork', sub='fork')


if __name__ == '__main__':
    main()
