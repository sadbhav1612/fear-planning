"""Numbers for the v6 rewrite of the paper's Q2-Q3 text that q23_table.py
does not print, from the evaluation races of the fork campaign
(planner_eval_sk6_w05_s*, eval_planner --seed 0) and the per-route maps fitted
on the separate calibration flights (planner_calib_sk6_w05_s*/calibration.json,
--seed 500):

  1. out-of-sample error of the long-horizon risk per route, on the
     evaluation races' fixed-route visits: mean predicted minus realised
     discounted failure, raw and after the calibration flights' map;
  2. per chaser strength: evasion time and shortcut share of the planner on
     the long heads, on the short heads, recalibrated, and of the gap rule.

Usage (from the flightmare root):
  python -I chaser/scripts/v6_paper_numbers.py
"""

import csv
import glob
import json
import os
import re

import numpy as np

SAVED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'saved')
STRENGTHS = [0.3, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2]
POLICIES = ['planner_long:0', 'planner:0', 'planner_long_cal:0', 'gap:16', 'fixed:0', 'fixed:1']


def seed_of(path):
    return int(re.search(r'_s(\d+)', os.path.basename(os.path.normpath(path))).group(1))


def main():
    evals = sorted(glob.glob(os.path.join(SAVED, 'planner_eval_sk6_w05_s*')), key=seed_of)
    err = {r: {'raw': [], 'cal': []} for r in (0, 1)}
    for d in evals:
        cal = json.load(open(os.path.join(SAVED, f'planner_calib_sk6_w05_s{seed_of(d)}',
                                          'calibration.json')))['long']
        V = list(csv.DictReader(open(os.path.join(d, 'planner_visits_start.csv'))))
        for r in (0, 1):
            vs = [v for v in V if v['policy'] == f'fixed:{r}' and int(v['route']) == r]
            x = np.array([float(v[f'risk{r}_long']) for v in vs])
            y = np.array([float(v['y_long']) for v in vs])
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            m = cal[str(r)]
            err[r]['raw'].append(np.mean(x - y))
            err[r]['cal'].append(np.mean(np.interp(x, m['x'], m['y']) - y))
    print('1. long-horizon risk, predicted minus realised on the evaluation races '
          '(fixed-route visits), mean +- sd over seeds')
    for r, name in ((0, 'standard'), (1, 'shortcut')):
        print(f'   {name:9s} raw {np.mean(err[r]["raw"]):+.3f} +- {np.std(err[r]["raw"], ddof=1):.3f}'
              f'   recalibrated {np.mean(err[r]["cal"]):+.3f} +- {np.std(err[r]["cal"], ddof=1):.3f}')

    ev = {p: {s: [] for s in STRENGTHS} for p in POLICIES}
    sc = {p: {s: [] for s in STRENGTHS} for p in POLICIES}
    for d in evals:
        for row in json.load(open(os.path.join(d, 'planner_start.json')))['rows']:
            if row['policy'] in ev and row['strength'] in STRENGTHS:
                ev[row['policy']][row['strength']].append(row['time_alive'])
                if row.get('shortcut_frac') is not None:
                    sc[row['policy']][row['strength']].append(row['shortcut_frac'])
    print('2. evaluation races, mean over seeds: evasion s / shortcut share, per chaser strength')
    print('   policy              ' + ''.join(f'{s:>13}' for s in STRENGTHS))
    for p in POLICIES:
        cells = [f'{np.mean(ev[p][s]):5.1f} / {np.mean(sc[p][s]) if sc[p][s] else float("nan"):.2f}'
                 for s in STRENGTHS]
        print(f'   {p:19s} ' + ''.join(f'{c:>13}' for c in cells))


if __name__ == '__main__':
    main()
