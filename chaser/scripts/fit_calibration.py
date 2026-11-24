"""Per-route recalibration of a skill's long-horizon risk, from calibration
flights only (the planner's Proposition 2: decisions are only as good as the
calibration of the risk they read).

Input: an eval_planner.py output directory of CALIBRATION races: fixed:0 and
fixed:1 flown with a different --seed from the evaluation, so no test race
is used. For each route r, the pairs (predicted long-horizon risk at the fork
entry, risk{r}_long; realised discounted failure, y_long) over its fixed:r
visits give a monotone map, fitted by isotonic regression (pool adjacent
violators) and stored as knots. Writes <dir>/calibration.json, read by
eval_planner.py --calib for planner_long_cal:<d>.

Usage (from the flightmare root):
  python chaser/scripts/fit_calibration.py \
      chaser/saved/planner_calib_<run> [...]
"""

import argparse
import csv
import json
import os

import numpy as np

MIN_VISITS = 20  # fewer calibration visits on a route: keep the identity map


def isotonic(x, y):
    """Knots (x, y) of the non-decreasing least-squares fit of y on x."""
    o = np.argsort(x)
    blocks = []  # [sum y, count, sum x]
    for xi, yi in zip(np.asarray(x, float)[o], np.asarray(y, float)[o]):
        blocks.append([yi, 1, xi])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, n, sx = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += n
            blocks[-1][2] += sx
    xs = np.array([b[2] / b[1] for b in blocks])
    ys = np.clip(np.array([b[0] / b[1] for b in blocks]), 0.0, 1.0)
    return xs, ys


def fit_dir(d):
    with open(os.path.join(d, 'planner_visits_start.csv')) as f:
        V = list(csv.DictReader(f))
    out = {'source': os.path.abspath(d), 'long': {}}
    print(f'== {os.path.basename(os.path.normpath(d))}')
    for r in (0, 1):
        vs = [v for v in V if v['policy'] == f'fixed:{r}' and int(v['route']) == r]
        x = np.array([float(v[f'risk{r}_long']) for v in vs])
        y = np.array([float(v['y_long']) for v in vs])
        tail = np.array([float(v['y_long_tail']) for v in vs])
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, tail = x[ok], y[ok], tail[ok]
        if len(x) < MIN_VISITS:
            xs, ys, kind = np.array([0.0, 1.0]), np.array([0.0, 1.0]), 'identity (too few visits)'
        else:
            xs, ys = isotonic(x, y)
            kind = f'isotonic, {len(xs)} knots'
        out['long'][str(r)] = dict(x=xs.tolist(), y=ys.tolist(), n=int(len(x)), kind=kind)
        cal = np.interp(x, xs, ys) if len(x) else x
        print(f'  route {r}: {len(x):4d} visits ({kind}); mean predicted {x.mean() if len(x) else np.nan:.3f}'
              f' -> calibrated {cal.mean() if len(x) else np.nan:.3f}; realised y {y.mean() if len(x) else np.nan:.3f}'
              f' (censoring tail {tail.mean() if len(x) else np.nan:.3f})')
    path = os.path.join(d, 'calibration.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    args = ap.parse_args()
    for d in args.dirs:
        print('  ->', fit_dir(d))


if __name__ == '__main__':
    main()
