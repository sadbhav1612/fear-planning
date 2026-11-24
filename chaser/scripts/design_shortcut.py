"""Place the SplitSFork shortcut gate so the shortcut flows into Gate1.

Top view, both routes from Gate6 to Gate1 modelled as shortest paths with a
minimum turning radius R (Dubins paths): leaving Gate6 and entering Gate1 in
the directions the trained racers fly there (measured from recorded races),
and crossing the option gate along its forward direction. R = 2 m: the
racers' tight turns on the standard loop (10th percentile 1.7 m, measured
2026-10-30). With the same R for both routes, no shortcut layout turns
tighter than the standard route. Searched: shortcut gate position (x, y) and
heading; kept: layouts without an extra loop (total turning no more than the
standard's + 30 deg), at least 2.5 m from the other gates, saving between
--saving lo and hi metres. Ranked by distance from the current shortcut gate
(the user asked to keep it roughly where it is). Its height and tilt follow a
steady climb from Gate6 to Gate1 along the shortcut. Every path is traced
and checked to end exactly at its target pose. A layout aid, not a flight
model: the racers choose their own lines.

Usage (from the flightmare root):
  python -I chaser/scripts/design_shortcut.py
"""

import argparse
import math

import numpy as np

# SplitSFork gates (chaser/configs/tracks/SplitSFork.yaml).
GATES = {'Gate1': (-0.9, -1.27, 3.48), 'Gate2': (9.09, 6.26, 1.08),
         'Gate3': (9.27, -3.46, 1.17), 'Gate4': (-4.5, -6.14, 3.4),
         'Gate5': (-4.48, -5.94, 1.05), 'Gate6': (4.45, -0.8, 1.09),
         'Gate7': (-2.65, 6.51, 1.3)}
G8_NOW = (2.0, 2.5, 2.3)
# Measured top-view headings (deg) of the crossings (s4 skill, 211 laps):
H6 = math.degrees(math.atan2(0.80, 0.59))     # leaving Gate6, both routes
H7 = math.degrees(math.atan2(-0.40, -0.91))   # through Gate7
H1 = math.degrees(math.atan2(0.65, 0.73))     # entering Gate1 (standard route)
TWO_PI = 2 * math.pi


def mod2pi(a):
    return a - TWO_PI * math.floor(a / TWO_PI)


def _words(alpha, beta, d):
    """Normalised Dubins words (Shkel & Lumelsky): (type, (t, p, q))."""
    sa, sb, ca, cb, cab = (math.sin(alpha), math.sin(beta), math.cos(alpha),
                           math.cos(beta), math.cos(alpha - beta))
    out = []
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        out.append(('LSL', (mod2pi(-alpha + tmp), math.sqrt(p2), mod2pi(beta - tmp))))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        out.append(('RSR', (mod2pi(alpha - tmp), math.sqrt(p2), mod2pi(-beta + tmp))))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        out.append(('LSR', (mod2pi(-alpha + tmp), p, mod2pi(-mod2pi(beta) + tmp))))
    p2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        out.append(('RSL', (mod2pi(alpha - tmp), p, mod2pi(beta - tmp))))
    tmp = (6.0 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8.0
    if abs(tmp) <= 1:
        p = mod2pi(TWO_PI - math.acos(tmp))
        t = mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2)
        out.append(('RLR', (t, p, mod2pi(alpha - beta - t + p))))
    tmp = (6.0 - d * d + 2 * cab + 2 * d * (-sa + sb)) / 8.0
    if abs(tmp) <= 1:
        p = mod2pi(TWO_PI - math.acos(tmp))
        t = mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + p / 2)
        out.append(('LRL', (t, p, mod2pi(mod2pi(beta) - alpha - t + mod2pi(p)))))
    return out


def trace(x, y, h, word, segs, R, step=0.05):
    """Points of a Dubins path from pose (x, y, h) (h in rad)."""
    pts = [(x, y)]
    for c, s in zip(word, segs):
        length = s * R
        n = max(1, int(length / step))
        for _ in range(n):
            ds = length / n
            if c == 'S':
                x, y = x + ds * math.cos(h), y + ds * math.sin(h)
            else:
                dh = (ds / R) * (1 if c == 'L' else -1)
                x += R * (math.sin(h + dh) - math.sin(h)) * (1 if c == 'L' else -1)
                y += R * (-math.cos(h + dh) + math.cos(h)) * (1 if c == 'L' else -1)
                h += dh
            pts.append((x, y))
    return np.array(pts), h


def dubins(p0, h0, p1, h1, R):
    """Shortest path: (length m, total turning rad, word, points)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    d = math.hypot(dx, dy) / R
    th = mod2pi(math.atan2(dy, dx))
    a0, a1 = math.radians(h0), math.radians(h1)
    best = None
    for word, segs in _words(mod2pi(a0 - th), mod2pi(a1 - th), d):
        length = sum(segs) * R
        if best is not None and length >= best[0]:
            continue
        pts, h = trace(p0[0], p0[1], a0, word, segs, R)
        end_err = math.hypot(pts[-1][0] - p1[0], pts[-1][1] - p1[1])
        head_err = abs((h - a1 + math.pi) % TWO_PI - math.pi)
        if end_err > 0.02 * R or head_err > 0.01:
            raise RuntimeError(f'Dubins {word} misses its target ({end_err:.3f} m)')
        turn = sum(s for c, s in zip(word, segs) if c != 'S')
        best = (length, turn, word, pts)
    return best


def route(option, h_opt, R):
    a = dubins(GATES['Gate6'], H6, option, h_opt, R)
    b = dubins(option, h_opt, GATES['Gate1'], H1, R)
    return a[0] + b[0], a[1] + b[1], a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--R', type=float, default=2.0, help='minimum turning radius (m)')
    ap.add_argument('--saving', nargs=2, type=float, default=[6.0, 10.0],
                    help='shortcut saving per lap, m (the built shortcut saved 9.3 m '
                         'gate to gate)')
    ap.add_argument('--top', type=int, default=10)
    args = ap.parse_args()
    R = args.R
    L0, T0, *_ = route(GATES['Gate7'], H7, R)
    print(f'standard via Gate7: {L0:5.1f} m, turning {math.degrees(T0):4.0f} deg (R = {R} m)')
    Lc, Tc, *_ = route(G8_NOW, 180.0, R)
    print(f'current shortcut gate (2.0, 2.5) heading 180: {Lc:5.1f} m, turning '
          f'{math.degrees(Tc):4.0f} deg (an extra loop if > standard)')

    rows = []
    others = [np.array(v[:2]) for v in GATES.values()]
    for x in np.arange(-3.5, 4.01, 0.25):
        for y in np.arange(-0.5, 6.01, 0.25):
            p = (float(x), float(y))
            if min(np.linalg.norm(np.array(p) - q) for q in others) < 2.5:
                continue
            for hd in range(90, 271, 5):
                L, T, a, b = route(p, hd, R)
                if not args.saving[0] <= L0 - L <= args.saving[1]:
                    continue
                if T > T0 + math.radians(30):
                    continue
                move = math.hypot(x - G8_NOW[0], y - G8_NOW[1])
                rows.append((move, L0 - L, x, y, hd, L, math.degrees(T), a, b))
    if not rows:
        print('no layout in the saving band without an extra loop')
        return
    rows.sort(key=lambda r: (r[0], -r[1]))
    z6, z1 = GATES['Gate6'][2], GATES['Gate1'][2]
    print(f'\n{len(rows)} layouts save {args.saving[0]:g}-{args.saving[1]:g} m with turns no '
          f'tighter than R and no extra loop. Nearest the current gate:')
    print('  moved   saves  position (x, y, z)     heading  climb  shortcut  words')
    for move, s, x, y, hd, L, T, a, b in rows[:args.top]:
        z = z6 + (z1 - z6) * a[0] / L          # steady climb along the shortcut
        climb = math.degrees(math.atan2(z1 - z6, L))
        print(f'  {move:4.2f} m  {s:4.1f} m  ({x:5.2f}, {y:5.2f}, {z:4.2f})  {hd:6d}  '
              f'{climb:5.1f}  {L:6.1f} m  {a[2]}+{b[2]}')


if __name__ == '__main__':
    main()
