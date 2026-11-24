"""Build a new short track, Trinity: the three standard tracks in one lap
(user, 2026-11-02: "a new track combining split s, infinity and ellipse").

  Infinity  seen from above the lap is a figure-8; its two diagonals cross at
            the centre, one above the other (an over-under crossing)
  Ellipse   the right lobe is an arc of an ellipse (3:2, like Ellipse.yaml),
            flown flat with three gates on it (Gate1-3)
  Split-S   the left lobe ends in Split-S.yaml's signature: Gate5 stacked on
            top of Gate6; through Gate5 heading west, a half loop down
            (upside down at the top), back east through Gate6
  Gate4 and Gate7 sit on the left lobe's north (high) and south (low) sides.

Hidden gates (virtual: invisible waypoints, never a crash) along the lap
hold the racers to the shape, as on OmTrack.

Writes: chaser/render/races/trinity_ref.npz/.json (the reference lap, in
record_race.py's format), configs/tracks/Trinity.yaml (the 7 real gates),
configs/tracks/Trinity_train.yaml (lap order with hidden gates) and
render/drafts/trinity_preview.png (top view and 3-D view).

Usage (from the flightmare root):
  python -I chaser/render/trinity_track.py
"""

import argparse
import json
import os
import sys

import numpy as np
from ruamel.yaml import YAML

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from track_geometry import UP, attitude, hermite, quat_of, unit  # noqa: E402

DT = 0.02
TRACKS = os.path.join(ROOT, 'chaser', 'configs', 'tracks')
GATE_SCALE = 0.604  # Split-S gates: 1.21 m
E_, W_ = np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', type=float, default=6.0, help='ellipse semi-axis along x (m)')
    ap.add_argument('--b', type=float, default=4.0, help='ellipse semi-axis along y (m)')
    ap.add_argument('--flat', type=float, default=2.5, help='height of the ellipse lobe (m)')
    ap.add_argument('--tip', type=float, default=-8.6, help='x of the Split-S gates (m)')
    ap.add_argument('--top', type=float, default=3.6, help='Split-S top gate height (m)')
    ap.add_argument('--bottom', type=float, default=1.1, help='Split-S bottom gate height (m)')
    ap.add_argument('--lead', type=float, default=0.5, help='straight past the Split-S gates (m)')
    ap.add_argument('--lobe_x', type=float, default=-4.2, help='x of Gate4 / Gate7 (m)')
    ap.add_argument('--lobe_w', type=float, default=2.6, help='half-width of the left lobe (m)')
    ap.add_argument('--hi', type=float, default=3.0, help='height of the high pass at the centre')
    ap.add_argument('--lo', type=float, default=1.9, help='height of the low pass at the centre')
    ap.add_argument('--speed', type=float, default=6.0)
    ap.add_argument('--smooth', type=float, default=0.4)
    ap.add_argument('--wp_every', type=float, default=3.5, help='hidden gate spacing (m)')
    ap.add_argument('--wp_width', type=float, default=3.0)
    args = ap.parse_args()
    a, b, zf = args.a, args.b, args.flat
    c45 = np.sqrt(0.5)
    cx = a * c45 + b * c45            # the diagonals leave the centre at 45 deg

    def ell(t):                        # the ellipse lobe, flown clockwise
        return np.array([cx + a * np.cos(t), b * np.sin(t), zf])

    def ell_dir(t):                    # clockwise = decreasing t
        return unit(np.array([a * np.sin(t), -b * np.cos(t), 0.0]))

    g = {
        'Gate1': (ell(np.pi / 2), ell_dir(np.pi / 2)),
        'Gate2': (ell(0.0), ell_dir(0.0)),
        'Gate3': (ell(-np.pi / 2), ell_dir(-np.pi / 2)),
        'Gate4': (np.array([args.lobe_x, args.lobe_w, 0.5 * (args.hi + args.top)]), W_),
        'Gate5': (np.array([args.tip, 0.0, args.top]), W_),
        'Gate6': (np.array([args.tip, 0.0, args.bottom]), E_),
        'Gate7': (np.array([args.lobe_x, -args.lobe_w, 0.5 * (args.lo + args.bottom) + 0.15]), E_),
    }
    O_hi, O_lo = np.array([0.0, 0.0, args.hi]), np.array([0.0, 0.0, args.lo])
    d_hi = unit(np.array([-1.0, 1.0, 0.12]))      # NW, climbing to the Split-S
    d_lo = unit(np.array([1.0, 1.0, 0.10]))       # NE, climbing to the ellipse
    pieces = []

    def add(label, P):
        pieces.append((label, np.asarray(P)))

    t0, t1 = 3 * np.pi / 4, -3 * np.pi / 4
    add('Infinity  the low pass of the crossing', hermite(O_lo, d_lo, ell(t0), ell_dir(t0)))
    ts = np.linspace(t0, t1, 1200)
    add('Ellipse  the right lobe', np.array([ell(t) for t in ts]))
    add('Infinity  the high pass of the crossing', hermite(ell(t1), ell_dir(t1), O_hi, d_hi))
    p4, p5, p6, p7 = (g[k][0] for k in ('Gate4', 'Gate5', 'Gate6', 'Gate7'))
    add('the left lobe, north side', hermite(O_hi, d_hi, p4, W_))
    add('the left lobe, north side', hermite(p4, W_, p5, W_))
    # Split-S: on past Gate5, a half loop down in the vertical plane, back
    # over the same line under it and through Gate6.
    R = 0.5 * (args.top - args.bottom)
    xc = args.tip - args.lead
    phi = np.linspace(0, np.pi, 600)
    loop = np.column_stack([xc - R * np.sin(phi), np.zeros_like(phi),
                            args.bottom + R + R * np.cos(phi)])
    lead_in = p5 + W_ * np.linspace(0, args.lead, 60)[:, None]
    lead_out = loop[-1] + E_ * np.linspace(0, args.lead, 60)[:, None]
    add('Split-S  half loop down, Gate5 over Gate6', np.vstack([lead_in, loop[1:], lead_out[1:]]))
    add('the left lobe, south side', hermite(p6, E_, p7, E_))
    add('the left lobe, south side', hermite(p7, E_, O_lo, d_lo))

    path = np.vstack([q if k == 0 else q[1:] for k, (_, q) in enumerate(pieces)])
    ends = np.cumsum([np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)) for _, q in pieces])
    sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    t = np.arange(0, sl[-1] / args.speed, DT)
    P = np.column_stack([np.interp(t * args.speed, sl, path[:, k]) for k in range(3)])
    kk = max(1, int(round(args.smooth / (args.speed * DT))))
    for _ in range(2):
        pad = np.vstack([P[-kk:], P, P[:kk]])  # the lap is closed: wrap round
        c = np.cumsum(np.vstack([np.zeros((1, 3)), pad]), 0)
        P = (c[2 * kk + 1:] - c[:-2 * kk - 1]) / (2 * kk + 1)

    def crossings(c, nrm, width):
        d = (P - c) @ nrm
        out = []
        for k in range(1, len(P)):
            if d[k - 1] < 0 <= d[k]:
                ip = P[k - 1] + (P[k] - P[k - 1]) * d[k - 1] / (d[k - 1] - d[k])
                if np.linalg.norm(ip - c) <= width / 2:
                    out.append(k)
        return out

    # The lap starts (and the racer spawns) 1.5 m before Gate1, the start
    # gate on top of the ellipse, so a lap from the start passes every gate.
    T = len(P)
    roll = (crossings(*g['Gate1'], 2 * GATE_SCALE)[0] - int(round(1.5 / (args.speed * DT)))) % T
    P = np.roll(P, -roll, axis=0)
    V = np.gradient(P, DT, axis=0)
    V[0], V[-1] = (P[1] - P[-1]) / (2 * DT), (P[0] - P[-2]) / (2 * DT)  # closed lap

    def shifted(i0, i1):
        """Sample range [i0, i1) of the unrolled lap, after the roll (split in two if it wraps)."""
        a0, a1 = (i0 - roll) % T, (i1 - roll) % T
        return [(a0, a1)] if a0 < a1 else [(a0, T), (0, a1)]

    real = {nm: dict(position=[round(float(x), 3) for x in c], normal=n) for nm, (c, n) in g.items()}
    passes = []
    for name, r in real.items():
        ks = crossings(np.array(r['position']), r['normal'], 2 * GATE_SCALE)
        if len(ks) != 1:
            raise SystemExit(f'{name}: the reference lap passes it {len(ks)} times (want 1)')
        passes += [(k, name) for k in ks]
    # Hidden gates every ~wp_every m, 2 m clear of the real gates' passes and
    # out of the Split-S (where the line folds back under itself).
    Ls = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    seg_idx = [(lab, r) for (lab, _), a0, a1 in zip(pieces, np.concatenate([[0], ends[:-1]]), ends)
               for r in shifted(int(round(a0 / args.speed / DT)), int(round(a1 / args.speed / DT)))]
    folds = [(Ls[min(i0, T - 1)], Ls[min(i1, T - 1)]) for lab, (i0, i1) in seg_idx
             if lab.startswith('Split-S')]
    taken = [Ls[k] for k, _ in passes]
    wps = []
    for L0 in np.arange(args.wp_every / 2, Ls[-1], args.wp_every):
        if any(lo - 1.5 <= L0 <= hi + 1.5 for lo, hi in folds):
            continue
        if any(abs(L0 - x) < 2.0 for x in taken):
            continue
        k = int(np.searchsorted(Ls, L0))
        wps.append((k, f'WP{len(wps) + 1:02d}'))
    hidden = {nm: dict(position=[round(float(x), 3) for x in P[k]], normal=unit(V[k]))
              for k, nm in wps}
    lap_order = [nm for _, nm in sorted(passes + wps)]
    first = lap_order.index('Gate1')
    lap_order = lap_order[first:] + lap_order[:first]

    def gate_yaml(r, virtual=False):
        d = {'position': r['position'], 'rotation': quat_of(r['normal']), 'dir': 1}
        if virtual:
            d.update(width=args.wp_width, virtual=True)
        else:
            d['scale'] = [GATE_SCALE] * 3
        return d

    start = [round(float(x), 3) for x in P[0]]
    yml = YAML(typ='safe', pure=True)
    head = ('# Trinity: our short track combining Split-S, Infinity and Ellipse\n'
            '# (2026-11-02); generated by chaser/render/trinity_track.py (do not edit).\n')
    phys = {'goal_pos': real['Gate1']['position'], 'start_pos': start,
            'gates': {nm: gate_yaml(r) for nm, r in real.items()}, 'N': 7}
    with open(os.path.join(TRACKS, 'Trinity.yaml'), 'w') as f:
        f.write(head + '# The 7 real gates.\n')
        yml.dump(phys, f)
    train = {'goal_pos': real['Gate1']['position'], 'start_pos': start,
             'gate_order': lap_order,
             'gates': {**{nm: gate_yaml(r) for nm, r in real.items()},
                       **{nm: gate_yaml(r, True) for nm, r in hidden.items()}},
             'N': len(lap_order)}
    with open(os.path.join(TRACKS, 'Trinity_train.yaml'), 'w') as f:
        f.write(head + '# TRAINING track: lap order, hidden gates WP*.\n')
        yml.dump(train, f)

    Rm = attitude(V, DT)
    lag = int(0.6 / DT)
    ch = np.vstack([P[-lag:], P[:-lag]])
    arrays = dict(ev_p=P[:, None], ev_v=V[:, None], ev_R=Rm[:, None], ch_p=ch[:, None],
                  ch_v=np.gradient(ch, DT, axis=0)[:, None], route=np.zeros((T, 1), int),
                  window=np.zeros((T, 1), bool), risk=np.full((T, 1, 2), np.nan),
                  value=np.full((T, 1, 2), np.nan), gap=np.full((T, 1), 3.6),
                  gates_passed=np.zeros((T, 1)), alive=np.ones((T, 1), bool),
                  gate_idx=np.zeros((T, 1)))
    os.makedirs(os.path.join(HERE, 'races'), exist_ok=True)
    os.makedirs(os.path.join(HERE, 'drafts'), exist_ok=True)
    out = os.path.join(HERE, 'races', 'trinity_ref')
    np.savez_compressed(out + '.npz', **arrays)
    meta = dict(settings=dict(dt=DT, strength=None, preview=True, speed=args.speed),
                start=start,
                gates=[dict(name=nm, position=r['position'], quaternion=quat_of(r['normal']),
                            width=2 * GATE_SCALE) for nm, r in real.items()],
                fork=[], decisions=[], t_end=[T * DT], ending=['reference'], pick=0,
                pick_took_both_routes=None,
                segments=[dict(label=lab, start=int(i0), end=int(i1))
                          for lab, (i0, i1) in sorted(seg_idx, key=lambda x: x[1])
                          if not lab.startswith('the left')])
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=1)

    # The crossing: how far apart in height the two passes are where they cross.
    xy = P[:, :2]
    near = np.where(np.linalg.norm(xy, axis=1) < 0.6)[0]
    runs = np.split(near, np.where(np.diff(near) > 5)[0] + 1)
    zc = sorted(float(P[r[np.argmin(np.linalg.norm(xy[r], axis=1))], 2]) for r in runs if len(r))
    acc = np.linalg.norm(np.gradient(V, DT, axis=0), axis=1)
    print(f'Trinity: lap {Ls[-1]:.1f} m, {T * DT:.1f} s at {args.speed} m/s; '
          f'x {P[:, 0].min():.1f}..{P[:, 0].max():.1f}, y {P[:, 1].min():.1f}..{P[:, 1].max():.1f}, '
          f'z {P[:, 2].min():.1f}..{P[:, 2].max():.1f} m; peak accel {acc.max():.0f} m/s2; '
          f'crossing heights {np.round(zc, 2)} m')
    print(f'{len(lap_order)} passes per lap ({len(wps)} hidden): {" ".join(lap_order)}')
    preview(P, real, hidden, os.path.join(HERE, 'drafts', 'trinity_preview.png'))


def preview(P, real, hidden, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_subplot(1, 2, 1)
    seg = np.stack([P[:-1, :2], P[1:, :2]], axis=1)
    z = 0.5 * (P[:-1, 2] + P[1:, 2])
    lc = LineCollection(seg, cmap='viridis', linewidths=3)
    lc.set_array(z)
    ax.add_collection(lc)
    fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.02, label='height (m)')
    for nm, r in real.items():
        c, n = np.array(r['position']), r['normal']
        s = np.array([-n[1], n[0]]) * GATE_SCALE
        ax.plot([c[0] - s[0], c[0] + s[0]], [c[1] - s[1], c[1] + s[1]], color='#d62728', lw=4)
        off = {'Gate5': (0.5, 0.5), 'Gate6': (0.5, -0.9)}.get(nm, (0.35, 0.35))
        ax.annotate(nm.replace('Gate', ''), c[:2] + np.array(off), fontsize=11, weight='bold')
    for r in hidden.values():
        ax.plot(*r['position'][:2], 'o', ms=3, color='#1f77b4', alpha=0.6)
    ax.plot(*P[0, :2], 'k*', ms=10)
    ax.set_xlim(P[:, 0].min() - 1.5, P[:, 0].max() + 1.5)
    ax.set_ylim(P[:, 1].min() - 1.5, P[:, 1].max() + 1.5)
    ax.set_aspect('equal')
    ax.grid(alpha=0.25)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('from above (red = gates, blue dots = hidden gates, * = start)', fontsize=9)
    ax3 = fig.add_subplot(1, 2, 2, projection='3d')
    ax3.plot(*P.T, color='#444', lw=1.6)
    for nm, r in real.items():
        c, n = np.array(r['position']), r['normal']
        s = unit(np.cross(n, UP)) * GATE_SCALE
        u = unit(np.cross(s, n)) * GATE_SCALE
        sq = np.array([c - s - u, c + s - u, c + s + u, c - s + u, c - s - u])
        ax3.plot(*sq.T, color='#d62728', lw=2)
        ax3.text(*(c + UP * 0.9), nm.replace('Gate', ''), fontsize=9, weight='bold')
    ax3.set_box_aspect((np.ptp(P[:, 0]), np.ptp(P[:, 1]), 2.5 * np.ptp(P[:, 2])))
    ax3.view_init(elev=24, azim=-62)
    ax3.set_title('3-D (height x2.5)', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print('preview', out)


if __name__ == '__main__':
    main()
