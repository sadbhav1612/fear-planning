"""Geometry helpers shared by the track builders and reference laps: unit
vectors, cubic Hermite segments, a quadrotor attitude along a path, and the
gate rotation that faces a given direction.
"""

import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def unit(v):
    return v / np.linalg.norm(v)


def hermite(p0, t0, p1, t1, k=1.0, n=400):
    """Cubic Hermite from (p0, direction t0) to (p1, direction t1)."""
    L = k * np.linalg.norm(p1 - p0)
    s = np.linspace(0, 1, n)[:, None]
    m0, m1 = L * unit(t0), L * unit(t1)
    return ((2 * s**3 - 3 * s**2 + 1) * p0 + (s**3 - 2 * s**2 + s) * m0
            + (-2 * s**3 + 3 * s**2) * p1 + (s**3 - s**2) * m1)


def attitude(v, dt):
    """Thrust along a + g; body x along the velocity, perpendicular to it."""
    a = np.gradient(v, dt, axis=0)
    out, last = [], np.array([1.0, 0.0, 0.0])
    for vi, ai in zip(v, a):
        z = unit(ai + 9.81 * UP)
        x = vi - (vi @ z) * z
        x = unit(x) if np.linalg.norm(x) > 0.3 else last
        last = x
        y = np.cross(z, x)
        out.append(np.column_stack([x, y, z]).reshape(9))
    return np.array(out)


def quat_of(n):
    """Rotation (w x y z) whose local +x is the unit vector n (no roll)."""
    yaw = math.atan2(n[1], n[0])
    climb = math.asin(max(-1.0, min(1.0, n[2])))
    y, c = yaw / 2, -climb / 2
    w1, z1 = math.cos(y), math.sin(y)
    w2, y2 = math.cos(c), math.sin(c)
    return [round(w1 * w2, 5), round(-z1 * y2, 5), round(w1 * y2, 5), round(z1 * w2, 5)]
