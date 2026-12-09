"""Risk-bounded route planning with learned fear.

One racing skill per route: a fear-critic PPO policy trained on that route
only (track.fork_route r). From its own view of the current state, each
skill's critic predicts the progress it will make, V_r, and the discounted
probability of each failure, H_crash_r (~4 s horizon) and H_catch_r (~1 s).
Before a fork the planner commits to the route whose skill promises the most
progress among those whose predicted failure risk is within the budget
delta (a chance constraint); if no route is, the least risky one:

    risk_r = H_crash_r + H_catch_r          (the two failures exclude each other)
    r* = argmax_{r : risk_r <= delta} V_r      else  argmin_r risk_r

With heads = LONG the risk is read from the long-horizon heads instead
(skills trained with run_chaser --long_gamma): the same two failures over
~10 s, so a route is judged by the fork AND its aftermath; a capture that
comes a few seconds after a bad choice lies outside the ~1 s capture head.

By default it decides ONCE per fork visit, when the option comes into view
(once = True; the evaluation applies a choice only on a new visit): where
the drawn-route skill (track.fork_route_p) was trained to have its route
chosen. With once = False it re-plans every step while the route still
matters, keeping the current route unless another feasible one is better by
`margin` (no flip-flopping between nearly equal routes).

One skill may serve every route (trained with drawn routes): it is then
queried with each route's view of the same state.

Baselines with the same interface (choose(...) -> route per env): a fixed
route, a hand-set trail-gap threshold (also once per visit), and a random
route per fork visit.
"""

import numpy as np


def failure_risk(hazards):
    """[..., 2] (crash, catch) hazards -> expected discounted failure.

    An episode ends at its first failure, so crash and capture exclude each
    other and the risk of either is the SUM of the two hazards (each head
    predicts its own failure's discounted indicator). The product form
    1 - (1 - a)(1 - b) would assume independence and under-count."""
    return np.minimum(1.0, hazards[..., 0] + hazards[..., 1])


SHORT, LONG = (0, 1), (2, 3)  # hazard columns: [crash, capture] per horizon
# One failure cause only (an ablation): the long-horizon crash or capture head.
LONG_CRASH, LONG_TAG = (2,), (3,)


class FearPlanner:
    name = 'planner'

    def __init__(self, skills, budget, margin=0.0, once=True, heads=SHORT, calib=None):
        self.skills = skills  # index = route; NumpyPolicy with value()/hazards()
        self.budget = float(budget)
        self.margin = float(margin)
        self.once = bool(once)
        # Which hazard pair is the risk: SHORT (the heads in the advantage)
        # or LONG (long-horizon heads: a decision judged by its aftermath).
        self.heads = list(heads)
        # Optional per-route recalibration of the risk (fit_calibration.py):
        # calib[r] = (x knots, y knots) of a monotone map predicted -> realised.
        self.calib = calib

    def evaluate(self, obs_by_route):
        """Per env and route: predicted progress V [n, R], all hazard heads
        [n, R, heads] and the failure risk [n, R] from this planner's pair,
        each skill on its own route's view."""
        V = np.stack([s.value(o) for s, o in zip(self.skills, obs_by_route)], 1)
        H = np.stack([s.hazards(o) for s, o in zip(self.skills, obs_by_route)], 1)
        if H.shape[-1] <= max(self.heads):
            raise ValueError(f'hazard heads {self.heads} asked, the skill has '
                             f'{H.shape[-1]} (long heads need run_chaser --long_gamma)')
        sel = H[..., self.heads]
        # Two heads: the failure risk is their sum; one head (an ablation
        # that ignores the other cause): that head alone.
        risk = failure_risk(sel) if sel.shape[-1] == 2 else np.minimum(1.0, sel[..., 0])
        if self.calib is not None:
            risk = apply_calibration(risk, self.calib)
        return V, H, risk

    def choose(self, obs_by_route, current, **_):
        V, _, risk = self.evaluate(obs_by_route)
        n, R = V.shape
        feasible = risk <= self.budget
        score = np.where(feasible, V, -np.inf)
        best = np.argmax(score, 1)
        none = ~feasible.any(1)
        best[none] = np.argmin(risk[none], 1)
        # Stay on the current route if it is feasible and not clearly worse.
        idx = np.arange(n)
        cur = np.clip(current, 0, R - 1)
        stay = (~none) & feasible[idx, cur] & (score[idx, best] < V[idx, cur] + self.margin)
        best[stay] = cur[stay]
        return best


def apply_calibration(risk, calib):
    """risk [n, R] -> recalibrated, route r through its monotone map
    calib[r] = (x, y) (piecewise linear, constant beyond the knots)."""
    out = np.array(risk, dtype=float, copy=True)
    for r, (x, y) in enumerate(calib):
        out[:, r] = np.interp(out[:, r], x, y)
    return out


class FixedRoute:
    def __init__(self, route):
        self.route = int(route)
        self.name = f'fixed{route}'

    def choose(self, obs_by_route, current, **_):
        return np.full(len(current), self.route)


class GapThreshold:
    """Shortcut (route 1) iff the chaser is closer than `gap` trail metres:
    a hand-designed rule that needs the threshold tuned per setting."""
    once = True

    def __init__(self, gap):
        self.gap = float(gap)
        self.name = f'gap{gap:g}'

    def choose(self, obs_by_route, current, trail_gap=None, **_):
        return np.where(trail_gap < self.gap, 1, 0)


class RandomRoute:
    """Route 1 with probability p, drawn once per fork visit."""

    def __init__(self, p, rng):
        self.p, self.rng = float(p), rng
        self.name = f'random{p:g}'
        self.pick = None

    def choose(self, obs_by_route, current, new_visit=None, **_):
        n = len(current)
        if self.pick is None or len(self.pick) != n:
            self.pick = (self.rng.random(n) < self.p).astype(int)
        if new_visit is not None and new_visit.any():
            self.pick[new_visit] = (self.rng.random(new_visit.sum()) < self.p).astype(int)
        return self.pick.copy()
