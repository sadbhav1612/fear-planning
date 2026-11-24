# Integrating the fear critic and the planner

This release contains the method. The simulation environment (a quadrotor
racing environment with a trail-following chaser, built on Flightmare) and
the PPO base classes the fear critic extends are not part of it. This page
lists what the method needs from them.

## 1. The fear critic (`chaser/rl/fear_ppo.py`, `chaser/rl/fear_policies.py`)

`FearPPO2` subclasses a PPO2 implementation (Stable-Baselines 2.10.1's PPO2
as adapted in Flightmare's `rpg_baselines`, with a tanh-squashed Gaussian
policy); from it, it uses `PPO2` and `swap_and_flatten`.
`FearMlpPolicy` extends that package's `FeedForwardPolicy` (`mlp_extractor`):
on the critic's trunk it adds two hazard logits, crash and tag, and with
`long_gamma` two more, the same failures over a longer horizon.

What the environment must provide:

- The reward contains `-P` on the step where an episode fails
  (`rl.failure_penalty`, *P* = 20 in the paper); `FearPPO2` adds it back to
  recover the progress stream (Eq. 4 of the paper).
- On that step, `info['extra_info']` names the cause: `caught > 0.5` for a
  tag, or any of `CRASH_KEYS = ('gate_crashed', 'ground', 'box_exit',
  'stalled')` for a crash. The two never occur together.

Construction, as in the paper:

```python
from chaser.rl.fear_policies import FearMlpPolicy
from chaser.rl.fear_ppo import FearPPO2

model = FearPPO2(policy=FearMlpPolicy, env=env, failure_penalty=20.0,
                 crash_gamma=0.995, hazard_gamma=0.98,   # crash and tag heads
                 long_gamma=0.998,                        # planning heads (fork track)
                 policy_kwargs=dict(net_arch=[dict(pi=[128, 128], vf=[128, 128])],
                                    act_fun=tf.nn.tanh),
                 gamma=0.995, lam=0.95, n_steps=500, nminibatches=4, noptepochs=10,
                 learning_rate=3e-4, ent_coef=0.003, vf_coef=0.5, max_grad_norm=0.5,
                 cliprange=0.2)
```

`fear_targets` computes one GAE per stream (progress, crash, tag) and
combines them into the policy's advantage. With `hazard_gamma = crash_gamma
= gamma` (the paper's fear-m) the combined advantage equals PPO's GAE for the
same reward and baseline (Proposition 1). The long-horizon heads are fitted
to their own targets and never enter the advantage.

## 2. The planner (`chaser/rl/fear_planner.py`, numpy only)

```python
from chaser.rl.fear_planner import FearPlanner, LONG, GapThreshold, FixedRoute, RandomRoute
from chaser.rl.np_policy import NumpyPolicy

skill = NumpyPolicy('run/model.zip', 'run/obs_rms.pkl')   # one skill flies both routes
planner = FearPlanner([skill, skill], budget=0.0, heads=LONG, once=True)
route = planner.choose(obs_by_route, current_route)       # route index per environment
```

- `obs_by_route[r]`: the skill's observation of the current state with the
  gates of route *r* in its gate slots. The environment provides it; the
  planner asks the same critic about every route.
- `choose` is called when the fork comes into view (where the route was
  drawn during training). It returns the route with the most predicted
  progress `V` among those whose predicted risk (crash + tag hazards) is
  within `budget`, else the least risky route (`budget = 0`, the paper's
  least-risk routing).
- `calib`: per-route isotonic maps of the long-horizon risk, fitted by
  `chaser/scripts/fit_calibration.py` from fixed-route visit logs.
- Baselines with the same interface: `FixedRoute(r)`, `GapThreshold(gap)`
  (the shortcut when the chaser is less than `gap` metres of trail behind;
  16 m in the paper), `RandomRoute(p, rng)`.
