# Planning with Learned Fear: method code and results

Code of the method, configurations and per-run results for the anonymous
ICAPS 2027 submission *Planning with Learned Fear: Risk-Bounded Route Choice
for Quadrotor Racing under Pursuit*. The simulation environment is not part of
this release; [INTEGRATION.md](INTEGRATION.md) lists what the method needs
from it. Trained models will be released with the final version.

## Contents

| Path | What |
|---|---|
| `chaser/rl/fear_ppo.py`, `chaser/rl/fear_policies.py` | the fear critic: hazard heads, per-stream GAE and the combined advantage, long-horizon heads |
| `chaser/rl/fear_planner.py` | the risk-bounded planner and the baselines (fixed, gap rule, random); numpy only |
| `chaser/rl/np_policy.py` | numpy forward pass of a trained skill (value and hazards), as the planner queries it |
| `chaser/scripts/fit_calibration.py` | per-route recalibration of the long-horizon risk |
| `chaser/scripts/q1_table.py`, `q23_table.py`, `ablation_table.py`, `v6_paper_numbers.py` | the paper's tables and numbers, from `chaser/saved/` |
| `chaser/scripts/design_shortcut.py` | placement of the shortcut gate |
| `chaser/render/trinity_track.py` | builds the Trinity track and its reference lap |
| `chaser/figures/fig_calibration.py`, `fig_strengths.py` | Figures 3 and 4 |
| `chaser/configs/` | environment configurations and tracks (`chaser_v6.yaml`: Split-S; `chaser_splits_fork_v6.yaml`: the fork track; `chaser_trinity_v6.yaml`: Trinity) |
| `chaser/slurm/campaign_*.txt` | every training run of the paper, one per line: `tag arm algo seed [arguments]` |
| `chaser/saved/` | per-run results (evaluation summaries, configurations, training curves; no models) |

Names in the results: `unaware` = calm racer; `fearS` = the fear critic (tag
horizon 0.98, crash 0.995); `fearM` = fear-m (matched horizons); `sk6_w05` =
the planner's skill on the fork track; `e2e6_w05` = the end-to-end racer;
`SplitSFork2` = the fork track.

| Campaign | Paper |
|---|---|
| `campaign_q1_splits.txt` | Q1 on Split-S (Table 1) |
| `campaign_trinity.txt` | Q1 on Trinity |
| `campaign_fork_v6.txt` | the planner's skill and the end-to-end racer (Q2-Q3) |
| `campaign_pilot_v6.txt`, `campaign_pilot_v6b.txt` | pilots (supplement) |

## Reproduce the paper's numbers

Python 3.7 with `numpy scipy matplotlib ruamel.yaml`. From this folder:

```bash
# Table 1 and the Q1 tests (Split-S), and Trinity
python chaser/scripts/q1_table.py q1_splits --arms unaware blind aware fearS fearM \
    --compare fearS:aware fearS:unaware fearM:aware fearM:fearS
python chaser/scripts/q1_table.py tri --arms aware fearS --compare fearS:aware
# Table 2 (budget) and the route policies on the evaluation races
python chaser/scripts/q23_table.py chaser/saved/planner_eval_sk6_w05_s* --primary planner_long:0 planner_long_cal:0
# Table 3 (route policies on the fresh test races)
python chaser/scripts/q23_table.py chaser/saved/planner_confirm_sk6_w05_s* --primary planner_long:0
# Table 4 (ablations of the planner, evaluation races)
python chaser/scripts/ablation_table.py
# recalibration errors and per-strength numbers of Q2-Q3
python chaser/scripts/v6_paper_numbers.py
# Figure 3 (hazard calibration) and Figure 4 (route policies by chaser strength)
python chaser/figures/fig_calibration.py chaser/saved/calibration_v6_fearS_s0-9.json --out calibration.pdf
python chaser/figures/fig_strengths.py --out strengths.pdf
# the Trinity track and its reference lap
python chaser/render/trinity_track.py
```

The end-to-end racers' test races are in `chaser/saved/e2e6_w05_*/eval`; the
pilots in `p6_b*`, `p6u_*`, `f6b_*`, `planner_eval_f6b_*` and `gaptune_v6/`.

What `chaser/saved/` holds, to keep this repository small: every evaluation
summary; the planner's per-visit logs of the fork skill's evaluation,
calibration and test races (the Q2 numbers need them); each run's
configuration and track; and its training curve (`progress.csv`) thinned to
every 10th update.
