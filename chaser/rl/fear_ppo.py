"""Fear-critic PPO (working name): PPO with a decomposed critic.

The reward of the chaser env with a uniform failure penalty P is
    r_t = r_prog_t - P * (c_t + k_t)
with c_t = 1 on a crash ending (gate crash, ground, box exit, stall timeout)
and k_t = 1 when caught. A stall (no gate for rl.stall_timeout s) is a crash:
the planner's risk must see every failure the evaluation counts, and with
crash_gamma = gamma the policy's advantage is the same either way. The critic estimates each part separately: the progress return V
(discount gamma) and two hazards H_crash, H_catch (discounted probabilities,
discount hazard_gamma). H_catch is the agent's fear: its learned chance of
being caught soon (Fanselow and Lester's predatory imminence, made learnable).

Each part gets its own GAE, and the policy uses
    A = A_prog - w_crash * A_crash - w_catch * A_catch,   w_* = P by default.
GAE is linear in the rewards and baselines, so with hazard_gamma = crash_gamma
= gamma and hazard_lam = lam this is exactly PPO's advantage with the baseline
V - P * (H_crash + H_catch): the objective is unchanged and only the critic's
structure differs (the clean ablation). hazard_gamma (capture) < gamma weights
imminent capture over distant capture, which does change the objective; the
crash head keeps its own crash_gamma (default gamma), because a short crash
horizon makes crashes beyond it look free (seen in the first fearI run).

Long-horizon heads (long_gamma set): two more hazard heads predict the same
two failures discounted with long_gamma (e.g. 0.998, ~10 s), so a planner
can judge a decision by its aftermath and not only by the next second.
They are trained like the others (cross-entropy on lambda-returns, their own
loss term, so the original heads keep their loss weight) but NEVER enter the
advantage: the policy objective is the same as without them.

Crash budget (constrained version): with crash_budget set (crashes per second
of flight), w_crash becomes a Lagrange multiplier, updated after every rollout
    w_crash <- clip(w_crash * exp(lambda_lr * (rate - budget) / budget))
so the crash rate is held at the budget: fear can no longer buy escape
attempts with unlimited crash risk (the panic of unconstrained Evaders). The
update runs only once constraint_active is set (the runner sets it when the
Chaser wakes), so a novice's early crashes cannot inflate it.

Built on the frozen chaser.rl.ppo2.PPO2; nothing there is modified.
"""

import time
from collections import deque

import numpy as np
import tensorflow as tf
from stable_baselines.common import (SetVerbosity, TensorboardWriter,
                                     explained_variance, tf_util)
from stable_baselines.common.math_util import safe_mean
from stable_baselines.common.runners import AbstractEnvRunner
from stable_baselines.common.schedules import get_schedule_fn

from chaser.rl.fear_policies import N_HAZARDS
from chaser.rl.ppo2 import PPO2, swap_and_flatten

CRASH_KEYS = ('gate_crashed', 'ground', 'box_exit', 'stalled')


def gae(rewards, values, dones, last_values, last_dones, gamma, lam):
    """GAE over [T, N] arrays (dones[t] = episode ended BEFORE step t, as in
    the PPO2 runner). Returns the advantages."""
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(T)):
        if t == T - 1:
            nonterminal = 1.0 - last_dones
            next_values = last_values
        else:
            nonterminal = 1.0 - dones[t + 1]
            next_values = values[t + 1]
        delta = rewards[t] + gamma * next_values * nonterminal - values[t]
        adv[t] = last = delta + gamma * lam * nonterminal * last
    return adv


def fear_targets(mb_rew, mb_crash, mb_catch, mb_val, mb_hz, mb_dones, last_v, last_hz,
                 last_d, *, failure_penalty, gamma, lam, crash_gamma, hazard_gamma,
                 hazard_lam, w_crash, w_catch, long_gamma=None):
    """One rollout [T, N] -> (advantages, value returns, hazard targets
    [T, N, heads], stats). The advantage reads hazard heads 0 and 1 only;
    with long_gamma, heads 2 and 3 (crash, capture) get targets and nothing
    else, so they cannot change the policy update."""
    # The env reward contains -P per failure ending; put it back to get the
    # progress stream, so each part has its own critic and GAE.
    P = failure_penalty
    prog = mb_rew + P * (mb_crash + mb_catch)
    a_prog = gae(prog, mb_val, mb_dones, last_v, last_d, gamma, lam)
    a_crash = gae(mb_crash, mb_hz[..., 0], mb_dones, last_hz[:, 0], last_d,
                  crash_gamma, hazard_lam)
    a_catch = gae(mb_catch, mb_hz[..., 1], mb_dones, last_hz[:, 1], last_d,
                  hazard_gamma, hazard_lam)
    # w_crash is the (possibly adapted) multiplier; w_catch stays fixed.
    advs = a_prog - w_crash * a_crash - w_catch * a_catch
    returns = a_prog + mb_val
    targets = [a_crash + mb_hz[..., 0], a_catch + mb_hz[..., 1]]
    stats = dict(h_crash=float(mb_hz[..., 0].mean()),
                 h_catch=float(mb_hz[..., 1].mean()),
                 h_catch_p90=float(np.percentile(mb_hz[..., 1], 90)),
                 crash_endings=float(mb_crash.sum()),
                 catch_endings=float(mb_catch.sum()))
    if long_gamma:
        for h, stream in ((2, mb_crash), (3, mb_catch)):
            a_long = gae(stream, mb_hz[..., h], mb_dones, last_hz[:, h], last_d,
                         long_gamma, hazard_lam)
            targets.append(a_long + mb_hz[..., h])
        stats['h_crash_long'] = float(mb_hz[..., 2].mean())
        stats['h_catch_long'] = float(mb_hz[..., 3].mean())
    return advs, returns, np.clip(np.stack(targets, -1), 0.0, 1.0), stats


class FearPPO2(PPO2):
    def __init__(self, policy, env, failure_penalty, hazard_gamma=None,
                 hazard_lam=None, hz_coef=1.0, fear_weights=None,
                 crash_gamma=None, crash_budget=None, sim_dt=0.02,
                 lambda_lr=0.05, lambda_max_mult=10.0, long_gamma=None, **kwargs):
        if failure_penalty <= 0:
            raise ValueError('fear-critic PPO needs the uniform failure penalty '
                             '(rl.failure_penalty > 0, no ramp)')
        self.failure_penalty = float(failure_penalty)
        # Long-horizon heads (predictions only): 4 hazard outputs instead of 2.
        self.long_gamma = long_gamma
        self.n_hazards = N_HAZARDS + (2 if long_gamma else 0)
        kwargs['policy_kwargs'] = dict(kwargs.get('policy_kwargs') or {},
                                       n_hazards=self.n_hazards)
        self.hazard_gamma = hazard_gamma      # capture head
        self.crash_gamma = crash_gamma        # crash head
        self.hazard_lam = hazard_lam
        self.hz_coef = hz_coef
        # (w_crash, w_catch): how much each hazard costs in the advantage.
        self.fear_weights = tuple(fear_weights) if fear_weights is not None \
            else (self.failure_penalty, self.failure_penalty)
        # Crash budget: w_crash becomes a Lagrange multiplier.
        self.crash_budget = crash_budget      # crashes per second, None = off
        self.sim_dt = sim_dt
        self.lambda_lr = lambda_lr
        self.lambda_bounds = (self.fear_weights[0],
                              lambda_max_mult * self.fear_weights[0])
        self.lambda_crash = self.fear_weights[0]
        self.constraint_active = False
        self._crash_rate_ema = None
        super().__init__(policy, env, **kwargs)
        if self.hazard_gamma is None:
            self.hazard_gamma = self.gamma
        if self.crash_gamma is None:
            self.crash_gamma = self.gamma
        if self.hazard_lam is None:
            self.hazard_lam = self.lam

    def _update_lambda(self, crash_endings):
        """Dual ascent on the crash budget (multiplicative, bounded)."""
        rate = crash_endings / (self.n_batch * self.sim_dt)  # crashes / s
        self._crash_rate_ema = rate if self._crash_rate_ema is None else \
            0.9 * self._crash_rate_ema + 0.1 * rate
        if self.crash_budget and self.constraint_active:
            # At most +-2% per update: a penalty that jumps kills learning
            # (the CVaR runs), and right after waking the rate is still high.
            step = self.lambda_lr * (self._crash_rate_ema - self.crash_budget) \
                / self.crash_budget
            lo, hi = self.lambda_bounds
            self.lambda_crash = float(np.clip(
                self.lambda_crash * np.exp(np.clip(step, -0.02, 0.02)), lo, hi))
        return rate

    def setup_model(self):
        with SetVerbosity(self.verbose):
            self.n_batch = self.n_envs * self.n_steps
            self.graph = tf.Graph()
            with self.graph.as_default():
                self.set_random_seed(self.seed)
                self.sess = tf_util.make_session(num_cpu=self.n_cpu_tf_sess,
                                                 graph=self.graph)
                act_model = self.policy(self.sess, self.observation_space,
                                        self.action_space, self.n_envs, 1, None,
                                        reuse=False, **self.policy_kwargs)
                with tf.variable_scope("train_model", reuse=True,
                                       custom_getter=tf_util.outer_scope_getter(
                                           "train_model")):
                    train_model = self.policy(
                        self.sess, self.observation_space, self.action_space,
                        self.n_envs // self.nminibatches, self.n_steps, None,
                        reuse=True, **self.policy_kwargs)

                with tf.variable_scope("loss", reuse=False):
                    self.action_ph = train_model.pdtype.sample_placeholder(
                        [None], name="action_ph")
                    self.advs_ph = tf.placeholder(tf.float32, [None], name="advs_ph")
                    self.rewards_ph = tf.placeholder(tf.float32, [None], name="rewards_ph")
                    self.hz_targets_ph = tf.placeholder(
                        tf.float32, [None, self.n_hazards], name="hz_targets_ph")
                    self.old_neglog_pac_ph = tf.placeholder(
                        tf.float32, [None], name="old_neglog_pac_ph")
                    self.old_vpred_ph = tf.placeholder(tf.float32, [None], name="old_vpred_ph")
                    self.learning_rate_ph = tf.placeholder(tf.float32, [], name="learning_rate_ph")
                    self.clip_range_ph = tf.placeholder(tf.float32, [], name="clip_range_ph")

                    neglogpac = train_model.proba_distribution.tanh_neglogp(self.action_ph)
                    self.entropy = tf.reduce_mean(train_model.proba_distribution.entropy())

                    # Progress value: clipped value loss exactly as PPO2.
                    self.clip_range_vf_ph = self.clip_range_ph
                    self.cliprange_vf = self.cliprange
                    vpred = train_model.value_flat
                    vpred_clipped = self.old_vpred_ph + tf.clip_by_value(
                        vpred - self.old_vpred_ph, -self.clip_range_vf_ph,
                        self.clip_range_vf_ph)
                    self.vf_loss = .5 * tf.reduce_mean(tf.maximum(
                        tf.square(vpred - self.rewards_ph),
                        tf.square(vpred_clipped - self.rewards_ph)))
                    # Hazards: cross-entropy against [0, 1] lambda-returns.
                    # The long-horizon heads get their own term, so the
                    # original two keep exactly their loss weight.
                    ce = tf.nn.sigmoid_cross_entropy_with_logits(
                        labels=self.hz_targets_ph, logits=train_model.hz_logits)
                    self.hz_loss = tf.reduce_mean(ce[:, :N_HAZARDS])
                    if self.n_hazards > N_HAZARDS:
                        self.hz_loss += tf.reduce_mean(ce[:, N_HAZARDS:])

                    ratio = tf.exp(self.old_neglog_pac_ph - neglogpac)
                    pg_losses = -self.advs_ph * ratio
                    pg_losses2 = -self.advs_ph * tf.clip_by_value(
                        ratio, 1.0 - self.clip_range_ph, 1.0 + self.clip_range_ph)
                    self.pg_loss = tf.reduce_mean(tf.maximum(pg_losses, pg_losses2))
                    self.approxkl = .5 * tf.reduce_mean(
                        tf.square(neglogpac - self.old_neglog_pac_ph))
                    self.clipfrac = tf.reduce_mean(tf.cast(tf.greater(
                        tf.abs(ratio - 1.0), self.clip_range_ph), tf.float32))
                    loss = (self.pg_loss - self.entropy * self.ent_coef +
                            self.vf_loss * self.vf_coef + self.hz_loss * self.hz_coef)

                    with tf.variable_scope('model'):
                        self.params = tf.trainable_variables()
                    grads = tf.gradients(loss, self.params)
                    if self.max_grad_norm is not None:
                        grads, _ = tf.clip_by_global_norm(grads, self.max_grad_norm)
                    grads = list(zip(grads, self.params))
                trainer = tf.train.AdamOptimizer(learning_rate=self.learning_rate_ph,
                                                 epsilon=1e-5)
                self._train = trainer.apply_gradients(grads)
                self.loss_names = ['policy_loss', 'value_loss', 'hazard_loss',
                                   'policy_entropy', 'approxkl', 'clipfrac']

                self.train_model = train_model
                self.act_model = act_model
                self.step = act_model.step
                self.proba_step = act_model.proba_step
                self.value = act_model.value
                self.initial_state = act_model.initial_state
                tf.global_variables_initializer().run(session=self.sess)
                self.summary = None

    def _train_step(self, learning_rate, cliprange, obs, returns, actions,
                    values, neglogpacs, advs, hz_targets):
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        td_map = {self.train_model.obs_ph: obs, self.action_ph: actions,
                  self.advs_ph: advs, self.rewards_ph: returns,
                  self.hz_targets_ph: hz_targets,
                  self.learning_rate_ph: learning_rate,
                  self.clip_range_ph: cliprange,
                  self.old_neglog_pac_ph: neglogpacs, self.old_vpred_ph: values}
        return self.sess.run([self.pg_loss, self.vf_loss, self.hz_loss,
                              self.entropy, self.approxkl, self.clipfrac,
                              self._train], td_map)[:-1]

    def learn(self, total_timesteps, log_dir, logger, callback=None,
              log_interval=1, tb_log_name="FearPPO2", reset_num_timesteps=True):
        self.learning_rate = get_schedule_fn(self.learning_rate)
        self.cliprange = get_schedule_fn(self.cliprange)
        self._init_num_timesteps(reset_num_timesteps)
        with SetVerbosity(self.verbose):
            self._setup_learn()
            t_first_start = time.time()
            runner = FearRunner(env=self.env, model=self, n_steps=self.n_steps,
                                gamma=self.gamma, lam=self.lam,
                                hazard_gamma=self.hazard_gamma,
                                crash_gamma=self.crash_gamma,
                                hazard_lam=self.hazard_lam,
                                failure_penalty=self.failure_penalty,
                                fear_weights=self.fear_weights,
                                long_gamma=self.long_gamma)
            self.ep_info_buf = deque(maxlen=100)
            n_updates = total_timesteps // self.n_batch
            for update in range(1, n_updates + 1):
                batch_size = self.n_batch // self.nminibatches
                frac = 1.0 - (update - 1.0) / n_updates
                lr_now = self.learning_rate(frac)
                cliprange_now = self.cliprange(frac)
                t_start = time.time()
                (obs, returns, actions, values, neglogpacs, advs, hz_targets,
                 ep_infos, true_reward, fear_stats) = runner.run()
                fps = int(self.n_batch / (time.time() - t_start))
                # The rollout used the current multiplier; set the next one.
                fear_stats['lambda_crash'] = self.lambda_crash
                fear_stats['crash_rate'] = self._update_lambda(
                    fear_stats['crash_endings'])
                fear_stats['catch_rate'] = fear_stats['catch_endings'] / (
                    self.n_batch * self.sim_dt)
                fear_stats['constraint_active'] = float(self.constraint_active)
                self.ep_info_buf.extend(ep_infos)
                mb_loss_vals = []
                inds = np.arange(self.n_batch)
                for _ in range(self.noptepochs):
                    np.random.shuffle(inds)
                    for start in range(0, self.n_batch, batch_size):
                        mb = inds[start:start + batch_size]
                        mb_loss_vals.append(self._train_step(
                            lr_now, cliprange_now, obs[mb], returns[mb],
                            actions[mb], values[mb], neglogpacs[mb], advs[mb],
                            hz_targets[mb]))
                loss_vals = np.mean(mb_loss_vals, axis=0)

                if self.verbose >= 1 and (update % log_interval == 0 or update == 1):
                    logger.logkv("serial_timesteps", update * self.n_steps)
                    logger.logkv("n_updates", update)
                    logger.logkv("total_timesteps", self.num_timesteps)
                    logger.logkv("fps", fps)
                    logger.logkv("explained_variance",
                                 float(explained_variance(values, returns)))
                    if len(self.ep_info_buf) > 0:
                        logger.logkv('ep_reward_mean',
                                     safe_mean([e['r'] for e in self.ep_info_buf]))
                        logger.logkv('ep_len_mean',
                                     safe_mean([e['l'] for e in self.ep_info_buf]))
                    logger.logkv('time_elapsed', t_start - t_first_start)
                    logger.logkv('true_reward', np.mean(true_reward))
                    for k, v in fear_stats.items():
                        logger.logkv('fear/' + k, v)
                    for val, name in zip(loss_vals, self.loss_names):
                        logger.logkv(name, val)
                    logger.dumpkvs()
                if callback is not None and callback(locals(), globals()) is False:
                    break
            return self


class FearRunner(AbstractEnvRunner):
    def __init__(self, *, env, model, n_steps, gamma, lam, hazard_gamma,
                 crash_gamma, hazard_lam, failure_penalty, fear_weights,
                 long_gamma=None):
        super().__init__(env=env, model=model, n_steps=n_steps)
        self.gamma, self.lam = gamma, lam
        self.hazard_gamma, self.crash_gamma = hazard_gamma, crash_gamma
        self.hazard_lam = hazard_lam
        self.failure_penalty = failure_penalty
        self.fear_weights = fear_weights
        self.long_gamma = long_gamma

    def _run(self):
        T, N = self.n_steps, self.n_envs
        mb_obs, mb_rew, mb_act, mb_val, mb_hz, mb_dones, mb_nlp = ([] for _ in range(7))
        mb_crash, mb_catch = [], []
        ep_infos = []
        act_model = self.model.act_model
        for _ in range(T):
            tanh_a, a, v, hz, nlp = act_model.step_with_hazards(self.obs)
            mb_obs.append(self.obs.copy())
            mb_act.append(a)
            mb_val.append(v)
            mb_hz.append(hz)
            mb_nlp.append(nlp)
            mb_dones.append(self.dones)
            self.obs[:], rewards, self.dones, infos = self.env.step(tanh_a)
            self.model.num_timesteps += N
            crash = np.zeros(N, np.float32)
            catch = np.zeros(N, np.float32)
            for i, info in enumerate(infos):
                if self.dones[i]:
                    x = info.get('extra_info', {})
                    if x.get('caught', 0.0) > 0.5:
                        catch[i] = 1.0
                    elif any(x.get(k, 0.0) > 0.5 for k in CRASH_KEYS):
                        crash[i] = 1.0
                if info.get('episode') is not None:
                    ep_infos.append(info['episode'])
            mb_rew.append(rewards)
            mb_crash.append(crash)
            mb_catch.append(catch)

        mb_obs = np.asarray(mb_obs, dtype=self.obs.dtype)
        mb_rew = np.asarray(mb_rew, dtype=np.float32)
        mb_act = np.asarray(mb_act)
        mb_val = np.asarray(mb_val, dtype=np.float32)
        mb_hz = np.asarray(mb_hz, dtype=np.float32)              # [T, N, heads]
        mb_nlp = np.asarray(mb_nlp, dtype=np.float32)
        mb_dones = np.asarray(mb_dones, dtype=np.float32)
        mb_crash = np.asarray(mb_crash, dtype=np.float32)
        mb_catch = np.asarray(mb_catch, dtype=np.float32)
        last_v = self.model.value(self.obs, self.states, self.dones)
        last_hz = act_model.hazards(self.obs)
        last_d = self.dones.astype(np.float32)
        advs, returns, hz_targets, fear_stats = fear_targets(
            mb_rew, mb_crash, mb_catch, mb_val, mb_hz, mb_dones, last_v, last_hz, last_d,
            failure_penalty=self.failure_penalty, gamma=self.gamma, lam=self.lam,
            crash_gamma=self.crash_gamma, hazard_gamma=self.hazard_gamma,
            hazard_lam=self.hazard_lam, w_crash=self.model.lambda_crash,
            w_catch=self.fear_weights[1], long_gamma=self.long_gamma)

        # End-of-rollout reset of every env, as the PPO2 runner does.
        self.obs, infos = self.env.reset_and_update_info()
        ep_infos += [i.get('episode') for i in infos]

        flat = lambda x: swap_and_flatten(x)
        return (flat(mb_obs), flat(returns), flat(mb_act), flat(mb_val),
                flat(mb_nlp), flat(advs), flat(hz_targets), ep_infos,
                flat(mb_rew), fear_stats)
