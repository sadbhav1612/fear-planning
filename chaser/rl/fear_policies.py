"""Actor-critic policy with a decomposed critic for the fear-critic PPO.

Same actor and the same value trunk as the frozen MlpPolicy (2 x 128 tanh,
separate pi / vf networks), plus two hazard heads on the value latent:

  vf      progress return V(s): the reward without the failure penalty
  hz[0]   crash hazard H_crash(s): discounted probability of crashing
  hz[1]   capture hazard H_catch(s): discounted probability of being caught,
          i.e. the fear, the learned "chance I am caught soon"
  hz[2:4] (n_hazards = 4, FearPPO2 long_gamma) the same two failures at a
          longer horizon, for a planner to judge a decision by its aftermath;
          predictions only, they never enter the advantage

Hazards are sigmoid outputs in (0, 1).
"""

import tensorflow as tf
from stable_baselines.common.tf_layers import linear

from chaser.rl.policies import FeedForwardPolicy, mlp_extractor

N_HAZARDS = 2  # [crash, catch]; 4 with the long-horizon heads


class FearMlpPolicy(FeedForwardPolicy):
    def __init__(self, sess, ob_space, ac_space, n_env, n_steps, n_batch,
                 reuse=False, net_arch=None, act_fun=tf.tanh, n_hazards=N_HAZARDS,
                 **kwargs):
        self.n_hazards = n_hazards
        # Build like FeedForwardPolicy (mlp branch) without calling its
        # __init__, which would create the graph without the hazard heads.
        super(FeedForwardPolicy, self).__init__(
            sess, ob_space, ac_space, n_env, n_steps, n_batch, reuse=reuse,
            scale=False)
        if net_arch is None:
            net_arch = [dict(vf=[64, 64], pi=[64, 64])]
        with tf.variable_scope("model", reuse=reuse):
            pi_latent, vf_latent = mlp_extractor(
                tf.layers.flatten(self.processed_obs), net_arch, act_fun)
            self._value_fn = linear(vf_latent, 'vf', 1)
            # Start near "no danger" (sigmoid(-3) ~ 0.05) rather than 0.5.
            self.hz_logits = linear(vf_latent, 'hz', n_hazards, init_bias=-3.0)
            self._proba_distribution, self._policy, self.q_value = \
                self.pdtype.proba_distribution_from_latent(pi_latent, vf_latent,
                                                           init_scale=1)
        self._setup_init()
        self.hz = tf.sigmoid(self.hz_logits)

    def step_with_hazards(self, obs):
        """Stochastic action plus value and hazards, in one session run."""
        return self.sess.run([self.tanh_action, self.action, self.value_flat,
                              self.hz, self.tanh_neglogp], {self.obs_ph: obs})

    def hazards(self, obs):
        return self.sess.run(self.hz, {self.obs_ph: obs})
