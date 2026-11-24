"""Numpy forward pass for saved PPO2 MlpPolicy zips.

Reads the zip's raw parameter arrays (pi_fc*, pi, pi/logstd), so it needs
neither TensorFlow nor the pickled policy class, which points into the shared
rpg_baselines package. Used to drive the parity test, and later to run frozen
opponents and fast evaluation.

Matches the rpg_baselines action path exactly:
  - the env receives tanh(mean + std * eps), or tanh(mean) when deterministic
    (MlpPolicy.step returns tanh_action / tanh_deterministic_action);
  - std = exp(clip(logstd, -3.0, -0.7)). The logstd variable is initialised at
    0, outside that range, so the clip passes zero gradient and every policy in
    this stack acts with std = exp(-0.7) ~ 0.497 (entropy 2.8757, constant).
"""

import io
import pickle
import zipfile

import numpy as np

# rpg_baselines/common/distributions.py
LOG_STD_MIN = -3.0
LOG_STD_MAX = -0.7


class NumpyPolicy:
    def __init__(self, zip_path, obs_rms_path=None, clip_obs=10.0, eps=1e-8):
        with zipfile.ZipFile(zip_path) as z:
            arrays = np.load(io.BytesIO(z.read('parameters')), allow_pickle=False)
            params = {k: arrays[k] for k in arrays.files}
        self.hidden = []
        i = 0
        while f'model/pi_fc{i}/w:0' in params:
            self.hidden.append((params[f'model/pi_fc{i}/w:0'],
                                params[f'model/pi_fc{i}/b:0']))
            i += 1
        if not self.hidden:
            raise ValueError(f'{zip_path}: no model/pi_fc* layers found')
        self.w_mu = params['model/pi/w:0']
        self.b_mu = params['model/pi/b:0']
        logstd = params['model/pi/logstd:0'].reshape(-1)
        self.std = np.exp(np.clip(logstd, LOG_STD_MIN, LOG_STD_MAX))
        self.obs_dim = self.hidden[0][0].shape[0]
        self.act_dim = self.w_mu.shape[1]
        # Fear-critic models: value trunk + hazard heads [crash, catch].
        self.vf_hidden = []
        i = 0
        while f'model/vf_fc{i}/w:0' in params:
            self.vf_hidden.append((params[f'model/vf_fc{i}/w:0'],
                                   params[f'model/vf_fc{i}/b:0']))
            i += 1
        self.w_hz = params.get('model/hz/w:0')
        self.b_hz = params.get('model/hz/b:0')
        self.w_vf = params.get('model/vf/w:0')
        self.b_vf = params.get('model/vf/b:0')

        self.clip_obs = clip_obs
        self.eps = eps
        self.obs_mean = self.obs_var = None
        if obs_rms_path is not None:
            # VecNormalize pickles a RunningMeanStd; unpickling it needs only
            # the installed stable_baselines package.
            with open(obs_rms_path, 'rb') as f:
                rms = pickle.load(f)
            self.obs_mean = np.asarray(rms.mean, dtype=np.float64)
            self.obs_var = np.asarray(rms.var, dtype=np.float64)

    def normalize(self, obs):
        if self.obs_mean is None:
            return obs
        z = (obs - self.obs_mean) / np.sqrt(self.obs_var + self.eps)
        return np.clip(z, -self.clip_obs, self.clip_obs)

    @property
    def has_hazards(self):
        return self.w_hz is not None

    def hazards(self, obs):
        """[crash, catch] hazards of a fear-critic model, as sigmoid outputs."""
        if not self.has_hazards:
            raise ValueError('this model has no hazard heads')
        h = self.normalize(np.asarray(obs, dtype=np.float64))
        for w, b in self.vf_hidden:
            h = np.tanh(h @ w + b)
        return 1.0 / (1.0 + np.exp(-(h @ self.w_hz + self.b_hz)))

    def value(self, obs):
        """State value V(s) of the critic (a fear-critic model: the progress
        return, i.e. the reward without the failure penalty)."""
        h = self.normalize(np.asarray(obs, dtype=np.float64))
        for w, b in self.vf_hidden:
            h = np.tanh(h @ w + b)
        return (h @ self.w_vf + self.b_vf)[..., 0]

    def act(self, obs, rng=None):
        """Env action: tanh(mean) when deterministic (rng None), else
        tanh(mean + std * eps) with eps drawn from rng."""
        h = self.normalize(np.asarray(obs, dtype=np.float64))
        for w, b in self.hidden:
            h = np.tanh(h @ w + b)
        u = h @ self.w_mu + self.b_mu
        if rng is not None:
            u = u + self.std * rng.standard_normal(u.shape)
        return np.tanh(u).astype(np.float32)
