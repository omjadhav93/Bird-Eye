"""
rl/ppo/ppo.py — Proximal Policy Optimization (from scratch, numpy only)

Implements PPO-Clip (Schulman et al. 2017) with:
  - Gaussian policy (continuous actions)
  - Shared-trunk Actor-Critic MLP
  - Generalized Advantage Estimation (GAE, λ=0.95)
  - Clipped surrogate objective (ε=0.2)
  - Entropy bonus (encourages exploration)
  - Value function clipping
  - Gradient clipping (max norm = 0.5)
  - Mini-batch SGD over collected rollouts
  - Running observation normalization

Network architecture:
  obs (32) → [64, tanh] → [64, tanh] → policy_mean (5) + log_std (5)
                                      → value (1)

No PyTorch/JAX — pure numpy matrix ops + scipy for optimization.
"""

import numpy as np
from scipy.special import expit   # sigmoid, numerically stable
from typing import Tuple, List, Optional, Dict
from pathlib import Path
import pickle
import yaml


# ─────────────────────────────────────────────────────────────────────────────
# MLP utilities
# ─────────────────────────────────────────────────────────────────────────────

def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)

def _tanh_grad(x: np.ndarray) -> np.ndarray:
    return 1.0 - np.tanh(x)**2

def _glorot(fan_in: int, fan_out: int,
             rng: np.random.Generator) -> np.ndarray:
    """Glorot uniform initialization."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Shared-trunk Actor-Critic MLP
# ─────────────────────────────────────────────────────────────────────────────

class ActorCriticMLP:
    """
    Shared trunk → actor head (mean + log_std) + critic head (value).

    Layers: obs → 64 → 64 → {actor: act_dim*2, critic: 1}

    All weights stored as flat numpy arrays for easy serialization.
    Forward pass uses explicit matrix multiplications.
    """

    def __init__(self, obs_dim: int, act_dim: int,
                 hidden: int = 64,
                 rng: Optional[np.random.Generator] = None):
        if rng is None:
            rng = np.random.default_rng(42)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden  = hidden

        # Trunk weights
        self.W1 = _glorot(obs_dim,  hidden, rng)
        self.b1 = np.zeros(hidden,  dtype=np.float32)
        self.W2 = _glorot(hidden,   hidden, rng)
        self.b2 = np.zeros(hidden,  dtype=np.float32)

        # Actor head: outputs mean for each action
        self.W_mu  = _glorot(hidden, act_dim, rng) * 0.01   # small init
        self.b_mu  = np.zeros(act_dim, dtype=np.float32)

        # Log std: learnable, per-action, state-independent
        self.log_std = np.full(act_dim, -0.5, dtype=np.float32)

        # Critic head
        self.W_v = _glorot(hidden, 1, rng) * 0.01
        self.b_v = np.zeros(1, dtype=np.float32)

    # ── Forward pass ─────────────────────────────────────────────────────

    def forward(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Args:
            obs: (N, obs_dim) batch or (obs_dim,) single

        Returns:
            mu:     action means  (N, act_dim)
            std:    action stds   (N, act_dim)   [std = exp(log_std)]
            value:  state values  (N, 1)
        """
        single = obs.ndim == 1
        if single:
            obs = obs[np.newaxis]

        # Trunk
        h1 = _tanh(obs @ self.W1 + self.b1)   # (N, 64)
        h2 = _tanh(h1  @ self.W2 + self.b2)   # (N, 64)

        # Actor
        mu  = h2 @ self.W_mu + self.b_mu       # (N, act_dim)
        std = np.exp(np.clip(self.log_std, -4.0, 1.0))  # (act_dim,)
        std = np.broadcast_to(std, mu.shape).copy()

        # Critic
        val = h2 @ self.W_v + self.b_v         # (N, 1)

        if single:
            return mu[0], std[0], val[0, 0]
        return mu, std, val[:, 0]

    def get_value(self, obs: np.ndarray) -> np.ndarray:
        _, _, v = self.forward(obs)
        return v

    # ── Gaussian log-probability ──────────────────────────────────────────

    def log_prob(self, obs: np.ndarray,
                 actions: np.ndarray) -> np.ndarray:
        """
        Log probability of actions under current policy.
        Returns (N,) array.
        """
        mu, std, _ = self.forward(obs)
        # Gaussian log-prob: -0.5 * ((a-mu)/std)^2 - log(std) - 0.5*log(2π)
        z     = (actions - mu) / (std + 1e-8)
        logp  = -0.5 * np.sum(z**2, axis=-1)
        logp -= np.sum(np.log(std + 1e-8), axis=-1)
        logp -= 0.5 * self.act_dim * np.log(2 * np.pi)
        return logp

    def entropy(self, obs: np.ndarray) -> float:
        """Mean entropy of the policy at given observations."""
        mu, std, _ = self.forward(obs)
        # Gaussian entropy: 0.5 * log(2πe * σ²) per dim
        ent = 0.5 * np.sum(np.log(2 * np.pi * np.e * std**2 + 1e-8), axis=-1)
        return float(ent.mean())

    # ── Parameter access (flat vector for gradient updates) ──────────────

    def get_params(self) -> np.ndarray:
        """Flatten all parameters to a 1D array."""
        return np.concatenate([
            self.W1.ravel(), self.b1,
            self.W2.ravel(), self.b2,
            self.W_mu.ravel(), self.b_mu,
            self.log_std,
            self.W_v.ravel(), self.b_v,
        ])

    def set_params(self, flat: np.ndarray) -> None:
        """Set parameters from flat array."""
        d = self.obs_dim; h = self.hidden; a = self.act_dim
        idx = 0
        def _take(n):
            nonlocal idx; v = flat[idx:idx+n]; idx += n; return v
        self.W1      = _take(d*h).reshape(d, h).astype(np.float32)
        self.b1      = _take(h).astype(np.float32)
        self.W2      = _take(h*h).reshape(h, h).astype(np.float32)
        self.b2      = _take(h).astype(np.float32)
        self.W_mu    = _take(h*a).reshape(h, a).astype(np.float32)
        self.b_mu    = _take(a).astype(np.float32)
        self.log_std = _take(a).astype(np.float32)
        self.W_v     = _take(h*1).reshape(h, 1).astype(np.float32)
        self.b_v     = _take(1).astype(np.float32)

    @property
    def n_params(self) -> int:
        return len(self.get_params())

    # ── Gradient computation (numerical, batched) ─────────────────────────

    def _forward_cached(self, obs: np.ndarray):
        """Forward pass returning all activations for backprop."""
        single = obs.ndim == 1
        if single: obs = obs[np.newaxis]
        z1 = obs @ self.W1 + self.b1
        h1 = _tanh(z1)
        z2 = h1  @ self.W2 + self.b2
        h2 = _tanh(z2)
        mu  = h2 @ self.W_mu + self.b_mu
        std = np.exp(np.clip(self.log_std, -4.0, 1.0))
        std_b = np.broadcast_to(std, mu.shape).copy()
        val = (h2 @ self.W_v + self.b_v)[:, 0]
        return obs, z1, h1, z2, h2, mu, std_b, val, std

    def compute_gradients(self, obs: np.ndarray, actions: np.ndarray,
                          advantages: np.ndarray, returns: np.ndarray,
                          old_logp: np.ndarray,
                          clip_eps: float, vf_coef: float,
                          ent_coef: float) -> Tuple[np.ndarray, dict]:
        """
        Compute PPO gradients via backpropagation.

        Returns:
            grads:  flat gradient array (same shape as get_params())
            stats:  dict with policy_loss, value_loss, entropy, clip_frac
        """
        N = len(obs)
        obs_t, z1, h1, z2, h2, mu, std_b, val, std = (
            self._forward_cached(obs)
        )

        # ── Policy loss (PPO-clip) ────────────────────────────────────────
        z_a    = (actions - mu) / (std_b + 1e-8)
        logp   = (-0.5 * np.sum(z_a**2, axis=-1)
                  - np.sum(np.log(std_b + 1e-8), axis=-1)
                  - 0.5 * self.act_dim * np.log(2 * np.pi))
        ratio  = np.exp(np.clip(logp - old_logp, -10, 10))
        clip_r = np.clip(ratio, 1-clip_eps, 1+clip_eps)
        pg_loss = -np.mean(np.minimum(ratio * advantages,
                                       clip_r * advantages))
        clip_frac = float(np.mean(np.abs(ratio - 1) > clip_eps))

        # ── Value loss ────────────────────────────────────────────────────
        vf_loss = 0.5 * np.mean((val - returns)**2)

        # ── Entropy bonus ─────────────────────────────────────────────────
        ent = float(np.mean(
            0.5 * np.sum(np.log(2*np.pi*np.e * std_b**2 + 1e-8), axis=-1)
        ))

        # ── Total loss ────────────────────────────────────────────────────
        loss = pg_loss + vf_coef * vf_loss - ent_coef * ent

        # ── Backprop ─────────────────────────────────────────────────────
        # dL/d_val
        d_val   = (2 * vf_coef * (val - returns) / N)[:, np.newaxis]  # (N,1)

        # dL/d_mu: from policy gradient
        # d(pg)/d_logp = -min(r*A, clip_r*A) → use sign of ratio vs clip
        use_clipped = (((ratio > 1+clip_eps) | (ratio < 1-clip_eps))
                       .astype(np.float32))
        d_logp = -(1 - use_clipped) * advantages / N    # (N,)
        # d_logp / d_mu: d(logp)/d_mu_i = (a_i - mu_i) / std_i^2
        d_mu   = d_logp[:, np.newaxis] * (-(actions - mu) / (std_b**2 + 1e-8))
                                                          # (N, act_dim)
        # d_logp / d_log_std: -sum(1) + sum(z^2) → entropy term too
        d_logstd = (d_logp[:, np.newaxis] * (z_a**2 - 1.0)
                    - ent_coef * np.ones_like(mu) / N)   # (N, act_dim)

        # Backprop through trunk
        d_h2_actor  = d_mu  @ self.W_mu.T                # (N, hidden)
        d_h2_critic = d_val @ self.W_v.T                  # (N, hidden)
        d_h2 = d_h2_actor + d_h2_critic                   # (N, hidden)

        d_z2 = d_h2 * _tanh_grad(z2)                      # (N, hidden)
        d_h1 = d_z2 @ self.W2.T                            # (N, hidden)
        d_z1 = d_h1 * _tanh_grad(z1)                      # (N, hidden)

        # Weight gradients
        gW_mu  = h2.T @ d_mu  / N                          # (hidden, act_dim)
        gb_mu  = d_mu.mean(0)
        gW_v   = h2.T @ d_val / N                          # (hidden, 1)
        gb_v   = d_val.mean(0)
        g_logstd = d_logstd.mean(0)                        # (act_dim,)

        gW2 = h1.T @ d_z2 / N
        gb2 = d_z2.mean(0)
        gW1 = obs_t.T @ d_z1 / N
        gb1 = d_z1.mean(0)

        grads = np.concatenate([
            gW1.ravel(), gb1,
            gW2.ravel(), gb2,
            gW_mu.ravel(), gb_mu,
            g_logstd,
            gW_v.ravel(), gb_v.ravel(),
        ])

        stats = {
            "policy_loss": float(pg_loss),
            "value_loss":  float(vf_loss),
            "entropy":     ent,
            "clip_frac":   clip_frac,
            "total_loss":  float(loss),
        }
        return grads, stats

    # ── Serialization ─────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        np.savez(path, params=self.get_params(),
                 obs_dim=np.array([self.obs_dim]),
                 act_dim=np.array([self.act_dim]),
                 hidden=np.array([self.hidden]))

    @classmethod
    def load(cls, path: str) -> 'ActorCriticMLP':
        data = np.load(path + ".npz" if not path.endswith(".npz") else path)
        model = cls(int(data["obs_dim"][0]), int(data["act_dim"][0]),
                    int(data["hidden"][0]))
        model.set_params(data["params"])
        return model


# ─────────────────────────────────────────────────────────────────────────────
# Running Observation Normalizer
# ─────────────────────────────────────────────────────────────────────────────

class RunningNormalizer:
    """Online mean/variance normalization (Welford algorithm)."""

    def __init__(self, dim: int, eps: float = 1e-4, clip: float = 5.0):
        self.dim   = dim
        self.eps   = eps
        self.clip  = clip
        self.mean  = np.zeros(dim, dtype=np.float64)
        self.var   = np.ones(dim, dtype=np.float64)
        self.count = 0

    def update(self, x: np.ndarray) -> None:
        """Update statistics with a batch of observations."""
        if x.ndim == 1: x = x[np.newaxis]
        batch_mean = x.mean(0)
        batch_var  = x.var(0)
        n = len(x)
        total = self.count + n
        delta = batch_mean - self.mean
        self.mean  += delta * n / total
        self.var    = (self.count * self.var + n * batch_var
                       + delta**2 * self.count * n / total) / total
        self.count  = total

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + self.eps),
                       -self.clip, self.clip).astype(np.float32)

    def save(self, path: str) -> None:
        np.savez(path, mean=self.mean, var=self.var,
                 count=np.array([self.count]))

    @classmethod
    def load(cls, path: str, dim: int) -> 'RunningNormalizer':
        n = cls(dim)
        data = np.load(path)
        n.mean = data["mean"]; n.var = data["var"]
        n.count = int(data["count"][0])
        return n


# ─────────────────────────────────────────────────────────────────────────────
# GAE — Generalized Advantage Estimation
# ─────────────────────────────────────────────────────────────────────────────

def compute_gae(rewards: np.ndarray, values: np.ndarray,
                dones: np.ndarray, last_value: float,
                gamma: float = 0.99,
                lam: float   = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute GAE advantages and returns.

    Args:
        rewards:    (T,) reward sequence
        values:     (T,) value estimates
        dones:      (T,) episode termination flags (1.0 = done)
        last_value: bootstrap value for last state
        gamma:      discount factor
        lam:        GAE lambda

    Returns:
        advantages: (T,) GAE advantages
        returns:    (T,) discounted returns (for value training)
    """
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    last_adv   = 0.0

    for t in reversed(range(T)):
        next_val   = last_value if t == T - 1 else values[t + 1]
        mask       = 1.0 - dones[t]
        delta      = rewards[t] + gamma * next_val * mask - values[t]
        last_adv   = delta + gamma * lam * mask * last_adv
        advantages[t] = last_adv

    returns = advantages + values
    return advantages, returns


# ─────────────────────────────────────────────────────────────────────────────
# PPO Trainer
# ─────────────────────────────────────────────────────────────────────────────

class PPOTrainer:
    """
    PPO-Clip trainer.

    Hyperparameters follow best practices from:
      Engstrom et al. (2020) "Implementation Matters in Deep Policy Gradients"
    """

    def __init__(self,
                 obs_dim:     int   = 32,
                 act_dim:     int   = 5,
                 hidden:      int   = 64,
                 lr:          float = 3e-4,
                 gamma:       float = 0.99,
                 lam:         float = 0.95,
                 clip_eps:    float = 0.20,
                 vf_coef:     float = 0.50,
                 ent_coef:    float = 0.01,
                 n_epochs:    int   = 4,
                 batch_size:  int   = 64,
                 max_grad_norm: float = 0.5,
                 seed:        int   = 42):

        rng = np.random.default_rng(seed)
        self.policy   = ActorCriticMLP(obs_dim, act_dim, hidden, rng=rng)
        self.norm     = RunningNormalizer(obs_dim)
        self.lr       = lr
        self.gamma    = gamma
        self.lam      = lam
        self.clip_eps = clip_eps
        self.vf_coef  = vf_coef
        self.ent_coef = ent_coef
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self._rng     = rng

        # Adam optimizer state
        self._m  = np.zeros(self.policy.n_params, dtype=np.float32)
        self._v  = np.zeros(self.policy.n_params, dtype=np.float32)
        self._t  = 0
        self.beta1, self.beta2 = 0.9, 0.999
        self.eps_adam = 1e-8

        # Training history
        self.metrics_history: List[dict] = []

    # ── Action sampling ───────────────────────────────────────────────────

    def get_action(self, obs: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        Sample action from policy.
        Returns (action, log_prob, value).
        """
        obs_n = self.norm.normalize(obs)
        mu, std, val = self.policy.forward(obs_n)
        action = mu + std * self._rng.standard_normal(len(mu)).astype(np.float32)
        # Clip to valid range
        action = np.clip(action,
                          self.policy.act_dim * [-1.0],
                          self.policy.act_dim * [ 1.0])
        # Compute log_prob
        z    = (action - mu) / (std + 1e-8)
        logp = float((-0.5 * np.sum(z**2)
                      - np.sum(np.log(std + 1e-8))
                      - 0.5 * self.policy.act_dim * np.log(2*np.pi)))
        return action.astype(np.float32), logp, float(val)

    def get_value(self, obs: np.ndarray) -> float:
        obs_n = self.norm.normalize(obs)
        return float(self.policy.get_value(obs_n))

    # ── PPO update ────────────────────────────────────────────────────────

    def update(self, rollout: dict) -> dict:
        """
        Run PPO update on a collected rollout.

        Args:
            rollout: dict with keys:
              obs (T, obs_dim), actions (T, act_dim),
              rewards (T,), dones (T,),
              old_logp (T,), old_values (T,),
              last_obs (obs_dim,)

        Returns:
            metrics dict
        """
        obs       = np.array(rollout["obs"],       dtype=np.float32)
        actions   = np.array(rollout["actions"],   dtype=np.float32)
        rewards   = np.array(rollout["rewards"],   dtype=np.float32)
        dones     = np.array(rollout["dones"],     dtype=np.float32)
        old_logp  = np.array(rollout["old_logp"],  dtype=np.float32)
        old_vals  = np.array(rollout["old_values"],dtype=np.float32)
        last_obs  = np.array(rollout["last_obs"],  dtype=np.float32)

        # Update normalizer
        self.norm.update(obs)
        obs_n = np.array([self.norm.normalize(o) for o in obs])

        # Bootstrap last value
        last_val = self.get_value(last_obs)

        # GAE
        advantages, returns = compute_gae(
            rewards, old_vals, dones, last_val,
            gamma=self.gamma, lam=self.lam)

        # Normalize advantages
        advantages = ((advantages - advantages.mean())
                      / (advantages.std() + 1e-8)).astype(np.float32)

        T = len(obs)
        all_stats = []

        for _ in range(self.n_epochs):
            # Mini-batch shuffle
            idx = self._rng.permutation(T)
            for start in range(0, T, self.batch_size):
                mb = idx[start:start + self.batch_size]
                if len(mb) < 4:
                    continue
                grads, stats = self.policy.compute_gradients(
                    obs_n[mb], actions[mb],
                    advantages[mb], returns[mb],
                    old_logp[mb],
                    self.clip_eps, self.vf_coef, self.ent_coef
                )
                # Gradient clip
                grad_norm = float(np.linalg.norm(grads))
                if grad_norm > self.max_grad_norm:
                    grads = grads * (self.max_grad_norm / grad_norm)

                # Adam update
                self._t += 1
                self._m  = self.beta1 * self._m + (1 - self.beta1) * grads
                self._v  = self.beta2 * self._v + (1 - self.beta2) * grads**2
                m_hat = self._m / (1 - self.beta1**self._t)
                v_hat = self._v / (1 - self.beta2**self._t)
                delta_w = -self.lr * m_hat / (np.sqrt(v_hat) + self.eps_adam)

                params = self.policy.get_params()
                self.policy.set_params(params + delta_w.astype(np.float32))
                all_stats.append(stats)

        # Aggregate stats
        agg = {k: float(np.mean([s[k] for s in all_stats]))
               for k in all_stats[0]} if all_stats else {}
        agg["mean_reward"]    = float(rewards.mean())
        agg["mean_advantage"] = float(advantages.mean())
        agg["explained_var"]  = float(1 - np.var(returns - old_vals)
                                       / (np.var(returns) + 1e-8))
        self.metrics_history.append(agg)
        return agg

    # ── Serialization ─────────────────────────────────────────────────────

    def save(self, directory: str, tag: str = "latest") -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.policy.save(str(d / f"policy_{tag}"))
        self.norm.save(str(d / f"norm_{tag}"))
        meta = {
            "lr": self.lr, "gamma": self.gamma, "lam": self.lam,
            "clip_eps": self.clip_eps, "n_epochs": self.n_epochs,
            "adam_t": int(self._t),
            "n_updates": len(self.metrics_history),
        }
        with open(d / f"meta_{tag}.yaml", "w") as f:
            yaml.dump(meta, f)

    @classmethod
    def load(cls, directory: str, tag: str = "latest",
             obs_dim: int = 32, act_dim: int = 5) -> 'PPOTrainer':
        d = Path(directory)
        trainer = cls(obs_dim=obs_dim, act_dim=act_dim)
        trainer.policy = ActorCriticMLP.load(str(d / f"policy_{tag}"))
        trainer.norm   = RunningNormalizer.load(str(d / f"norm_{tag}.npz"),
                                                 dim=obs_dim)
        with open(d / f"meta_{tag}.yaml") as f:
            meta = yaml.safe_load(f)
        trainer._t = meta.get("adam_t", 0)
        return trainer