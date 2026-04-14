"""
evae/vae.py — Ethological Variational Autoencoder (E-VAE)

Architecture:
  Encoder:  (70) → [128, ReLU] → [64, ReLU] → mu(8), log_var(8)
  Decoder:  (8)  → [64, ReLU] → [128, ReLU] → (70, sigmoid/linear)
  Latent:   8 dims — species behavioral embedding space

Loss = Reconstruction (MSE) + β·KL(q(z|x) || p(z))
  β-annealing: β grows from 0 → 1.0 over first half of training
               (ensures reconstruction quality before compression)

Species conditioning:
  KL target N(μ_sp, I) where μ_sp is a learned per-species prior mean.
  This clusters eagle/vulture/crow in different regions of latent space,
  enabling meaningful species-level interpolation.

Training:
  270 augmented samples, 500 epochs, Adam lr=1e-3
  Early stopping on reconstruction loss plateau

Interpolation:
  z_interp(α) = (1-α)·z_A + α·z_B   [in latent space]
  Decode → attach_dmp_objects → CPGNetwork.update_profile()

All math: pure numpy. No PyTorch.
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from pathlib import Path
import pickle


# ─────────────────────────────────────────────────────────────────────────────
# Activations
# ─────────────────────────────────────────────────────────────────────────────

def _relu(x):         return np.maximum(0, x)
def _relu_grad(x):    return (x > 0).astype(np.float32)
def _sigmoid(x):      return 1.0 / (1.0 + np.exp(-np.clip(x, -15, 15)))
def _sigmoid_grad(x): s = _sigmoid(x); return s * (1 - s)

def _glorot(fan_in, fan_out, rng):
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, (fan_in, fan_out)).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# E-VAE
# ─────────────────────────────────────────────────────────────────────────────

class EVAE:
    """
    Ethological Variational Autoencoder.

    Usage:
        vae = EVAE(input_dim=70, latent_dim=8)
        vae.fit(X_aug, species_ids, epochs=500)
        z_A = vae.encode(x_eagle_desert)
        z_B = vae.encode(x_crow_forest)
        z_interp = 0.5 * z_A + 0.5 * z_B
        x_synth = vae.decode(z_interp)
    """

    def __init__(self, input_dim: int = 70, latent_dim: int = 8,
                 hidden_enc: Tuple[int,...] = (128, 64),
                 hidden_dec: Tuple[int,...] = (64, 128),
                 n_species:  int = 3,
                 beta_max:   float = 1.0,
                 seed:       int = 42):

        self.input_dim  = input_dim
        self.latent_dim = latent_dim
        self.n_species  = n_species
        self.beta_max   = beta_max
        self._rng       = np.random.default_rng(seed)

        # ── Encoder weights ───────────────────────────────────────────────
        enc_dims = [input_dim] + list(hidden_enc)
        self.enc_W  = [_glorot(enc_dims[i], enc_dims[i+1], self._rng)
                       for i in range(len(enc_dims)-1)]
        self.enc_b  = [np.zeros(d, dtype=np.float32) for d in hidden_enc]
        # Output: mu and log_var heads
        self.W_mu      = _glorot(hidden_enc[-1], latent_dim, self._rng) * 0.01
        self.b_mu      = np.zeros(latent_dim, dtype=np.float32)
        self.W_logvar  = _glorot(hidden_enc[-1], latent_dim, self._rng) * 0.01
        self.b_logvar  = np.full(latent_dim, -2.0, dtype=np.float32)

        # ── Decoder weights ───────────────────────────────────────────────
        dec_dims = [latent_dim] + list(hidden_dec)
        self.dec_W  = [_glorot(dec_dims[i], dec_dims[i+1], self._rng)
                       for i in range(len(dec_dims)-1)]
        self.dec_b  = [np.zeros(d, dtype=np.float32) for d in hidden_dec]
        # Output head (linear + sigmoid blend — see decode_raw)
        self.W_out  = _glorot(hidden_dec[-1], input_dim, self._rng) * 0.01
        self.b_out  = np.zeros(input_dim, dtype=np.float32)

        # ── Species prior means (learned, one per species) ────────────────
        # Initialized spread out in latent space
        self.species_prior_mu = np.array([
            self._rng.normal([-2.0] + [0.0]*(latent_dim-1), 0.3, latent_dim),
            self._rng.normal([0.0,  2.0] + [0.0]*(latent_dim-2), 0.3, latent_dim),
            self._rng.normal([2.0] + [0.0]*(latent_dim-1), 0.3, latent_dim),
        ], dtype=np.float32)  # (n_species, latent_dim)

        # ── Adam state (shared flat vector) ──────────────────────────────
        self._beta1, self._beta2 = 0.9, 0.999
        self._eps_adam = 1e-8
        self._t = 0
        self._params_flat: Optional[np.ndarray] = None
        self._m: Optional[np.ndarray] = None
        self._v: Optional[np.ndarray] = None

        # ── Training history ──────────────────────────────────────────────
        self.train_history: List[Dict] = []

    # ─────────────────────────────────────────────────────────────────────
    # Encoder forward
    # ─────────────────────────────────────────────────────────────────────

    def _encode_forward(self, x: np.ndarray):
        """
        Forward pass through encoder.
        x: (N, input_dim)
        Returns: h_enc (N, hidden[-1]), mu (N, latent_dim), log_var (N, latent_dim)
        """
        h = x
        activations = [x]
        pre_acts    = []
        for W, b in zip(self.enc_W, self.enc_b):
            z = h @ W + b
            pre_acts.append(z)
            h = _relu(z)
            activations.append(h)

        mu      = h @ self.W_mu + self.b_mu
        log_var = np.clip(h @ self.W_logvar + self.b_logvar, -10, 2)
        return activations, pre_acts, mu, log_var

    # ─────────────────────────────────────────────────────────────────────
    # Reparameterization
    # ─────────────────────────────────────────────────────────────────────

    def _reparameterize(self, mu: np.ndarray,
                         log_var: np.ndarray) -> np.ndarray:
        """z = mu + eps * std,  eps ~ N(0, I)"""
        std = np.exp(0.5 * log_var)
        eps = self._rng.standard_normal(mu.shape).astype(np.float32)
        return mu + eps * std

    # ─────────────────────────────────────────────────────────────────────
    # Decoder forward
    # ─────────────────────────────────────────────────────────────────────

    def _decode_forward(self, z: np.ndarray):
        """
        Forward pass through decoder.
        z: (N, latent_dim)
        Returns: dec_activations, dec_pre_acts, x_recon (N, input_dim)
        """
        h = z
        activations = [z]
        pre_acts    = []
        for W, b in zip(self.dec_W, self.dec_b):
            zz = h @ W + b
            pre_acts.append(zz)
            h = _relu(zz)
            activations.append(h)

        x_pre   = h @ self.W_out + self.b_out
        # All dims in [0,1] → sigmoid
        x_recon = _sigmoid(x_pre)
        activations.append(x_recon)
        pre_acts.append(x_pre)
        return activations, pre_acts, x_recon

    # ─────────────────────────────────────────────────────────────────────
    # Loss
    # ─────────────────────────────────────────────────────────────────────

    def _loss(self, x: np.ndarray, x_recon: np.ndarray,
              mu: np.ndarray, log_var: np.ndarray,
              species_ids: np.ndarray, beta: float) -> Tuple[float, dict]:
        """
        VAE loss = MSE reconstruction + β·KL(q(z|x) || N(μ_sp, I))
        """
        N = len(x)

        # Reconstruction loss (MSE)
        recon_loss = float(np.mean((x_recon - x)**2))

        # KL divergence with species-conditioned prior
        # KL(N(mu, exp(log_var)) || N(mu_sp, I))
        # = 0.5 * sum( exp(log_var) + (mu - mu_sp)^2 - 1 - log_var )
        mu_sp = self.species_prior_mu[species_ids]   # (N, latent_dim)
        delta = mu - mu_sp
        kl = 0.5 * np.mean(
            np.sum(np.exp(log_var) + delta**2 - 1.0 - log_var, axis=-1)
        )

        total = recon_loss + beta * kl
        return float(total), {
            "recon": recon_loss,
            "kl":    float(kl),
            "beta":  beta,
            "total": float(total),
        }

    # ─────────────────────────────────────────────────────────────────────
    # Backpropagation
    # ─────────────────────────────────────────────────────────────────────

    def _backward(self, x, x_recon, enc_acts, enc_pre,
                  mu, log_var, z, dec_acts, dec_pre,
                  species_ids, beta, N):
        """Compute all gradients via backpropagation."""

        grads = {}

        # ── Decoder backward ─────────────────────────────────────────────
        # dL/dx_recon = 2/N * (x_recon - x)   [MSE]
        d_xrecon = 2.0 * (x_recon - x) / N   # (N, input_dim)

        # Through sigmoid output
        d_xpre = d_xrecon * _sigmoid_grad(dec_pre[-1])   # (N, input_dim)

        # Output layer
        grads["W_out"] = dec_acts[-2].T @ d_xpre / N
        grads["b_out"] = d_xpre.mean(0)

        # Backprop through hidden layers
        d_h = d_xpre @ self.W_out.T
        dec_dW, dec_db = [], []
        for i in reversed(range(len(self.dec_W))):
            d_h = d_h * _relu_grad(dec_pre[i])
            dec_dW.insert(0, dec_acts[i].T @ d_h / N)
            dec_db.insert(0, d_h.mean(0))
            d_h = d_h @ self.dec_W[i].T
        grads["dec_W"] = dec_dW
        grads["dec_b"] = dec_db

        # ── KL backward ──────────────────────────────────────────────────
        mu_sp  = self.species_prior_mu[species_ids]
        delta  = mu - mu_sp

        # d_KL / d_mu = (mu - mu_sp) / N
        # d_KL / d_log_var = 0.5*(exp(log_var) - 1) / N
        d_mu_kl      = beta * delta / N
        d_logvar_kl  = beta * 0.5 * (np.exp(log_var) - 1.0) / N

        # d_KL / d_species_prior_mu_sp = -(mu - mu_sp) / N
        d_prior_mu = np.zeros_like(self.species_prior_mu)
        for sp_idx in range(self.n_species):
            mask = (species_ids == sp_idx)
            if mask.any():
                d_prior_mu[sp_idx] = -beta * delta[mask].mean(0) / N * mask.sum()
        grads["species_prior_mu"] = d_prior_mu.astype(np.float32)

        # ── Reparameterization: dz/d(mu,log_var) ─────────────────────────
        # z = mu + eps * std = mu + eps * exp(0.5*log_var)
        # d(dec_loss)/d_z → d_z (from decoder input gradient)
        d_z = d_h  # gradient from decoder first hidden layer

        # Total gradient on mu: from reconstruction + KL
        d_mu      = d_z + d_mu_kl
        d_logvar  = d_z * (z - mu) * 0.5 + d_logvar_kl

        # ── Encoder backward ──────────────────────────────────────────────
        # Through mu and log_var heads
        h_enc_last = enc_acts[-1]
        grads["W_mu"]     = h_enc_last.T @ d_mu / N
        grads["b_mu"]     = d_mu.mean(0)
        grads["W_logvar"] = h_enc_last.T @ d_logvar / N
        grads["b_logvar"] = d_logvar.mean(0)

        d_h_enc = d_mu @ self.W_mu.T + d_logvar @ self.W_logvar.T

        enc_dW, enc_db = [], []
        for i in reversed(range(len(self.enc_W))):
            d_h_enc = d_h_enc * _relu_grad(enc_pre[i])
            enc_dW.insert(0, enc_acts[i].T @ d_h_enc / N)
            enc_db.insert(0, d_h_enc.mean(0))
            d_h_enc = d_h_enc @ self.enc_W[i].T
        grads["enc_W"] = enc_dW
        grads["enc_b"] = enc_db

        return grads

    # ─────────────────────────────────────────────────────────────────────
    # Adam update
    # ─────────────────────────────────────────────────────────────────────

    def _flatten_params(self) -> np.ndarray:
        parts = []
        for W, b in zip(self.enc_W, self.enc_b):
            parts += [W.ravel(), b]
        parts += [self.W_mu.ravel(), self.b_mu,
                  self.W_logvar.ravel(), self.b_logvar]
        for W, b in zip(self.dec_W, self.dec_b):
            parts += [W.ravel(), b]
        parts += [self.W_out.ravel(), self.b_out,
                  self.species_prior_mu.ravel()]
        return np.concatenate(parts)

    def _flatten_grads(self, grads: dict) -> np.ndarray:
        parts = []
        for dW, db in zip(grads["enc_W"], grads["enc_b"]):
            parts += [dW.ravel(), db]
        parts += [grads["W_mu"].ravel(), grads["b_mu"],
                  grads["W_logvar"].ravel(), grads["b_logvar"]]
        for dW, db in zip(grads["dec_W"], grads["dec_b"]):
            parts += [dW.ravel(), db]
        parts += [grads["W_out"].ravel(), grads["b_out"],
                  grads["species_prior_mu"].ravel()]
        return np.concatenate(parts)

    def _unflatten_params(self, flat: np.ndarray) -> None:
        idx = 0
        def _take(shape):
            nonlocal idx
            n = int(np.prod(shape))
            v = flat[idx:idx+n].reshape(shape)
            idx += n
            return v.astype(np.float32)

        for i in range(len(self.enc_W)):
            self.enc_W[i] = _take(self.enc_W[i].shape)
            self.enc_b[i] = _take(self.enc_b[i].shape)
        self.W_mu      = _take(self.W_mu.shape)
        self.b_mu      = _take(self.b_mu.shape)
        self.W_logvar  = _take(self.W_logvar.shape)
        self.b_logvar  = _take(self.b_logvar.shape)
        for i in range(len(self.dec_W)):
            self.dec_W[i] = _take(self.dec_W[i].shape)
            self.dec_b[i] = _take(self.dec_b[i].shape)
        self.W_out     = _take(self.W_out.shape)
        self.b_out     = _take(self.b_out.shape)
        self.species_prior_mu = _take(self.species_prior_mu.shape)

    def _adam_step(self, flat_grads: np.ndarray, lr: float) -> None:
        if self._m is None:
            n = len(flat_grads)
            self._m = np.zeros(n, dtype=np.float32)
            self._v = np.zeros(n, dtype=np.float32)
        self._t += 1
        self._m = self._beta1 * self._m + (1 - self._beta1) * flat_grads
        self._v = self._beta2 * self._v + (1 - self._beta2) * flat_grads**2
        m_hat = self._m / (1 - self._beta1**self._t)
        v_hat = self._v / (1 - self._beta2**self._t)
        delta = -lr * m_hat / (np.sqrt(v_hat) + self._eps_adam)
        flat  = self._flatten_params()
        self._unflatten_params(flat + delta.astype(np.float32))

    # ─────────────────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, species_ids: np.ndarray,
            epochs: int = 500, batch_size: int = 32,
            lr: float = 1e-3,
            beta_anneal_epochs: int = 200,
            patience: int = 40,
            verbose: bool = True) -> List[Dict]:
        """
        Train the E-VAE.

        Args:
            X:           (N, 70) augmented feature matrix
            species_ids: (N,) int species label per sample
            epochs:      training epochs
            batch_size:  mini-batch size
            lr:          Adam learning rate
            beta_anneal_epochs: epochs to ramp beta from 0 → beta_max
            patience:    early stopping patience (epochs without improvement)
        """
        N = len(X)
        best_loss  = float("inf")
        no_improve = 0

        if verbose:
            print(f"  [E-VAE] Training: {N} samples, {epochs} epochs, "
                  f"latent_dim={self.latent_dim}, beta_max={self.beta_max}")

        for epoch in range(epochs):
            # β annealing
            beta = min(self.beta_max,
                       self.beta_max * epoch / max(beta_anneal_epochs, 1))

            # Shuffle
            idx = self._rng.permutation(N)
            epoch_losses = []

            for start in range(0, N, batch_size):
                mb  = idx[start:start + batch_size]
                xb  = X[mb]
                spb = species_ids[mb]

                # Forward
                enc_acts, enc_pre, mu, log_var = self._encode_forward(xb)
                z = self._reparameterize(mu, log_var)
                dec_acts, dec_pre, x_recon = self._decode_forward(z)

                # Loss
                loss, loss_info = self._loss(xb, x_recon, mu, log_var, spb, beta)

                # Backward
                grads = self._backward(
                    xb, x_recon, enc_acts, enc_pre,
                    mu, log_var, z, dec_acts, dec_pre,
                    spb, beta, len(mb)
                )

                # Gradient clip
                flat_g = self._flatten_grads(grads)
                gnorm  = float(np.linalg.norm(flat_g))
                if gnorm > 1.0:
                    flat_g = flat_g * (1.0 / gnorm)

                self._adam_step(flat_g, lr)
                epoch_losses.append(loss_info)

            # Epoch stats
            mean_recon = float(np.mean([l["recon"] for l in epoch_losses]))
            mean_kl    = float(np.mean([l["kl"]    for l in epoch_losses]))
            mean_total = float(np.mean([l["total"] for l in epoch_losses]))

            record = {
                "epoch": epoch, "beta": beta,
                "recon": mean_recon, "kl": mean_kl, "total": mean_total,
            }
            self.train_history.append(record)

            # Early stopping
            if mean_total < best_loss - 1e-5:
                best_loss  = mean_total
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience and epoch > beta_anneal_epochs:
                if verbose:
                    print(f"  [E-VAE] Early stop at epoch {epoch}  "
                          f"best_loss={best_loss:.5f}")
                break

            if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
                print(f"  [E-VAE] ep {epoch:4d}  "
                      f"recon={mean_recon:.5f}  kl={mean_kl:.4f}  "
                      f"total={mean_total:.5f}  β={beta:.3f}")

        return self.train_history

    # ─────────────────────────────────────────────────────────────────────
    # Inference
    # ─────────────────────────────────────────────────────────────────────

    def encode(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode x to latent space.
        Returns (mu, log_var) — use mu as the deterministic latent point.
        """
        single = x.ndim == 1
        if single: x = x[np.newaxis]
        _, _, mu, log_var = self._encode_forward(x)
        if single: return mu[0], log_var[0]
        return mu, log_var

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Decode latent vector(s) to feature space."""
        single = z.ndim == 1
        if single: z = z[np.newaxis]
        _, _, x_recon = self._decode_forward(z)
        if single: return x_recon[0]
        return x_recon

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        """Encode then decode (reconstruction)."""
        mu, _ = self.encode(x)
        return self.decode(mu)

    def interpolate(self, x_a: np.ndarray, x_b: np.ndarray,
                     n_steps: int = 11) -> Tuple[np.ndarray, np.ndarray]:
        """
        Interpolate between two profiles in latent space.

        Args:
            x_a, x_b: two 70-dim feature vectors
            n_steps:   number of interpolation steps (including endpoints)

        Returns:
            alphas:    (n_steps,) interpolation coefficients [0→1]
            x_interps: (n_steps, 70) decoded interpolated profiles
        """
        z_a, _ = self.encode(x_a)
        z_b, _ = self.encode(x_b)
        alphas  = np.linspace(0, 1, n_steps)
        z_interps = np.array([(1-a)*z_a + a*z_b for a in alphas])
        x_interps = self.decode(z_interps)
        return alphas, x_interps

    def get_species_latents(self, X: np.ndarray,
                             labels: list) -> Dict[str, np.ndarray]:
        """Encode all profiles, group by species, return mean latent per species."""
        result = {}
        for i, (sp, ter, *_) in enumerate(labels):
            mu, _ = self.encode(X[i])
            if sp not in result:
                result[sp] = []
            result[sp].append(mu)
        return {sp: np.mean(zs, axis=0) for sp, zs in result.items()}

    # ─────────────────────────────────────────────────────────────────────
    # Serialization
    # ─────────────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                "enc_W": self.enc_W, "enc_b": self.enc_b,
                "W_mu": self.W_mu, "b_mu": self.b_mu,
                "W_logvar": self.W_logvar, "b_logvar": self.b_logvar,
                "dec_W": self.dec_W, "dec_b": self.dec_b,
                "W_out": self.W_out, "b_out": self.b_out,
                "species_prior_mu": self.species_prior_mu,
                "input_dim": self.input_dim,
                "latent_dim": self.latent_dim,
                "train_history": self.train_history,
            }, f)

    @classmethod
    def load(cls, path: str) -> "EVAE":
        with open(path, "rb") as f:
            d = pickle.load(f)
        vae = cls(input_dim=d["input_dim"], latent_dim=d["latent_dim"])
        vae.enc_W  = d["enc_W"]; vae.enc_b  = d["enc_b"]
        vae.W_mu   = d["W_mu"];  vae.b_mu   = d["b_mu"]
        vae.W_logvar = d["W_logvar"]; vae.b_logvar = d["b_logvar"]
        vae.dec_W  = d["dec_W"]; vae.dec_b  = d["dec_b"]
        vae.W_out  = d["W_out"]; vae.b_out  = d["b_out"]
        vae.species_prior_mu = d["species_prior_mu"]
        vae.train_history    = d.get("train_history", [])
        return vae