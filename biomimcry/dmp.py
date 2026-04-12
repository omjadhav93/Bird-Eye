"""
dmp.py — Dynamic Movement Primitives for Bird Wing Motion

Architecture:
  - DiscreteDMP  : Single stroke (takeoff, landing, flap burst)
  - RhythmicDMP  : Periodic wing-beat cycles (cruise, soar, glide)
  - HopfOscillator: Entrainable limit-cycle for phase generation

Reference: Ijspeert et al. (2013) "Dynamical movement primitives:
           learning attractor models for motor behaviors"
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Gaussian Basis Functions
# ─────────────────────────────────────────────────────────────────────────────

class GaussianBasisFunctions:
    """
    N evenly-spaced Gaussian kernels over the canonical phase [0,1].
    phi_i(x) = exp(-h_i * (x - c_i)^2)
    """

    def __init__(self, n_bfs: int = 20, overlap: float = 0.8):
        self.n_bfs = n_bfs
        centers = np.linspace(0.0, 1.0, n_bfs)
        # Bandwidth: derived from overlap between adjacent kernels
        if n_bfs > 1:
            diff = centers[1] - centers[0]
            h = -np.log(overlap) / (diff ** 2)
        else:
            h = 1.0
        self.centers = centers
        self.h = h

    def __call__(self, x: float) -> np.ndarray:
        """Evaluate all basis functions at phase x ∈ [0,1]."""
        x = np.clip(x, 0.0, 1.0)
        phi = np.exp(-self.h * (x - self.centers) ** 2)
        denom = phi.sum() + 1e-12
        return phi / denom  # normalized so they sum to 1


# ─────────────────────────────────────────────────────────────────────────────
# Canonical System
# ─────────────────────────────────────────────────────────────────────────────

class CanonicalSystem:
    """
    First-order decay:  dx/dt = -alpha_x * x / tau
    x starts at 1.0, decays to ~0 over one movement duration.
    For rhythmic DMPs x is replaced by an oscillating phase.
    """

    def __init__(self, alpha_x: float = 4.0, tau: float = 1.0):
        self.alpha_x = alpha_x
        self.tau = tau

    def rollout(self, dt: float, T: float) -> np.ndarray:
        """Discrete rollout → phase x at each timestep."""
        steps = int(T / dt) + 1
        x = np.zeros(steps)
        x[0] = 1.0
        for i in range(1, steps):
            x[i] = x[i - 1] + (-self.alpha_x * x[i - 1] / self.tau) * dt
        return x

    def rollout_rhythmic(self, dt: float, T: float,
                         omega: float = 1.0) -> np.ndarray:
        """Rhythmic phase: linearly increasing, wrapped to [0, 2π]."""
        t = np.arange(0, T + dt, dt)
        return (omega * t) % (2 * np.pi)


# ─────────────────────────────────────────────────────────────────────────────
# Discrete DMP  (single stroke)
# ─────────────────────────────────────────────────────────────────────────────

class DiscreteDMP:
    """
    Discrete DMP — models a finite movement from y0 → goal g.

    Transformation system:
      tau * dz/dt = alpha_z * (beta_z * (g - y) - z) + f(x)
      tau * dy/dt = z

    where f(x) = (Σ phi_i * w_i * x) * (g - y0)
    """

    def __init__(self,
                 n_bfs: int = 20,
                 alpha_z: float = 48.0,
                 beta_z: float = 12.0,
                 alpha_x: float = 4.0,
                 tau: float = 1.0):
        self.n_bfs = n_bfs
        self.alpha_z = alpha_z
        self.beta_z = beta_z
        self.tau = tau
        self.cs = CanonicalSystem(alpha_x=alpha_x, tau=tau)
        self.bfs = GaussianBasisFunctions(n_bfs=n_bfs)
        self.weights = np.zeros(n_bfs)
        self.y0 = 0.0
        self.goal = 1.0

    # ── Imitation Learning ────────────────────────────────────────────────

    def fit(self, trajectory: np.ndarray, dt: float) -> None:
        """
        Fit DMP weights to a demonstrated trajectory using locally weighted
        regression (LWR).

        Args:
            trajectory: 1-D array of joint angles (radians)
            dt:         timestep (seconds)
        """
        T = (len(trajectory) - 1) * dt
        self.y0 = float(trajectory[0])
        self.goal = float(trajectory[-1])

        # Numerical derivatives
        dy = np.gradient(trajectory, dt)
        ddy = np.gradient(dy, dt)

        # Canonical phase rollout — ensure same length as trajectory
        x_seq = self.cs.rollout(dt, T)
        n = len(trajectory)
        # Trim or pad x_seq to exactly n
        if len(x_seq) > n:
            x_seq = x_seq[:n]
        elif len(x_seq) < n:
            x_seq = np.pad(x_seq, (0, n - len(x_seq)), mode="edge")

        # Trim derivatives to same length
        dy      = dy[:n]
        ddy     = ddy[:n]

        # Compute the forcing term that the DMP must learn
        #   f_target = tau^2 * ddy - alpha_z*(beta_z*(g-y) - tau*dy)
        amp = self.goal - self.y0 if abs(self.goal - self.y0) > 1e-6 else 1.0
        f_target = (
            (self.tau ** 2) * ddy
            - self.alpha_z * (self.beta_z * (self.goal - trajectory[:n]) - self.tau * dy)
        ) / amp

        # Locally weighted regression per basis function
        for i in range(self.n_bfs):
            phi_seq = np.array([self.bfs(x)[i] for x in x_seq])
            s = x_seq  # regression variable
            num = np.dot(phi_seq * s, f_target)
            den = np.dot(phi_seq * s, s) + 1e-10
            self.weights[i] = num / den

    # ── Reproduction ──────────────────────────────────────────────────────

    def rollout(self, dt: float, T: Optional[float] = None,
                y0: Optional[float] = None,
                goal: Optional[float] = None) -> np.ndarray:
        """
        Replay the DMP, optionally with new start/goal.
        Returns trajectory array.
        """
        if T is None:
            T = self.tau
        if y0 is not None:
            self.y0 = y0
        if goal is not None:
            self.goal = goal

        steps = int(T / dt) + 1
        y = np.zeros(steps)
        z = np.zeros(steps)
        y[0] = self.y0
        z[0] = 0.0

        x_seq = self.cs.rollout(dt, T)

        amp = self.goal - self.y0 if abs(self.goal - self.y0) > 1e-6 else 1.0

        for i in range(1, steps):
            x = x_seq[min(i, len(x_seq) - 1)]
            phi = self.bfs(x)
            f = (np.dot(phi, self.weights) * x) * amp

            dz = (self.alpha_z * (self.beta_z * (self.goal - y[i - 1]) - z[i - 1]) + f) / self.tau
            dy = z[i - 1] / self.tau
            z[i] = z[i - 1] + dz * dt
            y[i] = y[i - 1] + dy * dt

        return y

    def to_dict(self) -> dict:
        return {
            "type": "discrete",
            "n_bfs": self.n_bfs,
            "alpha_z": self.alpha_z,
            "beta_z": self.beta_z,
            "alpha_x": self.cs.alpha_x,
            "tau": self.tau,
            "y0": float(self.y0),
            "goal": float(self.goal),
            "weights": self.weights.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DiscreteDMP":
        dmp = cls(n_bfs=d["n_bfs"], alpha_z=d["alpha_z"],
                  beta_z=d["beta_z"], alpha_x=d["alpha_x"], tau=d["tau"])
        dmp.y0 = d["y0"]
        dmp.goal = d["goal"]
        dmp.weights = np.array(d["weights"])
        return dmp


# ─────────────────────────────────────────────────────────────────────────────
# Rhythmic DMP  (periodic cruise wing-beat)
# ─────────────────────────────────────────────────────────────────────────────

class RhythmicDMP:
    """
    Rhythmic DMP for periodic wing-beats.

    Transformation system (Ijspeert 2013, Section 3.2):
      tau * dz/dt = alpha_z * (beta_z * (r*cos(phi) - y) - z) + f(phi)
      tau * dy/dt = z

    Phase phi advances at angular frequency omega (rad/s).
    Amplitude r is learned from the demonstration.
    Forcing term f(phi) is parameterized with Fourier-like basis on [0, 2π].
    """

    def __init__(self,
                 n_bfs: int = 20,
                 alpha_z: float = 25.0,
                 beta_z: float = 6.25,
                 tau: float = 1.0,
                 omega: float = None):
        self.n_bfs = n_bfs
        self.alpha_z = alpha_z
        self.beta_z = beta_z
        self.tau = tau
        self.omega = omega  # set during fit() from data period
        self.amplitude = 1.0
        self.offset = 0.0
        self.weights = np.zeros(n_bfs)
        self.cs = CanonicalSystem(tau=tau)

    # ── Basis (von Mises / wrapped Gaussian on circle) ────────────────────

    def _basis(self, phi: float) -> np.ndarray:
        """Rhythmic basis: N von Mises-like bumps around the circle."""
        centers = np.linspace(0, 2 * np.pi, self.n_bfs, endpoint=False)
        h = self.n_bfs / (2 * np.pi)  # concentration
        psi = np.exp(h * (np.cos(phi - centers) - 1.0))
        return psi / (psi.sum() + 1e-12)

    # ── Imitation Learning ────────────────────────────────────────────────

    def fit(self, trajectory: np.ndarray, dt: float) -> None:
        """
        Fit rhythmic DMP from one or more complete wing-beat cycles.

        Args:
            trajectory: 1-D periodic joint-angle array (radians)
            dt:         timestep (seconds)
        """
        T = (len(trajectory) - 1) * dt
        self.amplitude = (trajectory.max() - trajectory.min()) / 2.0
        self.offset = (trajectory.max() + trajectory.min()) / 2.0

        # Estimate period: detect positive zero-crossings of de-meaned signal
        centered = trajectory - self.offset
        crossings = np.where((centered[:-1] < 0) & (centered[1:] >= 0))[0]
        if len(crossings) >= 2:
            period = np.mean(np.diff(crossings)) * dt
        else:
            period = T  # fallback: whole trajectory is one cycle

        self.omega = 2 * np.pi / period
        self.tau = period / (2 * np.pi)

        # Numerical derivatives
        dy = np.gradient(trajectory, dt)
        ddy = np.gradient(dy, dt)

        # Phase sequence
        phi_seq = (self.omega * np.arange(len(trajectory)) * dt) % (2 * np.pi)

        # Target forcing term
        f_target = (
            (self.tau ** 2) * ddy
            - self.alpha_z * (
                self.beta_z * (self.amplitude * np.cos(phi_seq) + self.offset - trajectory)
                - self.tau * dy
            )
        )

        # LWR per basis function
        for i in range(self.n_bfs):
            psi_seq = np.array([self._basis(phi)[i] for phi in phi_seq])
            num = np.dot(psi_seq, f_target)
            den = psi_seq.sum() + 1e-10
            self.weights[i] = num / den

    # ── Reproduction ──────────────────────────────────────────────────────

    def rollout(self, dt: float, n_cycles: int = 3,
                amplitude_scale: float = 1.0,
                freq_scale: float = 1.0) -> np.ndarray:
        """
        Replay rhythmic DMP.

        Args:
            dt:              timestep
            n_cycles:        how many full wing-beat cycles to generate
            amplitude_scale: scale wing amplitude (e.g. 0.5 = half-flap for glide)
            freq_scale:      scale frequency (e.g. 2.0 = double speed for burst)
        """
        omega = self.omega * freq_scale
        amp = self.amplitude * amplitude_scale
        T = n_cycles * (2 * np.pi / omega)
        steps = int(T / dt) + 1

        y = np.zeros(steps)
        z = np.zeros(steps)
        y[0] = self.offset + amp
        z[0] = 0.0

        tau = self.tau / freq_scale

        for i in range(1, steps):
            phi = (omega * i * dt) % (2 * np.pi)
            psi = self._basis(phi)
            f = np.dot(psi, self.weights)

            target = amp * np.cos(phi) + self.offset
            dz = (self.alpha_z * (self.beta_z * (target - y[i - 1]) - z[i - 1]) + f) / tau
            dy_dt = z[i - 1] / tau
            z[i] = z[i - 1] + dz * dt
            y[i] = y[i - 1] + dy_dt * dt

        return y

    def to_dict(self) -> dict:
        return {
            "type": "rhythmic",
            "n_bfs": self.n_bfs,
            "alpha_z": self.alpha_z,
            "beta_z": self.beta_z,
            "tau": self.tau,
            "omega": float(self.omega),
            "amplitude": float(self.amplitude),
            "offset": float(self.offset),
            "weights": self.weights.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RhythmicDMP":
        dmp = cls(n_bfs=d["n_bfs"], alpha_z=d["alpha_z"],
                  beta_z=d["beta_z"], tau=d["tau"], omega=d["omega"])
        dmp.amplitude = d["amplitude"]
        dmp.offset = d["offset"]
        dmp.weights = np.array(d["weights"])
        return dmp


# ─────────────────────────────────────────────────────────────────────────────
# Hopf Oscillator  (rhythm entrainment for real-time coupling)
# ─────────────────────────────────────────────────────────────────────────────

class HopfOscillator:
    """
    Hopf oscillator for real-time wing-beat rhythm generation.
    Used at runtime to entrain wing-beat frequency to actual air conditions.

    dx/dt = (mu - r^2)*x - omega*y + epsilon * F(t)
    dy/dt = (mu - r^2)*y + omega*x

    r = sqrt(x^2 + y^2),  output = x (cosine-like)
    F(t) = external perturbation (e.g. air turbulence signal)
    """

    def __init__(self, omega: float = 2.0, mu: float = 1.0,
                 epsilon: float = 1.0):
        self.omega = omega    # natural frequency (rad/s)
        self.mu = mu          # limit cycle radius squared
        self.epsilon = epsilon  # coupling strength to external signal

    def simulate(self, dt: float, T: float,
                 perturbation: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Run Hopf oscillator forward in time.

        Args:
            dt:           timestep
            T:            total duration
            perturbation: external signal array (same length as output).
                          If None → free oscillation.
        Returns:
            x component (the usable wing-beat signal)
        """
        steps = int(T / dt) + 1
        x = np.zeros(steps)
        y_h = np.zeros(steps)
        x[0] = float(self.mu ** 0.5)  # start on limit cycle
        y_h[0] = 0.0

        if perturbation is None:
            perturbation = np.zeros(steps)

        for i in range(1, steps):
            r2 = x[i - 1] ** 2 + y_h[i - 1] ** 2
            F = perturbation[min(i, len(perturbation) - 1)]
            dx = ((self.mu - r2) * x[i - 1]
                  - self.omega * y_h[i - 1]
                  + self.epsilon * F)
            dy = ((self.mu - r2) * y_h[i - 1]
                  + self.omega * x[i - 1])
            x[i] = x[i - 1] + dx * dt
            y_h[i] = y_h[i - 1] + dy * dt

        return x

    def to_dict(self) -> dict:
        return {
            "omega": self.omega,
            "mu": self.mu,
            "epsilon": self.epsilon,
        }
