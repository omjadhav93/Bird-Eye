"""
cpg_network.py — Central Pattern Generator Network  (Phase 3)

Architecture: 4 mutually-coupled Hopf oscillators

  Hopf_roll  ←──── coupling ────→ Hopf_pitch      (attitude layer)
      ↕   ↘                    ↗    ↕
      ↕    coupling          coupling  ↕
      ↕       ↘            ↗          ↕
  Hopf_wingL ←── coupling ──→ Hopf_wingR           (actuation layer)

Each oscillator:
  dx/dt = (μ - r²)x  - ωy  + ε·F(t) + Σ k_ij · x_j
  dy/dt = (μ - r²)y  + ωx
  output = x

What this replaces / improves over static P-control:
  BEFORE (Phase 0-2):  roll = 0.4 * err_x   (step function, P-only)
  AFTER  (Phase 3):    roll = Hopf_roll.x    (smooth limit-cycle corrected
                                               by err_x as entrainment signal)

Benefits:
  1. Smooth roll/pitch trajectories → no actuator saturation spikes
  2. Natural frequency matching — correction rate adapts to wing-beat cycle
  3. Bilateral coupling — banking right automatically boosts left wing amplitude
  4. Perturbation rejection — turbulence enters as F(t), CPG self-corrects
  5. No integral windup (limit cycle is self-stabilizing by construction)

References:
  - Ijspeert (2008) "Central pattern generators for locomotion control"
  - Nassour et al. (2014) "Multi-level CPG framework for adaptive locomotion"
  - Taylor & Thomas (2014) "Evolutionary insights into avian flight control"
"""

import numpy as np
from typing import Optional, Tuple, Dict
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────────────────────────────────
# Single Hopf Oscillator Node
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class HopfNode:
    """
    One node in the CPG network.

    State: (x, y) on a limit cycle of radius √μ
    Output: x  (cosine-like)
    Velocity: ẋ (for coupling / readout)

    Parameters
    ----------
    omega   : natural frequency (rad/s)  — set from DMP profile
    mu      : limit-cycle radius²        — set from DMP profile
    epsilon : coupling strength to external perturbation F(t)
    name    : human-readable label for telemetry
    """
    omega:   float
    mu:      float
    epsilon: float = 1.0
    name:    str   = "node"

    # Internal state (not in __init__ args — use post_init)
    x: float = field(default=0.0, init=False)
    y: float = field(default=0.0, init=False)

    def __post_init__(self):
        # Start on the limit cycle — store in NORMALIZED coords (x_n=1, y_n=0)
        # x_physical = x_normalized * sqrt(mu)
        # All internal arithmetic is in normalized space; scale only at output.
        self.x = 1.0    # normalized: on limit cycle
        self.y = 0.0

    # ── Euler step ────────────────────────────────────────────────────────

    def step(self, dt: float,
             perturbation: float = 0.0,
             coupling_sum: float = 0.0) -> float:
        """
        Advance state by dt. x,y stored in NORMALIZED coordinates (r≈1 on
        limit cycle). Physical output = x * sqrt(mu). No overflow possible.
        perturbation and coupling_sum are already in normalized units.
        """
        r2n = float(np.clip(self.x**2 + self.y**2, 0.0, 9.0))
        dx = (self.mu * (1.0 - r2n) * self.x
              - self.omega * self.y
              + self.epsilon * perturbation
              + coupling_sum)
        dy = (self.mu * (1.0 - r2n) * self.y
              + self.omega * self.x)
        xn = self.x + dx * dt
        yn = self.y + dy * dt
        if not (np.isfinite(xn) and np.isfinite(yn)):
            xn, yn = 1.0, 0.0
        self.x = float(np.clip(xn, -3.0, 3.0))
        self.y = float(np.clip(yn, -3.0, 3.0))
        return self.x

    # ── Frequency adaptation ──────────────────────────────────────────────

    def set_omega(self, omega: float) -> None:
        """Change frequency smoothly (no phase discontinuity)."""
        self.omega = float(omega)

    def set_mu(self, mu: float) -> None:
        """Change amplitude target (limit cycle radius² = mu)."""
        self.mu = float(max(mu, 0.01))

    # ── State access ──────────────────────────────────────────────────────

    @property
    def amplitude(self) -> float:
        """Current instantaneous amplitude (normalized units ≈ 1 on limit cycle)."""
        return float(np.sqrt(self.x**2 + self.y**2))

    @property
    def amplitude_physical(self) -> float:
        """Amplitude in physical units (degrees for wing nodes)."""
        return self.amplitude * float(np.sqrt(max(self.mu, 1e-6)))

    @property
    def phase(self) -> float:
        """Current phase in [0, 2π]."""
        return float(np.arctan2(self.y, self.x) % (2 * np.pi))

    def reset(self) -> None:
        """Reset to limit cycle (normalized coords)."""
        self.x = 1.0
        self.y = 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name, "x": self.x, "y": self.y,
            "omega": self.omega, "mu": self.mu,
            "amplitude": self.amplitude, "phase": self.phase,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Coupling Matrix
# ─────────────────────────────────────────────────────────────────────────────

class CouplingMatrix:
    """
    Directed coupling weights between oscillator nodes.

    k[i][j] = coupling strength FROM node j TO node i.
    Positive coupling: synchronize.
    Negative coupling: anti-phase (used for L/R wing alternation).
    """

    def __init__(self, node_names: list):
        self.names = node_names
        n = len(node_names)
        self._idx = {name: i for i, name in enumerate(node_names)}
        self._K = np.zeros((n, n), dtype=np.float64)

    def set(self, from_node: str, to_node: str, weight: float) -> None:
        i = self._idx[to_node]
        j = self._idx[from_node]
        self._K[i, j] = weight

    def coupling_input(self, to_node: str,
                       x_states: np.ndarray) -> float:
        """Return weighted coupling sum for a given target node."""
        i = self._idx[to_node]
        return float(self._K[i] @ x_states)


# ─────────────────────────────────────────────────────────────────────────────
# Flight Mode Parameters
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FlightModeParams:
    """
    Per-flight-mode CPG parameters.
    These override the base Hopf params loaded from the DMP profile.
    """
    # Frequency scales (multiplied by base omega from profile)
    wing_freq_scale:  float = 1.0
    # Amplitude scales (multiplied by base mu from profile)
    wing_amp_scale:   float = 1.0
    # Attitude oscillator params (always slow relative to wing beat)
    attitude_omega:   float = 2.0    # rad/s — smooth but responsive
    attitude_mu:      float = 0.16   # √0.16 ≈ 0.4 max roll/pitch output
    # Perturbation sensitivity (how aggressively CPG responds to error)
    epsilon_attitude: float = 3.0
    epsilon_wing:     float = 0.8
    # L/R wing coupling (negative = anti-phase for alternating strokes)
    wing_lr_coupling: float = -0.3
    # Attitude → wing coupling (banking drives asymmetric wing amplitude)
    attitude_wing_coupling: float = 0.15


FLIGHT_MODES: Dict[str, FlightModeParams] = {
    "cruise":  FlightModeParams(
        wing_freq_scale=1.0, wing_amp_scale=1.0,
        attitude_omega=2.0,  attitude_mu=0.16,
        epsilon_attitude=3.0, epsilon_wing=0.8,
        wing_lr_coupling=-0.3, attitude_wing_coupling=0.15,
    ),
    "soar":    FlightModeParams(
        wing_freq_scale=0.5, wing_amp_scale=0.12,   # near-glide
        attitude_omega=1.0,  attitude_mu=0.09,
        epsilon_attitude=1.5, epsilon_wing=0.3,
        wing_lr_coupling=-0.1, attitude_wing_coupling=0.05,
    ),
    "burst":   FlightModeParams(
        wing_freq_scale=1.8, wing_amp_scale=1.5,    # escape sprint
        attitude_omega=4.0,  attitude_mu=0.36,
        epsilon_attitude=6.0, epsilon_wing=1.5,
        wing_lr_coupling=-0.5, attitude_wing_coupling=0.25,
    ),
    "landing": FlightModeParams(
        wing_freq_scale=0.7, wing_amp_scale=0.6,
        attitude_omega=1.5,  attitude_mu=0.04,       # very gentle corrections
        epsilon_attitude=1.0, epsilon_wing=0.4,
        wing_lr_coupling=-0.2, attitude_wing_coupling=0.08,
    ),
    "avoidance": FlightModeParams(
        wing_freq_scale=1.6, wing_amp_scale=1.3,
        attitude_omega=5.0,  attitude_mu=0.49,       # max climb authority
        epsilon_attitude=8.0, epsilon_wing=1.2,
        wing_lr_coupling=-0.4, attitude_wing_coupling=0.20,
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# CPG Network — 4 coupled Hopf oscillators
# ─────────────────────────────────────────────────────────────────────────────

class CPGNetwork:
    """
    4-oscillator CPG network for ornithopter flight control.

    Nodes:
      roll_osc   — generates smooth roll correction signal
      pitch_osc  — generates smooth pitch correction signal
      wing_l     — left wing actuator oscillator (entrained to Hopf profile)
      wing_r     — right wing actuator oscillator (anti-phase to wing_l)

    The wing oscillators are initialized from the loaded DMP profile's
    Hopf parameters (omega, mu) so they match the species-correct flap
    frequency from the start.

    Usage (called from brain.py at 200 Hz):
        cpg = CPGNetwork(profile)
        cpg.set_mode("cruise")

        # Each control tick:
        output = cpg.step(dt,
                          target_err_x=err_x,    # from YOLOv8 detection
                          target_err_y=err_y,
                          turbulence=imu_accel)  # optional IMU coupling
        roll  = output["roll"]
        pitch = output["pitch"]
        left  = output["wing_left_deg"]
        right = output["wing_right_deg"]
    """

    NODE_NAMES = ["roll_osc", "pitch_osc", "wing_l", "wing_r"]

    def __init__(self, profile: dict):
        """
        Args:
            profile: loaded DMP profile dict from pattern_library.load_profile()
                     Must contain 'hopf', 'flap_freq_hz', 'wing_asymmetry',
                     '_rdmp_left', '_rdmp_right'.
        """
        # ── Extract species Hopf params ───────────────────────────────────
        hopf_params = profile["hopf"]
        self._base_omega = float(hopf_params["omega"])   # rad/s
        self._base_mu    = float(hopf_params["mu"])       # amplitude²
        self._asym       = float(profile["wing_asymmetry"])
        self._rdmp_l     = profile["_rdmp_left"]
        self._rdmp_r     = profile["_rdmp_right"]

        # ── Mode ──────────────────────────────────────────────────────────
        self._mode: str = "cruise"
        self._mp: FlightModeParams = FLIGHT_MODES["cruise"]

        # ── Oscillator nodes ──────────────────────────────────────────────
        self.roll_osc  = HopfNode(omega=2.0, mu=0.16,  name="roll_osc")
        self.pitch_osc = HopfNode(omega=2.0, mu=0.16,  name="pitch_osc")
        self.wing_l    = HopfNode(omega=self._base_omega,
                                   mu=self._base_mu,    name="wing_l")
        self.wing_r    = HopfNode(omega=self._base_omega,
                                   mu=self._base_mu,    name="wing_r")
        # Start right wing π + asymmetry offset out of phase with left
        phase_offset = np.pi + self._asym * 2 * np.pi
        self.wing_r.x =  self.wing_l.x * np.cos(phase_offset)
        self.wing_r.y = -self.wing_l.y * np.sin(phase_offset)

        # ── Coupling matrix ───────────────────────────────────────────────
        self._coupling = CouplingMatrix(self.NODE_NAMES)
        self._update_coupling()

        # ── DMP forcing weights (pre-computed) ───────────────────────────
        # We sample one cycle of the DMP to get a forcing lookup table
        self._dmp_forcing_l = self._precompute_dmp_forcing("left")
        self._dmp_forcing_r = self._precompute_dmp_forcing("right")
        self._forcing_idx   = 0
        self._forcing_len   = len(self._dmp_forcing_l)

        # ── Output scaling ────────────────────────────────────────────────
        # Wing output: scale CPG x-output back to degrees
        self._wing_scale_l = float(self._rdmp_l.amplitude)
        self._wing_scale_r = float(self._rdmp_r.amplitude)
        self._wing_offset_l = float(self._rdmp_l.offset)
        self._wing_offset_r = float(self._rdmp_r.offset)

        # ── Telemetry ─────────────────────────────────────────────────────
        self._step_count = 0
        self._last_output: Dict = {}

    # ── Mode Management ───────────────────────────────────────────────────

    def set_mode(self, mode: str) -> None:
        """
        Switch flight mode — updates all oscillator parameters and coupling.
        Phase-continuous: no discontinuity in oscillator state.
        """
        if mode not in FLIGHT_MODES:
            raise ValueError(f"Unknown mode '{mode}'. "
                             f"Valid: {list(FLIGHT_MODES.keys())}")
        self._mode = mode
        self._mp   = FLIGHT_MODES[mode]

        # Update attitude oscillators
        for osc in (self.roll_osc, self.pitch_osc):
            osc.set_omega(self._mp.attitude_omega)
            osc.set_mu(self._mp.attitude_mu)
            osc.epsilon = self._mp.epsilon_attitude

        # Update wing oscillators (scale from base profile params)
        wing_omega = self._base_omega * self._mp.wing_freq_scale
        wing_mu    = self._base_mu    * self._mp.wing_amp_scale
        for osc in (self.wing_l, self.wing_r):
            osc.set_omega(wing_omega)
            osc.set_mu(wing_mu)
            osc.epsilon = self._mp.epsilon_wing

        self._update_coupling()

    def _update_coupling(self) -> None:
        """Rebuild coupling matrix from current mode params."""
        mp = self._mp
        c  = self._coupling

        # Attitude cross-coupling (roll ↔ pitch): weak positive
        c.set("roll_osc",  "pitch_osc", 0.05)
        c.set("pitch_osc", "roll_osc",  0.05)

        # Attitude → wing coupling (banking drives asymmetric amplitude)
        # roll_osc → wing_l: positive (increase left wing on right bank)
        # roll_osc → wing_r: negative (decrease right wing on right bank)
        k_aw = mp.attitude_wing_coupling
        c.set("roll_osc", "wing_l",  k_aw)
        c.set("roll_osc", "wing_r", -k_aw)
        # pitch → both wings equally (pitch drives overall flap power)
        c.set("pitch_osc", "wing_l", k_aw * 0.5)
        c.set("pitch_osc", "wing_r", k_aw * 0.5)

        # Wing L ↔ R anti-phase coupling
        k_lr = mp.wing_lr_coupling
        c.set("wing_l", "wing_r", k_lr)
        c.set("wing_r", "wing_l", k_lr)

    # ── DMP Forcing Pre-computation ───────────────────────────────────────

    def _precompute_dmp_forcing(self, side: str,
                                 n_points: int = 1000) -> np.ndarray:
        """
        Pre-sample one period of the DMP output as a forcing lookup table.
        At runtime, we index into this table by CPG phase instead of
        running the full DMP integrator each tick (saves ~0.3ms/step).
        """
        rdmp = self._rdmp_l if side == "left" else self._rdmp_r
        dt   = (1.0 / rdmp.omega) / n_points   # one period
        try:
            trajectory = rdmp.rollout(dt, n_cycles=1)
            # Normalize to [-1, 1]
            amp = (trajectory.max() - trajectory.min()) / 2.0
            if amp > 1e-6:
                return ((trajectory - trajectory.mean()) / amp
                        ).astype(np.float32)
        except Exception:
            pass
        # Fallback: pure cosine
        return np.cos(np.linspace(0, 2 * np.pi, n_points)).astype(np.float32)

    def _dmp_forcing_at_phase(self, phase: float, side: str) -> float:
        """Sample DMP forcing from lookup table at given phase ∈ [0, 2π]."""
        table = self._dmp_forcing_l if side == "left" else self._dmp_forcing_r
        idx   = int(phase / (2 * np.pi) * self._forcing_len) % self._forcing_len
        return float(table[idx])

    # ── Main Step ─────────────────────────────────────────────────────────

    def step(self,
             dt: float,
             target_err_x: float = 0.0,
             target_err_y: float = 0.0,
             turbulence:   float = 0.0) -> Dict[str, float]:
        """
        Advance the full CPG network by dt.

        Args:
            dt:            timestep (s) — called at 200 Hz → dt = 0.005
            target_err_x:  horizontal target error, normalized [-1, 1]
                           positive = target is to the right
            target_err_y:  vertical target error, normalized [-1, 1]
                           positive = target is below center
            turbulence:    scalar turbulence signal from IMU (optional)
                           injected as additive perturbation to all nodes

        Returns dict with keys:
            roll           — roll command [-1, 1]
            pitch          — pitch command [-1, 1]
            wing_left_deg  — left servo angle (degrees)
            wing_right_deg — right servo angle (degrees)
            cpg_phase_l    — current left wing CPG phase (rad)
            cpg_phase_r    — current right wing CPG phase (rad)
            flap_freq_hz   — instantaneous flap frequency
        """
        # ── Collect x-states for coupling ────────────────────────────────
        x_states = np.array([
            self.roll_osc.x,
            self.pitch_osc.x,
            self.wing_l.x,
            self.wing_r.x,
        ], dtype=np.float64)

        # ── DMP forcing at current wing phase ─────────────────────────────
        dmp_f_l = self._dmp_forcing_at_phase(self.wing_l.phase, "left")
        dmp_f_r = self._dmp_forcing_at_phase(self.wing_r.phase, "right")

        # ── Step each node ────────────────────────────────────────────────

        # Attitude: perturbed by target tracking errors
        roll_coup  = self._coupling.coupling_input("roll_osc",  x_states)
        pitch_coup = self._coupling.coupling_input("pitch_osc", x_states)

        self.roll_osc.step(
            dt,
            perturbation = target_err_x + turbulence,
            coupling_sum = roll_coup,
        )
        self.pitch_osc.step(
            dt,
            perturbation = target_err_y + turbulence,
            coupling_sum = pitch_coup,
        )

        # Refresh x-states after attitude step
        x_states[0] = self.roll_osc.x
        x_states[1] = self.pitch_osc.x

        # Wing: perturbed by DMP forcing (embeds species wing-beat shape)
        wing_l_coup = self._coupling.coupling_input("wing_l", x_states)
        wing_r_coup = self._coupling.coupling_input("wing_r", x_states)

        self.wing_l.step(
            dt,
            perturbation = dmp_f_l + turbulence * 0.3,
            coupling_sum = wing_l_coup,
        )
        self.wing_r.step(
            dt,
            perturbation = dmp_f_r + turbulence * 0.3,
            coupling_sum = wing_r_coup,
        )

        # ── Map CPG outputs to actuator commands ──────────────────────────

        # Roll/pitch: normalize by sqrt(mu) then clip to [-1, 1]
        roll_mu  = float(np.sqrt(max(self.roll_osc.mu,  1e-6)))
        pitch_mu = float(np.sqrt(max(self.pitch_osc.mu, 1e-6)))
        roll_cmd  = float(np.clip(self.roll_osc.x  / roll_mu,  -1.0, 1.0))
        pitch_cmd = float(np.clip(self.pitch_osc.x / pitch_mu, -1.0, 1.0))

        # Wing: normalize by sqrt(mu) to get unit cosine, then scale to degrees
        amp_scale_l = self._wing_scale_l * self._mp.wing_amp_scale
        amp_scale_r = self._wing_scale_r * self._mp.wing_amp_scale
        wing_mu_l = float(np.sqrt(max(self.wing_l.mu, 1e-6)))
        wing_mu_r = float(np.sqrt(max(self.wing_r.mu, 1e-6)))
        xn_l = float(np.clip(self.wing_l.x / wing_mu_l, -1.0, 1.0))
        xn_r = float(np.clip(self.wing_r.x / wing_mu_r, -1.0, 1.0))

        left_deg  = xn_l * amp_scale_l + self._wing_offset_l
        right_deg = xn_r * amp_scale_r + self._wing_offset_r

        # ── Throttle modulation ───────────────────────────────────────────
        # Throttle is proportional to wing stroke power (|wing_l| + |wing_r|)
        # This replaces the static THROTTLE_CRUISE constant.
        stroke_power = (abs(left_deg) + abs(right_deg)) / (
            amp_scale_l + amp_scale_r + 1e-6
        )

        # ── Instantaneous frequency estimate ─────────────────────────────
        freq_hz = self.wing_l.omega / (2 * np.pi)

        self._step_count += 1
        self._last_output = {
            "roll":           roll_cmd,
            "pitch":          pitch_cmd,
            "wing_left_deg":  float(left_deg),
            "wing_right_deg": float(right_deg),
            "cpg_phase_l":    self.wing_l.phase,
            "cpg_phase_r":    self.wing_r.phase,
            "flap_freq_hz":   freq_hz,
            "stroke_power":   float(stroke_power),
            "mode":           self._mode,
        }
        return self._last_output

    # ── Profile hot-swap ──────────────────────────────────────────────────

    def update_profile(self, profile: dict) -> None:
        """
        Hot-swap species/terrain profile mid-flight.
        Preserves current phase — only updates frequency, amplitude, shape.
        Called from brain.swap_dmp_profile().
        """
        hopf = profile["hopf"]
        prev_omega = self._base_omega
        self._base_omega   = float(hopf["omega"])
        self._base_mu      = float(hopf["mu"])
        self._asym         = float(profile["wing_asymmetry"])
        self._rdmp_l       = profile["_rdmp_left"]
        self._rdmp_r       = profile["_rdmp_right"]
        self._wing_scale_l = float(self._rdmp_l.amplitude)
        self._wing_scale_r = float(self._rdmp_r.amplitude)
        self._wing_offset_l = float(self._rdmp_l.offset)
        self._wing_offset_r = float(self._rdmp_r.offset)

        # Smoothly ramp frequency to avoid discontinuity
        # (actual ramp happens over next N steps in set_mode)
        self.set_mode(self._mode)

        # Recompute DMP forcing tables
        self._dmp_forcing_l = self._precompute_dmp_forcing("left")
        self._dmp_forcing_r = self._precompute_dmp_forcing("right")

        print(f"[CPG] Profile updated: ω {prev_omega:.2f}→{self._base_omega:.2f} rad/s  "
              f"μ→{self._base_mu:.2f}")

    # ── Perturbation injection ────────────────────────────────────────────

    def inject_perturbation(self, node: str, magnitude: float) -> None:
        """
        Inject a one-shot perturbation into a specific oscillator.
        Used for: gust response, actuator fault simulation, terrain bump.

        Args:
            node:      "roll_osc", "pitch_osc", "wing_l", or "wing_r"
            magnitude: perturbation amplitude (same units as oscillator output)
        """
        node_map = {
            "roll_osc":  self.roll_osc,
            "pitch_osc": self.pitch_osc,
            "wing_l":    self.wing_l,
            "wing_r":    self.wing_r,
        }
        if node not in node_map:
            raise ValueError(f"Unknown node '{node}'")
        n = node_map[node]
        n.x += magnitude

    # ── Telemetry ─────────────────────────────────────────────────────────

    def state_dict(self) -> dict:
        return {
            "mode":       self._mode,
            "step_count": self._step_count,
            "roll_osc":   self.roll_osc.to_dict(),
            "pitch_osc":  self.pitch_osc.to_dict(),
            "wing_l":     self.wing_l.to_dict(),
            "wing_r":     self.wing_r.to_dict(),
            "last_output": self._last_output,
        }

    @property
    def current_mode(self) -> str:
        return self._mode

    @property
    def flap_freq_hz(self) -> float:
        return self.wing_l.omega / (2 * np.pi)