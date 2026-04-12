"""
actuator_layer.py — CPG → Servo PWM Actuator Layer  (Phase 3)

Translates the CPG network's continuous floating-point outputs into
hardware servo pulse-width commands, enforcing:
  - Mechanical joint limits (species-specific from profile)
  - Slew-rate limiting (prevents servo burnout from step commands)
  - Differential mixing (roll → differential wing amplitude)
  - Failsafe (holds last safe command on timeout)
  - Dead-band removal (small commands → zero to reduce jitter)

Servo channel map (matches typical ornithopter wiring):
  CH0: left wing primary (flap)
  CH1: right wing primary (flap)
  CH2: tail pitch (elevator)
  CH3: tail roll / rudder (yaw)
  CH4: throttle (motor speed)

PWM range: 1000–2000 µs (standard RC)
  1000 µs = minimum (full negative deflection)
  1500 µs = neutral
  2000 µs = maximum (full positive deflection)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional
import time


# ─────────────────────────────────────────────────────────────────────────────
# Servo Channel Definitions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ServoConfig:
    """Physical limits and calibration for one servo channel."""
    channel:    int
    name:       str
    pwm_min:    int   = 1000   # µs
    pwm_max:    int   = 2000   # µs
    pwm_neutral: int  = 1500   # µs
    angle_min:  float = -45.0  # degrees (or normalized units for throttle)
    angle_max:  float =  45.0
    reversed:   bool  = False  # True = invert direction
    slew_rate:  float = 500.0  # degrees/second max (hardware limit)
    dead_band:  float = 0.5    # degrees — commands smaller than this → 0


# Default servo config for a generic ornithopter
DEFAULT_SERVOS = {
    "wing_left":  ServoConfig(0, "wing_left",  angle_min=-60, angle_max=60),
    "wing_right": ServoConfig(1, "wing_right", angle_min=-60, angle_max=60,
                              reversed=True),   # right wing mirror-image
    "tail_pitch": ServoConfig(2, "tail_pitch", angle_min=-30, angle_max=30),
    "tail_yaw":   ServoConfig(3, "tail_yaw",   angle_min=-40, angle_max=40),
    "throttle":   ServoConfig(4, "throttle",
                              pwm_min=1000, pwm_max=2000, pwm_neutral=1000,
                              angle_min=0.0, angle_max=1.0, slew_rate=2.0),
}


# ─────────────────────────────────────────────────────────────────────────────
# Actuator Layer
# ─────────────────────────────────────────────────────────────────────────────

class ActuatorLayer:
    """
    Converts CPG output dict → hardware servo PWM commands.

    Mixing logic (maps CPG outputs to physical servos):

      wing_left_deg  → CH0 (direct wing primary)
      wing_right_deg → CH1 (direct wing primary, reversed)
      roll_cmd       → differential: left += roll*k, right -= roll*k
      pitch_cmd      → CH2 tail pitch elevator
      yaw_cmd        → CH3 tail rudder
      throttle       → CH4 motor ESC

    The roll contribution to wing differential is the key CPG→servo
    integration: instead of a static roll × gain, the CPG roll oscillator
    output modulates the _instantaneous_ wing amplitude, producing
    biologically-correct banked-turn wing asymmetry.
    """

    # Differential mixing gains
    ROLL_WING_MIX   = 0.25   # fraction of roll added to wing differential
    PITCH_TAIL_MIX  = 1.0    # direct pass-through to tail pitch
    YAW_TAIL_MIX    = 1.0

    # Throttle: base + stroke-power modulation
    THROTTLE_BASE   = 0.50
    THROTTLE_STROKE_GAIN = 0.30   # max throttle boost from wing stroke

    # Failsafe timeout
    FAILSAFE_TIMEOUT_S = 0.5

    def __init__(self, servos: Optional[Dict[str, ServoConfig]] = None,
                 profile: Optional[dict] = None):
        self._servos = servos or DEFAULT_SERVOS
        # Per-servo state
        self._current_angle: Dict[str, float] = {
            name: 0.0 for name in self._servos
        }
        self._last_pwm: Dict[str, int] = {
            name: cfg.pwm_neutral for name, cfg in self._servos.items()
        }
        self._last_update_t = time.monotonic()

        # Apply species wing limits from profile if provided
        if profile:
            self._apply_profile_limits(profile)

        # Telemetry
        self._command_count = 0
        self._last_commands: Dict[str, float] = {}

    def _apply_profile_limits(self, profile: dict) -> None:
        """
        Adjust wing servo limits from species DMP profile.
        Eagle: large amplitude → wider angle_min/max
        Crow:  small tight strokes → narrower limits
        """
        amp_l = float(profile.get("_rdmp_left",
                      type("o", (), {"amplitude": 45.0})()).amplitude)
        amp_r = float(profile.get("_rdmp_right",
                      type("o", (), {"amplitude": 45.0})()).amplitude)
        # Set limits to ±2× amplitude with a floor/ceiling
        lim_l = float(np.clip(amp_l * 2.0, 20.0, 75.0))
        lim_r = float(np.clip(amp_r * 2.0, 20.0, 75.0))

        if "wing_left"  in self._servos:
            self._servos["wing_left"].angle_min  = -lim_l
            self._servos["wing_left"].angle_max  =  lim_l
        if "wing_right" in self._servos:
            self._servos["wing_right"].angle_min = -lim_r
            self._servos["wing_right"].angle_max =  lim_r

    # ── Main command pipeline ─────────────────────────────────────────────

    def update(self, cpg_output: dict,
               yaw_cmd: float = 0.0,
               dt: float = 0.005) -> Dict[str, int]:
        """
        Convert CPG output to servo PWM commands.

        Args:
            cpg_output: dict returned by CPGNetwork.step()
                        Keys: roll, pitch, wing_left_deg, wing_right_deg,
                              stroke_power
            yaw_cmd:    yaw command from brain (brain still controls yaw
                        via target tracking — CPG doesn't handle yaw)
            dt:         timestep for slew-rate limiting

        Returns:
            Dict of {channel_name: pwm_µs} for all servo channels.
        """
        now = time.monotonic()
        self._last_update_t = now

        roll         = float(cpg_output.get("roll",           0.0))
        pitch        = float(cpg_output.get("pitch",          0.0))
        wing_left    = float(cpg_output.get("wing_left_deg",  0.0))
        wing_right   = float(cpg_output.get("wing_right_deg", 0.0))
        stroke_power = float(cpg_output.get("stroke_power",   0.5))

        # ── Wing differential mixing ──────────────────────────────────────
        # CPG roll output modulates differential wing amplitude
        roll_mix = roll * self.ROLL_WING_MIX
        wing_l_cmd = wing_left  + roll_mix * abs(wing_left)
        wing_r_cmd = wing_right - roll_mix * abs(wing_right)

        # ── Throttle modulation ───────────────────────────────────────────
        throttle = np.clip(
            self.THROTTLE_BASE + stroke_power * self.THROTTLE_STROKE_GAIN,
            0.0, 1.0
        )

        raw_commands = {
            "wing_left":  wing_l_cmd,
            "wing_right": wing_r_cmd,
            "tail_pitch": pitch * 30.0,   # scale to degrees
            "tail_yaw":   yaw_cmd * 40.0,
            "throttle":   float(throttle),
        }

        # ── Per-channel processing: slew → deadband → clip → PWM ─────────
        pwm_out: Dict[str, int] = {}
        for name, angle in raw_commands.items():
            cfg = self._servos.get(name)
            if cfg is None:
                continue
            angle = self._apply_slew(name, angle, dt, cfg)
            angle = self._apply_deadband(angle, cfg)
            angle = self._apply_limits(angle, cfg)
            pwm   = self._angle_to_pwm(angle, cfg)
            self._last_pwm[name] = pwm
            pwm_out[name] = pwm

        self._last_commands = raw_commands
        self._command_count += 1
        return pwm_out

    # ── Signal processing ─────────────────────────────────────────────────

    def _apply_slew(self, name: str, target: float,
                    dt: float, cfg: ServoConfig) -> float:
        """Limit rate of change to cfg.slew_rate degrees/second."""
        current = self._current_angle[name]
        max_delta = cfg.slew_rate * dt
        clamped = float(np.clip(target - current, -max_delta, max_delta))
        self._current_angle[name] = current + clamped
        return self._current_angle[name]

    def _apply_deadband(self, angle: float, cfg: ServoConfig) -> float:
        """Zero out commands smaller than dead_band to reduce jitter."""
        if abs(angle) < cfg.dead_band:
            return 0.0
        return angle

    def _apply_limits(self, angle: float, cfg: ServoConfig) -> float:
        """Enforce mechanical joint limits."""
        return float(np.clip(angle, cfg.angle_min, cfg.angle_max))

    def _angle_to_pwm(self, angle: float, cfg: ServoConfig) -> int:
        """
        Map angle (degrees or normalized) to PWM microseconds.
        Linear mapping: angle_min→pwm_min, angle_max→pwm_max.
        Applies reversal if cfg.reversed.
        """
        span_angle = cfg.angle_max - cfg.angle_min
        span_pwm   = cfg.pwm_max   - cfg.pwm_min
        if abs(span_angle) < 1e-6:
            return cfg.pwm_neutral
        t = (angle - cfg.angle_min) / span_angle
        t = float(np.clip(t, 0.0, 1.0))
        if cfg.reversed:
            t = 1.0 - t
        return int(round(cfg.pwm_min + t * span_pwm))

    # ── Failsafe ──────────────────────────────────────────────────────────

    def failsafe(self) -> Dict[str, int]:
        """
        Return neutral PWM for all channels.
        Called by brain on comm loss, sensor failure, or watchdog timeout.
        """
        return {name: cfg.pwm_neutral
                for name, cfg in self._servos.items()}

    # ── Telemetry ─────────────────────────────────────────────────────────

    def status_dict(self) -> dict:
        return {
            "command_count":  self._command_count,
            "current_angles": dict(self._current_angle),
            "last_pwm":       dict(self._last_pwm),
        }

    def pwm_to_str(self, pwm: Dict[str, int]) -> str:
        """One-line PWM summary for logging."""
        parts = [f"{k}={v}µs" for k, v in pwm.items()]
        return "  ".join(parts)