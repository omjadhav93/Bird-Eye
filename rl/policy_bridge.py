"""
rl/policy_bridge.py — RL Policy → Brain/CPG Runtime Bridge  (Phase 4)

This is the hardware transfer layer. At runtime on the ornithopter:

  camera → TerrainCNN → terrain label     (Phase 2)
  terrain → DMP profile → CPGNetwork      (Phase 1 + 3)
  CPG outputs → ActuatorLayer → PWM       (Phase 3)
       ↑
  [NEW] PPO policy → CPG amplitude delta  (Phase 4)
       ↑
  RL observation from brain.status()

The RL policy runs at 5 Hz (same as terrain CNN) and outputs
amplitude/throttle modulations on top of the CPG's base rhythm.
CPG continues at 200 Hz — RL only adjusts its parameters.

Integration in brain.py:
    from rl.policy_bridge import RLPolicyBridge
    bridge = RLPolicyBridge(checkpoint_dir="rl/checkpoints")
    ...
    # In tick() at 5 Hz:
    rl_action = bridge.update(brain.status(), terrain)
    brain._cpg.wing_l.mu *= (1 + rl_action[0] * 0.3)
    brain._cpg.wing_r.mu *= (1 + rl_action[1] * 0.3)
"""

import sys
import numpy as np
import yaml
from pathlib import Path
from typing import Optional, Tuple, Dict
from collections import deque
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rl" / "ppo"))

TERRAINS = ["desert", "mountain", "forest"]
TERRAIN_IDX = {t: i for i, t in enumerate(TERRAINS)}

# RL policy runs at 5 Hz (every 40 CPG ticks at 200 Hz)
RL_HZ = 5


# ─────────────────────────────────────────────────────────────────────────────
# Observation builder — brain.status() → RL observation vector
# ─────────────────────────────────────────────────────────────────────────────

def _build_rl_obs(brain_status: dict, terrain: str) -> np.ndarray:
    """
    Convert brain.status() dict to the 32-dim RL observation vector.

    This is the inverse of OrnithopterSim._obs() — we map from available
    brain telemetry to the observation space the policy was trained on.

    Fields available from brain.status():
      cpg.roll_osc.{x,y,phase,amplitude}
      cpg.pitch_osc.{x,y,phase,amplitude}
      cpg.wing_l.{x,y,phase,amplitude}
      cpg.wing_r.{x,y,phase,amplitude}
      cpg.last_output.{roll,pitch,wing_left_deg,wing_right_deg,flap_freq_hz,
                       stroke_power}
      actuator.current_angles.{wing_left,wing_right,tail_pitch,tail_yaw,throttle}
    """
    cpg = brain_status.get("cpg", {})
    act = brain_status.get("actuator", {})
    last = cpg.get("last_output", {})
    angles = act.get("current_angles", {})

    def _g(d, *keys, default=0.0):
        for k in keys:
            if isinstance(d, dict): d = d.get(k, default)
            else: return default
        return float(d) if isinstance(d, (int, float)) else default

    roll_osc  = cpg.get("roll_osc",  {})
    pitch_osc = cpg.get("pitch_osc", {})
    wing_l    = cpg.get("wing_l",    {})
    wing_r    = cpg.get("wing_r",    {})

    # Terrain one-hot (3 dims)
    t_oh = np.zeros(3, dtype=np.float32)
    t_oh[TERRAIN_IDX.get(terrain, 0)] = 1.0

    # CPG oscillator states (normalized by assumed limit cycle r=1)
    roll_x    = float(np.clip(_g(roll_osc,  "x"),  -2, 2))
    roll_y    = float(np.clip(_g(roll_osc,  "y"),  -2, 2))
    pitch_x   = float(np.clip(_g(pitch_osc, "x"),  -2, 2))
    pitch_y   = float(np.clip(_g(pitch_osc, "y"),  -2, 2))
    wing_l_x  = float(np.clip(_g(wing_l,   "x"),  -2, 2))
    wing_l_y  = float(np.clip(_g(wing_l,   "y"),  -2, 2))
    wing_r_x  = float(np.clip(_g(wing_r,   "x"),  -2, 2))
    wing_r_y  = float(np.clip(_g(wing_r,   "y"),  -2, 2))

    # Wing phase (sin/cos)
    phase_l = float(_g(wing_l, "phase"))
    phase_r = float(_g(wing_r, "phase"))

    # Control outputs
    roll_cmd  = float(np.clip(_g(last, "roll"),   -1, 1))
    pitch_cmd = float(np.clip(_g(last, "pitch"),  -1, 1))
    wl_deg    = float(_g(last, "wing_left_deg")  / 30.0)
    wr_deg    = float(_g(last, "wing_right_deg") / 30.0)
    freq_hz   = float(_g(last, "flap_freq_hz")   / 5.0)
    stroke_pw = float(_g(last, "stroke_power"))

    # Actuator angles (normalized)
    wl_ang  = float(_g(angles, "wing_left")  / 45.0)
    wr_ang  = float(_g(angles, "wing_right") / 45.0)
    tpitch  = float(_g(angles, "tail_pitch") / 30.0)
    tyaw    = float(_g(angles, "tail_yaw")   / 40.0)
    thr     = float(_g(angles, "throttle"))

    obs = np.array([
        # Terrain context
        t_oh[0], t_oh[1], t_oh[2],
        # CPG oscillator states (8)
        roll_x, roll_y, pitch_x, pitch_y,
        wing_l_x, wing_l_y, wing_r_x, wing_r_y,
        # Wing phases (4)
        np.sin(phase_l), np.cos(phase_l),
        np.sin(phase_r), np.cos(phase_r),
        # Control outputs (6)
        roll_cmd, pitch_cmd, wl_deg, wr_deg, freq_hz, stroke_pw,
        # Actuator state (5)
        wl_ang, wr_ang, tpitch, tyaw, thr,
        # Padding to 32 dims
        0.0, 0.0, 0.0, 0.0,
    ], dtype=np.float32)

    assert len(obs) == 32, f"Obs dim mismatch: {len(obs)}"
    return obs


# ─────────────────────────────────────────────────────────────────────────────
# RL Policy Bridge
# ─────────────────────────────────────────────────────────────────────────────

class RLPolicyBridge:
    """
    Runs the trained RL policy at 5 Hz and translates its outputs into
    CPG amplitude modulations.

    Usage in brain.tick():
        # At 5 Hz gate (every 40 ticks):
        if self._tick_count % 40 == 0:
            rl_cmd = self._rl_bridge.update(self.status(), self.current_terrain)
            self._apply_rl_modulation(rl_cmd)
    """

    def __init__(self, checkpoint_dir: str,
                 inference_hz: float = RL_HZ,
                 wing_amp_gain: float = 0.25,
                 throttle_gain: float = 0.15):
        self._ckpt_dir      = Path(checkpoint_dir)
        self._min_interval  = 1.0 / inference_hz
        self._last_t        = 0.0
        self._wing_amp_gain = wing_amp_gain
        self._throttle_gain = throttle_gain

        # Load policy
        self._policy   = None
        self._norm     = None
        self._bridge_cfg: Optional[dict] = None
        self._loaded   = False
        self._load_policy()

        # State
        self._last_action     = np.zeros(5, dtype=np.float32)
        self._action_history  = deque(maxlen=100)
        self._inference_times = deque(maxlen=50)

    def _load_policy(self) -> None:
        try:
            from rl.ppo.ppo import ActorCriticMLP, RunningNormalizer
            npz_path  = self._ckpt_dir / "policy_final.npz"
            norm_path = self._ckpt_dir / "norm_final.npz"
            bridge_path = self._ckpt_dir / "policy_bridge.yaml"

            if not npz_path.exists():
                print(f"[RLBridge] No policy at {npz_path}. "
                      "Run rl/train_rl.py first.")
                return

            self._policy = ActorCriticMLP.load(str(npz_path))
            if norm_path.exists():
                self._norm = RunningNormalizer.load(str(norm_path), dim=32)
            if bridge_path.exists():
                with open(bridge_path) as f:
                    self._bridge_cfg = yaml.safe_load(f)

            self._loaded = True
            print(f"[RLBridge] Policy loaded: {npz_path.name}  "
                  f"({self._policy.n_params:,} params)")
        except Exception as e:
            print(f"[RLBridge] Load failed: {e}")

    def update(self, brain_status: dict,
               terrain: str) -> np.ndarray:
        """
        Run RL inference and return action vector.

        Rate-limited to RL_HZ. Returns last action between calls.

        Returns:
            action (5,): [wing_l_delta, wing_r_delta,
                           tail_pitch, tail_yaw, throttle]
        """
        if not self._loaded:
            return np.zeros(5, dtype=np.float32)

        now = time.monotonic()
        if now - self._last_t < self._min_interval:
            return self._last_action.copy()

        t0 = time.perf_counter()

        obs = _build_rl_obs(brain_status, terrain)
        if self._norm is not None:
            obs = self._norm.normalize(obs)

        mu, std, val = self._policy.forward(obs)
        # Deterministic at inference (no noise)
        action = mu.astype(np.float32)
        action = np.clip(action, -1.0, 1.0)
        # Throttle: clamp to [0,1]
        action[4] = float(np.clip(action[4], 0.0, 1.0))

        self._last_action = action
        self._last_t      = now
        self._action_history.append(action.copy())
        self._inference_times.append((time.perf_counter() - t0) * 1000)

        return action

    def cpg_modulation(self, action: np.ndarray) -> dict:
        """
        Translate raw RL action into CPG parameter adjustments.

        Returns dict consumed by Brain._apply_rl_modulation().
        """
        return {
            "wing_l_amp_scale": 1.0 + action[0] * self._wing_amp_gain,
            "wing_r_amp_scale": 1.0 + action[1] * self._wing_amp_gain,
            "tail_pitch_override": float(action[2]),
            "tail_yaw_override":   float(action[3]),
            "throttle_override":   float(action[4]),
        }

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def mean_inference_ms(self) -> float:
        return float(np.mean(self._inference_times)) if self._inference_times else 0.0

    def status_dict(self) -> dict:
        return {
            "loaded":           self._loaded,
            "mean_latency_ms":  round(self.mean_inference_ms, 2),
            "last_action":      self._last_action.tolist(),
        }