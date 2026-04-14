"""
rl/envs/flight_env.py — Terrain-Conditioned Ornithopter RL Environment

Implements the Gymnasium interface without importing gymnasium
(custom loop-compatible step/reset interface).

Terrain reward shaping (Phase 4 key contribution):
  desert:   reward thermal soaring — maximize altitude gain per unit energy
  mountain: reward ridge soaring  — maintain altitude while turning
  forest:   reward agile flight   — reward speed + tight turn radius + low alt

Domain randomization:
  Each episode samples:
    - Mass ±15%
    - Inertia ±20%
    - Aero coefficients ±15%
    - Wind 0–3 m/s random direction
    - Initial condition noise

Episode structure:
  - Max 400 steps (2s at 200Hz)
  - Early termination on crash
  - Curriculum: domain randomization level increases as agent improves

Observation (32-dim): from OrnithopterSim._obs()
Action     (5-dim):   [delta_wl, delta_wr, tail_pitch, tail_yaw, throttle]
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cpg"))
sys.path.insert(0, str(ROOT / "biomimicry"))

from rl.envs.ornithopter_dynamics import (
    OrnithopterSim, OrnithopterParams
)


TERRAINS = ["desert", "mountain", "forest"]

# Max episode steps per terrain (longer for soaring tasks)
MAX_STEPS = {
    "desert":   500,   # long thermal soar
    "mountain": 400,   # ridge circuit
    "forest":   300,   # short agile burst
}


# ─────────────────────────────────────────────────────────────────────────────
# Terrain Reward Functions
# ─────────────────────────────────────────────────────────────────────────────

def _reward_desert(obs: np.ndarray, action: np.ndarray,
                   prev_obs: np.ndarray, crashed: bool,
                   step: int) -> Tuple[float, dict]:
    """
    Desert: thermal soaring reward.
    Goal: maximize altitude gain while minimizing energy expenditure.
    - Reward altitude rate (climbing)
    - Reward low wing amplitude (gliding, not flapping)
    - Penalize high throttle (energy)
    - Penalize large attitude deviations
    - Big penalty on crash
    """
    if crashed:
        return -20.0, {"reason": "crash"}

    alt_rate  = float(obs[25])           # normalized altitude rate
    throttle  = float(action[4])
    wing_amp  = float(np.abs(action[0]) + np.abs(action[1])) / 2.0
    roll      = float(obs[3])            # normalized roll
    pitch     = float(obs[4])            # normalized pitch

    r_altitude    = 3.0  * alt_rate                   # climb reward
    r_energy      = -0.5 * throttle                   # penalize motor use
    r_glide       = -0.3 * wing_amp                   # reward low flapping
    r_stability   = -0.2 * (roll**2 + pitch**2)       # smooth attitude
    r_alive       =  0.1                               # per-step survival

    total = r_altitude + r_energy + r_glide + r_stability + r_alive
    info  = {"r_altitude": r_altitude, "r_energy": r_energy,
             "r_glide": r_glide, "r_stability": r_stability}
    return float(total), info


def _reward_mountain(obs: np.ndarray, action: np.ndarray,
                     prev_obs: np.ndarray, crashed: bool,
                     step: int) -> Tuple[float, dict]:
    """
    Mountain: ridge soaring reward.
    Goal: maintain target altitude while executing turns.
    - Reward altitude maintenance (stay near 10m target)
    - Reward yaw rate (actively turning = using ridge lift)
    - Penalize large altitude deviations
    - Penalize extreme roll (unsafe banking)
    """
    if crashed:
        return -20.0, {"reason": "crash"}

    alt_err    = float(obs[2])          # (z - 10m) / 10m
    yaw_rate   = float(obs[11])         # normalized yaw rate
    roll       = float(obs[3])
    pitch      = float(obs[4])
    airspeed   = float(obs[19])         # normalized airspeed

    r_altitude  = -2.0 * alt_err**2            # altitude hold
    r_turning   =  1.0 * abs(yaw_rate)         # reward active turning
    r_speed     =  0.5 * airspeed              # reward forward speed
    r_stability = -0.3 * (roll**2 + pitch**2)
    r_bank_pen  = -1.0 * max(0, abs(roll) - 0.5)  # penalize > 90° bank
    r_alive     =  0.1

    total = r_altitude + r_turning + r_speed + r_stability + r_bank_pen + r_alive
    info  = {"r_altitude": r_altitude, "r_turning": r_turning,
             "r_speed": r_speed}
    return float(total), info


def _reward_forest(obs: np.ndarray, action: np.ndarray,
                   prev_obs: np.ndarray, crashed: bool,
                   step: int) -> Tuple[float, dict]:
    """
    Forest: agile maneuvering reward.
    Goal: fast flight at low altitude with tight turns.
    - Reward airspeed (fast)
    - Reward high angular rate (agile)
    - Reward low altitude (5m target, but > 2m)
    - Penalize altitude > 8m (too high for forest)
    - Penalize slow flight
    """
    if crashed:
        return -20.0, {"reason": "crash"}

    alt_err_from_5m = (obs[2] * 10.0 + 10.0 - 5.0) / 5.0   # unnormalize, re-center at 5m
    airspeed   = float(obs[19])
    ang_speed  = float(obs[21])   # normalized angular speed
    altitude_z = float(obs[2] * 10.0 + 10.0)  # actual altitude

    r_speed    =  2.0 * airspeed
    r_agility  =  1.5 * ang_speed
    r_altitude = -1.5 * alt_err_from_5m**2
    r_too_high = -2.0 * max(0.0, altitude_z - 8.0)   # penalty above 8m
    r_alive    =  0.1

    total = r_speed + r_agility + r_altitude + r_too_high + r_alive
    info  = {"r_speed": r_speed, "r_agility": r_agility,
             "r_altitude": r_altitude}
    return float(total), info


REWARD_FNS = {
    "desert":   _reward_desert,
    "mountain": _reward_mountain,
    "forest":   _reward_forest,
}


# ─────────────────────────────────────────────────────────────────────────────
# Flight Environment
# ─────────────────────────────────────────────────────────────────────────────

class FlightEnv:
    """
    Terrain-conditioned ornithopter RL environment.

    Interface mirrors gymnasium.Env:
        obs, info = env.reset(terrain="desert")
        obs, reward, done, truncated, info = env.step(action)

    Curriculum:
        env.set_curriculum(level)   # 0.0=easy (no DR) → 1.0=full DR
    """

    OBS_DIM = 32
    ACT_DIM = 5

    # Action bounds
    ACT_LOW  = np.array([-1.0, -1.0, -1.0, -1.0, 0.0], dtype=np.float32)
    ACT_HIGH = np.array([ 1.0,  1.0,  1.0,  1.0, 1.0], dtype=np.float32)

    def __init__(self, terrain: str = "desert",
                 domain_rand_level: float = 0.10,
                 dt: float = 0.005,
                 seed: int = 42):
        assert terrain in TERRAINS, f"Unknown terrain: {terrain}"
        self.terrain     = terrain
        self.dr_level    = domain_rand_level
        self.dt          = dt
        self.rng         = np.random.default_rng(seed)
        self._base_params = OrnithopterParams()
        self._sim         = OrnithopterSim()
        self._step        = 0
        self._max_steps   = MAX_STEPS[terrain]
        self._prev_obs    = np.zeros(self.OBS_DIM, dtype=np.float32)
        self._episode_reward = 0.0
        self._reward_fn   = REWARD_FNS[terrain]
        self._info_history: list = []

    # ── Curriculum ────────────────────────────────────────────────────────

    def set_curriculum(self, level: float) -> None:
        """level ∈ [0,1]: scales domain randomization intensity."""
        self.dr_level = float(np.clip(level, 0.0, 0.30))

    def set_terrain(self, terrain: str) -> None:
        assert terrain in TERRAINS
        self.terrain    = terrain
        self._max_steps = MAX_STEPS[terrain]
        self._reward_fn = REWARD_FNS[terrain]

    # ── Core interface ────────────────────────────────────────────────────

    def reset(self, terrain: Optional[str] = None,
              seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        if terrain:
            self.set_terrain(terrain)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Domain randomization: sample new physical params
        params = (self._base_params.randomize(self.rng, self.dr_level)
                  if self.dr_level > 0 else self._base_params)

        obs = self._sim.reset(params=params)
        self._step           = 0
        self._episode_reward = 0.0
        self._prev_obs       = obs.copy()
        self._info_history   = []

        return obs, {"terrain": self.terrain, "dr_level": self.dr_level}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Returns: (obs, reward, terminated, truncated, info)
        """
        action = np.clip(action, self.ACT_LOW, self.ACT_HIGH).astype(np.float32)
        obs, crashed = self._sim.step(action, dt=self.dt)

        reward, r_info = self._reward_fn(
            obs=obs, action=action,
            prev_obs=self._prev_obs,
            crashed=crashed, step=self._step
        )

        self._step          += 1
        self._episode_reward += reward
        self._prev_obs        = obs.copy()
        self._info_history.append(reward)

        terminated = bool(crashed)
        truncated  = (self._step >= self._max_steps)
        done       = terminated or truncated

        info = {
            "terrain":         self.terrain,
            "step":            self._step,
            "episode_reward":  self._episode_reward,
            "crashed":         crashed,
            **r_info
        }
        return obs, float(reward), terminated, truncated, info

    # ── Utility ───────────────────────────────────────────────────────────

    def sample_action(self) -> np.ndarray:
        """Uniform random action in bounds."""
        return (self.rng.uniform(0, 1, self.ACT_DIM).astype(np.float32)
                * (self.ACT_HIGH - self.ACT_LOW) + self.ACT_LOW)

    def episode_stats(self) -> dict:
        h = self._info_history
        return {
            "total_reward": self._episode_reward,
            "steps":        self._step,
            "mean_reward":  float(np.mean(h)) if h else 0.0,
            "min_reward":   float(np.min(h))  if h else 0.0,
        }