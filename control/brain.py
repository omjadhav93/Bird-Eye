"""
control/brain.py — Ornithopter Flight Brain  (Phase 1 + 2 + 3)

Phase 3 changes:
  - Static P-controller (roll = 0.4*err_x) REMOVED
  - CPGNetwork replaces all roll/pitch attitude control
  - ActuatorLayer replaces direct servo command dicts
  - Wing commands come from CPG (not WingCommandGenerator — removed)
  - One unified tick() call produces all actuator PWM outputs

Control loop (200 Hz):
  1. brain.tick(frame, detections, imu_accel, dt)
       │
       ├─ [5 Hz]  TerrainClassifier.update(frame)
       │               → terrain changed? → swap_dmp_profile()
       │
       ├─ [200 Hz] compute target errors from detections
       │
       ├─ [200 Hz] CPGNetwork.step(dt, err_x, err_y, turbulence)
       │               → roll, pitch, wing_left_deg, wing_right_deg
       │
       └─ [200 Hz] ActuatorLayer.update(cpg_output, yaw_cmd, dt)
                       → {channel: pwm_µs}  → hardware
"""

import sys
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, List

# ── Path setup ────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "terrain_cnn"))
sys.path.insert(0, str(_ROOT / "biomimicry"))
sys.path.insert(0, str(_ROOT / "cpg"))

from control.config import (
    FRAME_W, FRAME_H,
    THROTTLE_SAFE, THROTTLE_CRUISE, THROTTLE_RETREAT,
    SPECIES, DEFAULT_TERRAIN, BIOMIMICRY_DIR,
    WING_CONTROL_HZ,
)


# ─────────────────────────────────────────────────────────────────────────────
# Lazy imports
# ─────────────────────────────────────────────────────────────────────────────

def _import_cpg():
    from cpg.cpg_network import CPGNetwork, FLIGHT_MODES
    return CPGNetwork, FLIGHT_MODES

def _import_actuator():
    from cpg.actuator_layer import ActuatorLayer
    return ActuatorLayer

def _import_terrain_classifier():
    from terrain_cnn.terrain_classifier import TerrainClassifier
    return TerrainClassifier

def _import_pattern_library():
    from biomimicry.pattern_library import load_profile
    return load_profile


# ─────────────────────────────────────────────────────────────────────────────
# Brain
# ─────────────────────────────────────────────────────────────────────────────

class Brain:
    """
    Ornithopter flight brain — Phase 1 + 2 + 3 integrated.

    Single entry point:
        pwm_commands = brain.tick(frame_bgr, detections, imu_accel, dt)

    All subsystems (terrain CNN, DMP profile, CPG, actuator) are managed
    internally. Callers only need to provide sensor inputs and read PWM out.
    """

    def __init__(self):
        # ── Flight state ──────────────────────────────────────────────────
        self.current_terrain = DEFAULT_TERRAIN
        self.current_species = SPECIES
        self.current_mode    = "cruise"
        self.target_locked   = False
        self.yaw_cmd         = 0.0

        # ── Subsystems (all lazy-loaded) ──────────────────────────────────
        self._profile:     Optional[dict]   = None
        self._cpg:         Optional[object] = None
        self._actuator:    Optional[object] = None
        self._terrain_clf: Optional[object] = None

        # ── Load initial profile + build CPG ─────────────────────────────
        self._load_profile_and_build_cpg(SPECIES, DEFAULT_TERRAIN)

        # ── Telemetry ─────────────────────────────────────────────────────
        self._tick_count      = 0
        self._last_cpg_output: Dict = {}
        self._last_pwm:        Dict = {}

    # ─────────────────────────────────────────────────────────────────────
    # Profile + CPG initialization
    # ─────────────────────────────────────────────────────────────────────

    def _load_profile_and_build_cpg(self, species: str,
                                     terrain: str) -> bool:
        try:
            load_profile = _import_pattern_library()
            profiles_dir = Path(BIOMIMICRY_DIR) / "species_profiles"
            profile = load_profile(species, terrain,
                                   profiles_dir=str(profiles_dir))
            self._profile = profile

            CPGNetwork, _ = _import_cpg()
            ActuatorLayer = _import_actuator()

            if self._cpg is None:
                self._cpg      = CPGNetwork(profile)
                self._actuator = ActuatorLayer(profile=profile)
                print(f"[Brain] CPG created: {species}/{terrain}  "
                      f"{self._cpg.flap_freq_hz:.2f} Hz")
            else:
                self._cpg.update_profile(profile)
                self._actuator._apply_profile_limits(profile)

            self._cpg.set_mode(self.current_mode)
            return True

        except FileNotFoundError:
            print(f"[Brain] WARN: No profile for {species}/{terrain}. "
                  "Run biomimicry/run_phase1.py first.")
            return False
        except Exception as e:
            print(f"[Brain] CPG init error: {e}")
            import traceback; traceback.print_exc()
            return False

    # ─────────────────────────────────────────────────────────────────────
    # Terrain management (Phase 2)
    # ─────────────────────────────────────────────────────────────────────

    def swap_dmp_profile(self, terrain: str) -> None:
        if terrain == self.current_terrain:
            return
        print(f"[Brain] Terrain: {self.current_terrain} → {terrain}")
        if self._load_profile_and_build_cpg(self.current_species, terrain):
            self.current_terrain = terrain

    def _ensure_terrain_classifier(self) -> None:
        if self._terrain_clf is not None:
            return
        try:
            TC = _import_terrain_classifier()
            model_dir = _ROOT / "terrain_cnn" / "models"
            self._terrain_clf = TC(model_dir=str(model_dir))
            print(f"[Brain] TerrainCNN loaded ({self._terrain_clf.backend})")
        except Exception as e:
            print(f"[Brain] TerrainCNN unavailable: {e}")
            self._terrain_clf = None

    # ─────────────────────────────────────────────────────────────────────
    # Flight mode
    # ─────────────────────────────────────────────────────────────────────

    def set_mode(self, mode: str) -> None:
        if self._cpg and mode != self.current_mode:
            self._cpg.set_mode(mode)
            self.current_mode = mode

    # ─────────────────────────────────────────────────────────────────────
    # Main tick — 200 Hz
    # ─────────────────────────────────────────────────────────────────────

    def tick(self,
             frame_bgr:  Optional[np.ndarray],
             detections: List,
             imu_accel:  float = 0.0,
             dt:         float = 1.0 / WING_CONTROL_HZ) -> Dict[str, int]:
        """
        Full control cycle at 200 Hz.

        Args:
            frame_bgr:   BGR camera frame for terrain CNN (None = skip)
            detections:  YOLOv8 bbox list [(x1,y1,x2,y2,...), ...]
            imu_accel:   turbulence from IMU (m/s²) → CPG perturbation
            dt:          timestep (s)

        Returns:
            {channel_name: pwm_µs}
        """
        if self._cpg is None or self._actuator is None:
            return {}

        self._tick_count += 1

        # Phase 2: terrain classification at 5 Hz
        if frame_bgr is not None:
            self._ensure_terrain_classifier()
            if self._terrain_clf is not None:
                terrain, _ = self._terrain_clf.update(frame_bgr)
                if self._terrain_clf.terrain_changed:
                    self.swap_dmp_profile(terrain)

        # Target errors from detections
        err_x, err_y = self._compute_target_errors(detections)

        # Mode selection from mission state
        self.set_mode(self._select_mode(detections))

        # Yaw tracking (outside CPG — CPG handles roll/pitch only)
        if self.target_locked:
            self.yaw_cmd = float(np.clip(0.15 * err_x, -1.0, 1.0))

        # Phase 3: CPG step
        cpg_out = self._cpg.step(
            dt=dt,
            target_err_x=err_x,
            target_err_y=err_y,
            turbulence=float(imu_accel) * 0.05,
        )
        self._last_cpg_output = cpg_out

        # Actuator layer → PWM
        pwm = self._actuator.update(cpg_output=cpg_out,
                                     yaw_cmd=self.yaw_cmd,
                                     dt=dt)
        self._last_pwm = pwm
        return pwm

    # ─────────────────────────────────────────────────────────────────────
    # Avoidance
    # ─────────────────────────────────────────────────────────────────────

    def avoid_tick(self,
                   threat_detections: List,
                   dt: float = 1.0 / WING_CONTROL_HZ) -> Dict[str, int]:
        """
        Avoidance maneuver tick — CPG drives escape climb.
        Replaces old avoid_and_monitor().
        """
        if self._cpg is None or self._actuator is None:
            return {}

        self.set_mode("avoidance")

        if not threat_detections:
            return self.tick(None, [], dt=dt)

        cxs     = [(d[0]+d[2])/2 for d in threat_detections]
        err_x   = (float(np.mean(cxs)) - FRAME_W / 2.0) / (FRAME_W / 2.0)
        self.yaw_cmd = float(np.clip(0.3 * err_x, -1.0, 1.0))

        cpg_out = self._cpg.step(dt=dt,
                                  target_err_x=err_x * 0.2,
                                  target_err_y=-0.9,      # max climb
                                  turbulence=0.0)
        self._last_cpg_output = cpg_out
        pwm = self._actuator.update(cpg_output=cpg_out,
                                     yaw_cmd=self.yaw_cmd,
                                     dt=dt)
        self._last_pwm = pwm
        return pwm

    # ─────────────────────────────────────────────────────────────────────
    # Failsafe
    # ─────────────────────────────────────────────────────────────────────

    def failsafe_pwm(self) -> Dict[str, int]:
        if self._actuator:
            return self._actuator.failsafe()
        return {}

    # ─────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────

    def _compute_target_errors(self,
                               detections: List) -> Tuple[float, float]:
        if not detections:
            self.target_locked = False
            return 0.0, 0.0
        best  = max(detections, key=lambda d: (d[2]-d[0]) * (d[3]-d[1]))
        x1, y1, x2, y2 = best[:4]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        self.target_locked = True
        return (float((cx - FRAME_W/2.0) / (FRAME_W/2.0)),
                float((cy - FRAME_H/2.0) / (FRAME_H/2.0)))

    def _select_mode(self, detections: List) -> str:
        if not detections:
            return "soar"
        best = max(detections, key=lambda d: (d[2]-d[0]) * (d[3]-d[1]))
        area_frac = ((best[2]-best[0]) * (best[3]-best[1])
                     / (FRAME_W * FRAME_H))
        return "burst" if area_frac > 0.25 else "cruise"

    # ─────────────────────────────────────────────────────────────────────
    # Telemetry
    # ─────────────────────────────────────────────────────────────────────

    def status(self) -> dict:
        s = {
            "tick":          self._tick_count,
            "species":       self.current_species,
            "terrain":       self.current_terrain,
            "mode":          self.current_mode,
            "target_locked": self.target_locked,
            "yaw_cmd":       round(self.yaw_cmd, 4),
        }
        if self._cpg:
            s["cpg"] = self._cpg.state_dict()
        if self._actuator:
            s["actuator"] = self._actuator.status_dict()
        if self._terrain_clf:
            s["terrain_cnn"] = self._terrain_clf.status_dict()
        return s

    # Backward compat
    def terrain_status(self) -> dict:
        return self.status()