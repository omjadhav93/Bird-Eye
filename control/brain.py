"""
control/brain.py — Ornithopter Flight Brain  (Phase 1 + Phase 2 integrated)

Phase 1 additions: DMP-driven wing-beat generation per species/terrain
Phase 2 additions: Real-time terrain classification → automatic profile swap

Integration summary:
  camera frame → TerrainClassifier (5 Hz) → terrain label
  terrain label → pattern_library.load_profile() → RhythmicDMP + HopfOscillator
  DMP.rollout(dt) → left/right wing servo commands at 200 Hz
  existing brain logic (target tracking, avoidance) unchanged

New public methods:
  brain.swap_dmp_profile(terrain)   — called automatically on terrain change
  brain.get_wing_commands(dt)       — returns (left_angle_deg, right_angle_deg)
  brain.terrain_status()            — dict for telemetry/logging
"""

import sys
import os
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict

# ── Path setup so brain.py can import sibling packages ───────────────────────
_ROOT = Path(__file__).resolve().parent.parent   # Bird-Eye/
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "terrain_cnn"))
sys.path.insert(0, str(_ROOT / "biomimicry"))

from control.config import (
    FRAME_W, FRAME_H,
    THROTTLE_SAFE, THROTTLE_CRUISE, THROTTLE_RETREAT,
    SPECIES, DEFAULT_TERRAIN,
    BIOMIMICRY_DIR,
)


# ─────────────────────────────────────────────────────────────────────────────
# Lazy imports — only load heavy modules when needed
# ─────────────────────────────────────────────────────────────────────────────

def _import_terrain_classifier():
    from terrain_cnn.terrain_classifier import TerrainClassifier
    return TerrainClassifier


def _import_pattern_library():
    from biomimicry.pattern_library import load_profile
    from biomimicry.dmp import RhythmicDMP, HopfOscillator
    return load_profile, RhythmicDMP, HopfOscillator


# ─────────────────────────────────────────────────────────────────────────────
# Wing Command Generator
# ─────────────────────────────────────────────────────────────────────────────

class WingCommandGenerator:
    """
    Wraps a loaded DMP profile and generates per-timestep wing angle commands.

    At 200 Hz control rate:
      - RhythmicDMP provides the wing-beat shape
      - HopfOscillator entrains to actual wing-beat frequency
      - Amplitude is modulated by flight mode (cruise / soar / burst)
    """

    MODES = {
        "cruise":  {"amp_scale": 1.0, "freq_scale": 1.0},
        "soar":    {"amp_scale": 0.15, "freq_scale": 0.5},   # near-glide
        "burst":   {"amp_scale": 1.5, "freq_scale": 1.8},    # escape sprint
        "landing": {"amp_scale": 0.6, "freq_scale": 0.7},
    }

    def __init__(self, profile: dict):
        self._profile   = profile
        self._rdmp_l    = profile["_rdmp_left"]
        self._rdmp_r    = profile["_rdmp_right"]
        self._hopf      = profile["_hopf"]
        self._period    = float(1.0 / profile["flap_freq_hz"])
        self._asym      = float(profile["wing_asymmetry"])
        self._mode      = "cruise"
        self._phase     = 0.0            # current phase in [0, 2π]
        self._omega     = self._hopf.omega

    def set_mode(self, mode: str) -> None:
        assert mode in self.MODES, f"Unknown mode '{mode}'"
        self._mode = mode

    def step(self, dt: float) -> Tuple[float, float]:
        """
        Advance phase by dt, return (left_wing_deg, right_wing_deg).
        Called at 200 Hz from the control loop.
        """
        params = self.MODES[self._mode]
        amp_s  = params["amp_scale"]
        freq_s = params["freq_scale"]

        omega = self._omega * freq_s
        self._phase = (self._phase + omega * dt) % (2 * np.pi)

        # Left wing
        amp_l   = self._rdmp_l.amplitude * amp_s
        left_deg = amp_l * np.cos(self._phase) + self._rdmp_l.offset

        # Right wing: phase-shifted by species asymmetry
        phase_r  = (self._phase + self._asym * 2 * np.pi) % (2 * np.pi)
        amp_r    = self._rdmp_r.amplitude * amp_s
        right_deg = amp_r * np.cos(phase_r) + self._rdmp_r.offset

        return float(left_deg), float(right_deg)

    @property
    def current_mode(self) -> str:
        return self._mode

    @property
    def flap_freq_hz(self) -> float:
        return self._profile["flap_freq_hz"]


# ─────────────────────────────────────────────────────────────────────────────
# Brain
# ─────────────────────────────────────────────────────────────────────────────

class Brain:
    """
    Main ornithopter flight brain.

    Integrates:
      - Target tracking via YOLOv8 detections (existing logic)
      - Terrain classification (Phase 2)
      - Bio-mimetic wing-beat generation (Phase 1)
      - Obstacle avoidance (existing)
    """

    def __init__(self):
        # ── Existing state ────────────────────────────────────────────────
        self.throttle      = THROTTLE_SAFE
        self.roll          = 0.0
        self.pitch         = 0.0
        self.yaw           = 0.0
        self.target_locked = False
        self.target_box    = None

        # ── Terrain & DMP state ───────────────────────────────────────────
        self.current_terrain    = DEFAULT_TERRAIN
        self.current_species    = SPECIES
        self._wing_gen: Optional[WingCommandGenerator] = None
        self._terrain_clf       = None     # lazy-loaded on first frame

        # ── Load initial DMP profile ──────────────────────────────────────
        self._load_dmp_profile(SPECIES, DEFAULT_TERRAIN)

        # ── Telemetry ─────────────────────────────────────────────────────
        self._terrain_log       = []
        self._wing_log          = []

    # ── DMP Profile Management ────────────────────────────────────────────

    def _load_dmp_profile(self, species: str, terrain: str) -> bool:
        """Load DMP profile for given species × terrain. Returns True on success."""
        try:
            load_profile, RhythmicDMP, HopfOscillator = _import_pattern_library()
            profiles_dir = Path(BIOMIMICRY_DIR) / "species_profiles"
            profile = load_profile(species, terrain,
                                   profiles_dir=str(profiles_dir))
            self._wing_gen = WingCommandGenerator(profile)
            print(f"[Brain] DMP profile loaded: {species}/{terrain}  "
                  f"({profile['flap_freq_hz']:.2f} Hz)")
            return True
        except FileNotFoundError:
            print(f"[Brain] WARN: No DMP profile for {species}/{terrain}. "
                  f"Run biomimicry/run_phase1.py first.")
            self._wing_gen = None
            return False
        except Exception as e:
            print(f"[Brain] DMP load error: {e}")
            self._wing_gen = None
            return False

    def swap_dmp_profile(self, terrain: str) -> None:
        """
        Called by terrain classifier when terrain changes.
        Swaps the active DMP profile without interrupting flight.
        """
        if terrain == self.current_terrain:
            return
        print(f"[Brain] Terrain change: {self.current_terrain} → {terrain}")
        prev_mode = (self._wing_gen.current_mode
                     if self._wing_gen else "cruise")
        success = self._load_dmp_profile(self.current_species, terrain)
        if success:
            self.current_terrain = terrain
            # Restore flight mode across profile swap
            if self._wing_gen:
                self._wing_gen.set_mode(prev_mode)

    # ── Terrain Classifier Integration ────────────────────────────────────

    def _ensure_terrain_classifier(self) -> None:
        """Lazy-load terrain classifier on first camera frame."""
        if self._terrain_clf is not None:
            return
        try:
            TC = _import_terrain_classifier()
            model_dir = Path(_ROOT) / "terrain_cnn" / "models"
            self._terrain_clf = TC(model_dir=str(model_dir))
            print(f"[Brain] TerrainCNN loaded ({self._terrain_clf.backend})")
        except Exception as e:
            print(f"[Brain] TerrainCNN unavailable: {e}")
            self._terrain_clf = None

    def update_terrain(self, frame_bgr: np.ndarray) -> Tuple[str, float]:
        """
        Run terrain classification on a camera frame.
        Automatically swaps DMP profile if terrain changes.

        Args:
            frame_bgr: current camera frame

        Returns:
            (terrain_name, confidence)
        """
        self._ensure_terrain_classifier()
        if self._terrain_clf is None:
            return self.current_terrain, 0.0

        terrain, conf = self._terrain_clf.update(frame_bgr)
        if self._terrain_clf.terrain_changed:
            self.swap_dmp_profile(terrain)

        self._terrain_log.append({
            "terrain": terrain,
            "conf":    conf,
        })

        return terrain, conf

    # ── Wing Command Generation ───────────────────────────────────────────

    def get_wing_commands(self, dt: float) -> Tuple[float, float]:
        """
        Get left/right wing angle commands for current timestep.
        Returns (0.0, 0.0) if no DMP profile is loaded.

        Call at 200 Hz from the servo control loop.
        """
        if self._wing_gen is None:
            return 0.0, 0.0
        left, right = self._wing_gen.step(dt)
        self._wing_log.append((left, right))
        return left, right

    def set_flight_mode(self, mode: str) -> None:
        """Set wing-beat mode: 'cruise', 'soar', 'burst', 'landing'."""
        if self._wing_gen:
            self._wing_gen.set_mode(mode)
            print(f"[Brain] Flight mode → {mode}")

    # ── Existing Control Logic (unchanged) ───────────────────────────────

    def process_detections(self, detections: list,
                           frame_w: int = FRAME_W,
                           frame_h: int = FRAME_H) -> dict:
        """
        Process YOLOv8 detections → roll/pitch/yaw/throttle commands.
        (Existing logic — Phase 1/2 do not modify this path.)

        Returns dict of control commands.
        """
        if not detections:
            self.target_locked = False
            return self._hover_commands()

        # Find largest detection (closest target)
        best = max(detections, key=lambda d: (d[2]-d[0]) * (d[3]-d[1]))
        x1, y1, x2, y2 = best[:4]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        self.target_box    = best
        self.target_locked = True

        # Error from frame center (normalized -1 to 1)
        err_x = (cx - frame_w / 2) / (frame_w / 2)
        err_y = (cy - frame_h / 2) / (frame_h / 2)

        # Proportional control
        self.roll  = float(np.clip( 0.4 * err_x, -1, 1))
        self.pitch = float(np.clip(-0.3 * err_y, -1, 1))
        self.throttle = THROTTLE_CRUISE

        return {
            "roll":     self.roll,
            "pitch":    self.pitch,
            "yaw":      self.yaw,
            "throttle": self.throttle,
        }

    def avoid_and_monitor(self, threat_detections: list) -> dict:
        """
        Multi-object avoidance — climb away, keep camera on cluster.
        (Fixed version from Phase 0 bug fixes.)
        """
        if not threat_detections:
            return self._hover_commands()

        # Centroid of all threats
        cxs = [(d[0]+d[2])/2 for d in threat_detections]
        cys = [(d[1]+d[3])/2 for d in threat_detections]
        mean_cx = float(np.mean(cxs))

        err_x = (mean_cx - FRAME_W / 2) / (FRAME_W / 2)
        self.yaw    = float(np.clip(0.3 * err_x, -1, 1))  # keep camera on cluster
        self.roll   = 0.0                                   # no lateral drift
        self.pitch  = -0.6                                  # nose up → climb
        self.throttle = THROTTLE_RETREAT                    # full power away
        self.set_flight_mode("burst")

        return {
            "roll": self.roll, "pitch": self.pitch,
            "yaw": self.yaw,   "throttle": self.throttle,
        }

    def _hover_commands(self) -> dict:
        self.throttle = THROTTLE_SAFE
        self.roll = self.pitch = 0.0
        self.set_flight_mode("soar")
        return {"roll": 0.0, "pitch": 0.0,
                "yaw": self.yaw, "throttle": self.throttle}

    # ── Telemetry ─────────────────────────────────────────────────────────

    def terrain_status(self) -> dict:
        """Return current terrain + DMP status for logging."""
        status = {
            "terrain":  self.current_terrain,
            "species":  self.current_species,
            "dmp_loaded": self._wing_gen is not None,
        }
        if self._wing_gen:
            status["flap_freq_hz"] = self._wing_gen.flap_freq_hz
            status["flight_mode"]  = self._wing_gen.current_mode
        if self._terrain_clf:
            status.update(self._terrain_clf.status_dict())
        return status