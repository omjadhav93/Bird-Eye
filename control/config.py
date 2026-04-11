"""
control/config.py — Bird-Eye Ornithopter Configuration

Phase 0: Core camera/stream/flight constants
Phase 1: Bio-mimicry species + DMP directory
Phase 2: Terrain CNN model directory + inference params
"""

from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ROOT_DIR      = Path(__file__).resolve().parent.parent   # Bird-Eye/
BIOMIMICRY_DIR = str(ROOT_DIR / "biomimicry")
TERRAIN_CNN_DIR = str(ROOT_DIR / "terrain_cnn")

# ─────────────────────────────────────────────────────────────────────────────
# Camera / Stream
# ─────────────────────────────────────────────────────────────────────────────

FRAME_W = 640
FRAME_H = 480
FPS     = 30

# ─────────────────────────────────────────────────────────────────────────────
# Flight Control
# ─────────────────────────────────────────────────────────────────────────────

THROTTLE_SAFE    = 0.5    # hover
THROTTLE_CRUISE  = 0.65   # active tracking
THROTTLE_RETREAT = 0.8    # avoidance climb

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Bio-mimicry
# ─────────────────────────────────────────────────────────────────────────────

SPECIES         = "eagle"    # change per-device before deployment
                              # options: "eagle", "vulture", "crow"
DEFAULT_TERRAIN = "desert"   # fallback before CNN classifies first frame
WING_CONTROL_HZ = 200        # servo update rate (Hz)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Terrain CNN
# ─────────────────────────────────────────────────────────────────────────────

TERRAIN_CNN_MODEL_DIR   = str(ROOT_DIR / "terrain_cnn" / "models")
TERRAIN_INFERENCE_HZ    = 5       # how often to classify (Hz)
TERRAIN_CONF_THRESHOLD  = 0.65    # below this confidence, keep current terrain
TERRAIN_SMOOTHING_FRAMES = 5      # temporal averaging window