# ─────────────────────────────────────────────────────────────
# control/config.py
# All tunable constants for the bird brain / control layer.
# ─────────────────────────────────────────────────────────────

# ── Frame dimensions ──────────────────────────────────────────
FRAME_W: int = 640
FRAME_H: int = 480

# ── PD Control gains ─────────────────────────────────────────
Kx: float = 1.0   # roll gain  (left / right)
Ky: float = 1.0   # pitch gain (forward / back)
Kz: float = 0.3   # yaw gain   (optional turning toward target)

# ── Throttle presets ─────────────────────────────────────────
THROTTLE_NORMAL:  float = 0.6   # cruise (track mode)
THROTTLE_SEARCH:  float = 0.3   # slow patrol (search mode)
THROTTLE_SAFE:    float = 0.4   # cautious
THROTTLE_RETREAT: float = 0.8   # NEW: climb hard to escape multi-object zone
                                 # BUG FIX: avoid_and_monitor used THROTTLE_SAFE
                                 # which kept the bird at the same altitude.

# ── Search behaviour ─────────────────────────────────────────
SEARCH_YAW: float = 0.2

# ── Dead-zone thresholds (normalised −1 … +1) ────────────────
DEAD_ZONE_X: float = 0.05
DEAD_ZONE_Y: float = 0.05

# ── Target priority scoring weights ──────────────────────────
PROXIMITY_W: float = 0.3
SIZE_W:      float = 0.2

# ── Detection cadence (every N frames) ───────────────────────
DETECTION_INTERVAL: int = 5
FACE_INTERVAL:      int = 5