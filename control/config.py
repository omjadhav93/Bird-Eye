# ─────────────────────────────────────────────────────────────
# control/config.py
# All tunable constants for the bird brain / control layer.
# Change values here — no need to touch any logic files.
# ─────────────────────────────────────────────────────────────

# ── Frame dimensions ──────────────────────────────────────────
FRAME_W: int = 640
FRAME_H: int = 480

# ── PD Control gains ─────────────────────────────────────────
Kx: float = 1.0   # roll gain  (left / right)
Ky: float = 1.0   # pitch gain (forward / back)
Kz: float = 0.3   # yaw gain   (optional turning toward target)

# ── Throttle presets ─────────────────────────────────────────
THROTTLE_NORMAL: float = 0.6   # cruise (track mode)
THROTTLE_SEARCH: float = 0.3   # slow patrol (search mode)
THROTTLE_SAFE:   float = 0.4   # cautious (multi-object mode)

# ── Search behaviour ─────────────────────────────────────────
SEARCH_YAW: float = 0.2   # constant yaw rate during search

# ── Dead-zone thresholds (normalised −1 … +1) ────────────────
DEAD_ZONE_X: float = 0.05   # below this → roll = yaw = 0
DEAD_ZONE_Y: float = 0.05   # below this → pitch = 0

# ── Target priority scoring weights ──────────────────────────
PROXIMITY_W: float = 0.3   # weight for distance-to-centre
SIZE_W:      float = 0.2   # weight for bounding-box area

# ── Detection / face-auth cadence (every N frames) ───────────
DETECTION_INTERVAL: int = 5
FACE_INTERVAL:      int = 5
