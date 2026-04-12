# ─────────────────────────────────────────────────────────────
# control/brain.py
# Bird decision-making layer.
# Converts YOLO detections → control signals (roll/pitch/yaw/throttle).
# ─────────────────────────────────────────────────────────────

from statistics import mean
from control.config import (
    FRAME_W, FRAME_H,
    Kx, Ky, Kz,
    THROTTLE_NORMAL, THROTTLE_SEARCH, THROTTLE_SAFE,
    SEARCH_YAW,
    DEAD_ZONE_X, DEAD_ZONE_Y,
    PROXIMITY_W, SIZE_W,
)

# Frame centre (computed once)
Cx: float = FRAME_W / 2
Cy: float = FRAME_H / 2


# ── Helpers ────────────────────────────────────────────────────

def _priority_score(det: dict) -> float:
    """Score a detection for target selection.
    Higher = better target (confident + close to centre + large).
    """
    x1, y1, x2, y2 = det["bbox"]
    conf = det["confidence"]

    det_cx = (x1 + x2) / 2
    det_cy = (y1 + y2) / 2
    dist = ((det_cx - Cx) ** 2 + (det_cy - Cy) ** 2) ** 0.5
    max_dist = (Cx ** 2 + Cy ** 2) ** 0.5
    proximity = 1.0 - (dist / max_dist)

    area = (x2 - x1) * (y2 - y1)
    size = area / (FRAME_W * FRAME_H)

    return conf + PROXIMITY_W * proximity + SIZE_W * size


# ── Mode handlers ──────────────────────────────────────────────

def search() -> dict:
    """CASE 1 — No detections → rotate slowly to find a target."""
    return {
        "mode"     : "SEARCH",
        "roll"     : 0.0,
        "pitch"    : 0.0,
        "yaw"      : SEARCH_YAW,
        "throttle" : THROTTLE_SEARCH,
        "target"   : None,
    }


def track(det: dict) -> dict:
    """CASE 2 — Single (or priority-selected) object → centre and follow."""
    x1, y1, x2, y2 = det["bbox"]

    Tx = (x1 + x2) / 2
    Ty = (y1 + y2) / 2

    norm_x = (Tx - Cx) / Cx
    norm_y = (Ty - Cy) / Cy

    roll  = Kx * norm_x
    pitch = Ky * norm_y
    yaw   = Kz * norm_x

    # Dead-zone → suppress tiny jitter
    if abs(norm_x) < DEAD_ZONE_X:
        roll = yaw = 0.0
    if abs(norm_y) < DEAD_ZONE_Y:
        pitch = 0.0

    return {
        "mode"    : "TRACK",
        "roll"    : round(roll,  3),
        "pitch"   : round(pitch, 3),
        "yaw"     : round(yaw,   3),
        "throttle": THROTTLE_NORMAL,
        "target"  : det["label"],
        "conf"    : round(det["confidence"], 3),
        "norm_x"  : round(norm_x, 3),
        "norm_y"  : round(norm_y, 3),
    }


def avoid_and_monitor(detections: list) -> dict:
    """CASE 3 — Multiple objects → back away, keep all in view."""
    centers = [
        ((d["bbox"][0] + d["bbox"][2]) / 2,
         (d["bbox"][1] + d["bbox"][3]) / 2)
        for d in detections
    ]

    avg_x = mean(c[0] for c in centers)
    avg_y = mean(c[1] for c in centers)

    norm_x = (avg_x - Cx) / Cx
    norm_y = (avg_y - Cy) / Cy

    # Invert → move AWAY from cluster
    roll  = -Kx * norm_x
    pitch = -Ky * norm_y

    return {
        "mode"       : "MULTI_OBJECT_MODE",
        "roll"       : round(roll,  3),
        "pitch"      : round(pitch, 3),
        "yaw"        : 0.0,
        "throttle"   : THROTTLE_SAFE,
        "num_objects": len(detections),
        "avg_x"      : round(avg_x, 1),
        "avg_y"      : round(avg_y, 1),
    }


# ── Top-level dispatcher ───────────────────────────────────────

def compute_control(detections: list) -> dict:
    """Choose flight mode based on number of detections."""
    n = len(detections)

    if n == 0:
        return search()
    elif n == 1:
        return track(detections[0])
    else:
        # Optional: track best target instead of avoiding
        # target = max(detections, key=_priority_score)
        # return track(target)
        return avoid_and_monitor(detections)


# ── Terminal output ────────────────────────────────────────────

def print_signals(signals: dict) -> None:
    """Pretty-print control signals to terminal."""
    mode = signals["mode"]

    if mode == "SEARCH":
        print(f"[🔍 SEARCH]  yaw={signals['yaw']:+.3f}  "
              f"throttle={signals['throttle']:.2f}")

    elif mode == "TRACK":
        print(f"[🎯 TRACK]   target={signals['target']} ({signals['conf']:.2f})  "
              f"err=({signals['norm_x']:+.3f}, {signals['norm_y']:+.3f})  "
              f"roll={signals['roll']:+.3f}  pitch={signals['pitch']:+.3f}  "
              f"yaw={signals['yaw']:+.3f}  throttle={signals['throttle']:.2f}")

    elif mode == "MULTI_OBJECT_MODE":
        print(f"[⚠️  MULTI]   objects={signals['num_objects']}  "
              f"cluster=({signals['avg_x']:.1f}, {signals['avg_y']:.1f})  "
              f"roll={signals['roll']:+.3f}  pitch={signals['pitch']:+.3f}  "
              f"throttle={signals['throttle']:.2f}")
