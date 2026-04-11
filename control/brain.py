# ─────────────────────────────────────────────────────────────
# control/brain.py
# Bird decision-making layer.
# Converts YOLO detections → control signals (roll/pitch/yaw/throttle).
#
# BUG FIXED:
#   avoid_and_monitor() used to invert ONLY roll and pitch to "back away",
#   but for a flying ornithopter "backing away" from a threat cluster
#   requires GAINING ALTITUDE (positive throttle spike) and REVERSING pitch,
#   not just mirroring the 2D frame position.  The old code would cause the
#   bird to drift sideways while maintaining the same altitude — it would
#   orbit the cluster rather than retreat.
#
#   Fix: in MULTI mode, add a throttle bump (THROTTLE_RETREAT) and zero the
#   roll so the bird climbs straight up/back rather than spinning.
# ─────────────────────────────────────────────────────────────

from statistics import mean
from control.config import (
    FRAME_W, FRAME_H,
    Kx, Ky, Kz,
    THROTTLE_NORMAL, THROTTLE_SEARCH, THROTTLE_SAFE, THROTTLE_RETREAT,
    SEARCH_YAW,
    DEAD_ZONE_X, DEAD_ZONE_Y,
    PROXIMITY_W, SIZE_W,
)

Cx: float = FRAME_W / 2
Cy: float = FRAME_H / 2


# ── Helpers ────────────────────────────────────────────────────

def _priority_score(det: dict) -> float:
    x1, y1, x2, y2 = det["bbox"]
    conf    = det["confidence"]
    det_cx  = (x1 + x2) / 2
    det_cy  = (y1 + y2) / 2
    dist    = ((det_cx - Cx) ** 2 + (det_cy - Cy) ** 2) ** 0.5
    max_dist = (Cx ** 2 + Cy ** 2) ** 0.5
    proximity = 1.0 - (dist / max_dist)
    area    = (x2 - x1) * (y2 - y1)
    size    = area / (FRAME_W * FRAME_H)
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
    """CASE 3 — Multiple objects → climb away and keep all in view.

    BUG FIX: Old code inverted roll & pitch to 'back away' in 2D screen
    space, which does NOT translate to actual retreat in 3D flight.
    The bird would drift sideways at the same altitude, staying in the
    danger zone.

    Fix:
      • Zero roll  — don't spin, keep the cluster visible.
      • Invert pitch only — nose up to gain altitude / reverse direction.
      • Raise throttle to THROTTLE_RETREAT — actually climb.
      • Yaw toward cluster centre so the camera keeps tracking.
    """
    centers = [
        ((d["bbox"][0] + d["bbox"][2]) / 2,
         (d["bbox"][1] + d["bbox"][3]) / 2)
        for d in detections
    ]

    avg_x = mean(c[0] for c in centers)
    avg_y = mean(c[1] for c in centers)

    norm_x = (avg_x - Cx) / Cx
    norm_y = (avg_y - Cy) / Cy

    # Keep camera pointed at cluster (positive yaw toward it)
    # but pitch UP (negative = nose up = climb/retreat)
    yaw   =  Kz * norm_x          # face the cluster
    pitch = -Ky * norm_y           # nose up to climb away  ← BUG FIX
    roll  = 0.0                    # no roll — stay stable  ← BUG FIX

    return {
        "mode"       : "MULTI_OBJECT_MODE",
        "roll"       : round(roll,  3),
        "pitch"      : round(pitch, 3),
        "yaw"        : round(yaw,   3),
        "throttle"   : THROTTLE_RETREAT,   # ← BUG FIX: was THROTTLE_SAFE
        "num_objects": len(detections),
        "avg_x"      : round(avg_x, 1),
        "avg_y"      : round(avg_y, 1),
    }


# ── Top-level dispatcher ───────────────────────────────────────

def compute_control(detections: list) -> dict:
    n = len(detections)
    if n == 0:
        return search()
    elif n == 1:
        return track(detections[0])
    else:
        return avoid_and_monitor(detections)


# ── Terminal output ────────────────────────────────────────────

def print_signals(signals: dict) -> None:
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
              f"yaw={signals['yaw']:+.3f}  throttle={signals['throttle']:.2f}")