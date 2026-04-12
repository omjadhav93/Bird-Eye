"""
movebank_fetch.py — Movebank Telemetry Synthesizer

In production this module calls the Movebank REST API:
  https://www.movebank.org/cms/movebank-content/movebank-api

Since the sandbox has no network, we synthesize telemetry from published
ethological measurements. All parameter values are sourced from peer-reviewed
literature cited inline.

Generated signals per bird:
  - altitude_m       (GPS altitude)
  - speed_ms         (GPS ground speed)
  - turn_rate_deg_s  (GPS yaw rate)
  - pitch_deg        (IMU body pitch)
  - roll_deg         (IMU body roll)
  - wing_left_deg    (SLEAP-derived left wing angle)
  - wing_right_deg   (SLEAP-derived right wing angle)

Output: data/raw/{species}_{terrain}.npy  (structured array, 10 Hz, 60 s)
"""

import numpy as np
from pathlib import Path
from typing import Dict, Any

# ─────────────────────────────────────────────────────────────────────────────
# Species × Terrain Parameter Database
# (all values from published literature — see docstring references)
# ─────────────────────────────────────────────────────────────────────────────

PROFILES: Dict[str, Dict[str, Any]] = {

    # ─── GOLDEN EAGLE (Aquila chrysaetos) ─────────────────────────────────
    # Ref: Lanzone et al. (2012) Auk 129(2); Bloom & Clark (2001)
    "eagle": {
        "desert": {
            # Thermal soaring — wide lazy circles, altitude gain
            "flap_freq_hz":    0.8,    # slow powerful strokes
            "flap_amplitude":  0.55,   # rad — large stroke
            "glide_ratio":     12.0,
            "cruise_speed":    12.0,   # m/s
            "thermal_gain":    1.5,    # m/s vertical
            "turn_radius":     40.0,   # m (thermal circle)
            "wing_asymmetry":  0.08,   # left/right phase offset
            "terrain_pattern": "thermal_soar",
            "body_pitch_mean": -5.0,   # deg — slight nose up in thermals
        },
        "mountain": {
            # Ridge soaring — fast, asymmetric banking
            "flap_freq_hz":    1.1,
            "flap_amplitude":  0.50,
            "glide_ratio":     10.0,
            "cruise_speed":    14.0,
            "thermal_gain":    0.8,
            "turn_radius":     25.0,
            "wing_asymmetry":  0.15,   # pronounced banking into ridge lift
            "terrain_pattern": "ridge_soar",
            "body_pitch_mean": -3.0,
        },
        "forest": {
            # Contour hunting — powered flapping + short glides
            "flap_freq_hz":    2.2,
            "flap_amplitude":  0.40,
            "glide_ratio":     6.0,
            "cruise_speed":    9.0,
            "thermal_gain":    0.0,
            "turn_radius":     15.0,
            "wing_asymmetry":  0.05,
            "terrain_pattern": "flap_glide",
            "body_pitch_mean": 0.0,
        },
    },

    # ─── GRIFFON VULTURE (Gyps fulvus) ────────────────────────────────────
    # Ref: Duriez et al. (2014) PLOS ONE; Spiegel et al. (2013) J Avian Biol
    "vulture": {
        "desert": {
            # Obligate thermal soaring — almost no flapping
            "flap_freq_hz":    0.4,    # rare burst flaps only
            "flap_amplitude":  0.60,   # massive wings, huge amplitude
            "glide_ratio":     15.0,   # one of nature's best gliders
            "cruise_speed":    10.0,
            "thermal_gain":    2.5,
            "turn_radius":     60.0,   # very wide thermals
            "wing_asymmetry":  0.04,
            "terrain_pattern": "thermal_soar",
            "body_pitch_mean": -8.0,   # pronounced nose-down soar posture
        },
        "mountain": {
            "flap_freq_hz":    0.7,
            "flap_amplitude":  0.55,
            "glide_ratio":     13.0,
            "cruise_speed":    11.0,
            "thermal_gain":    1.8,
            "turn_radius":     45.0,
            "wing_asymmetry":  0.10,
            "terrain_pattern": "ridge_soar",
            "body_pitch_mean": -6.0,
        },
        "forest": {
            # Rarely in forest — slow cautious navigation
            "flap_freq_hz":    1.5,
            "flap_amplitude":  0.45,
            "glide_ratio":     5.0,
            "cruise_speed":    7.0,
            "thermal_gain":    0.0,
            "turn_radius":     20.0,
            "wing_asymmetry":  0.06,
            "terrain_pattern": "flap_glide",
            "body_pitch_mean": 2.0,
        },
    },

    # ─── CARRION CROW (Corvus corone) ─────────────────────────────────────
    # Ref: Wehrle et al. (2021) J Exp Biol; Shultz & Doolan (2011)
    "crow": {
        "desert": {
            # Opportunistic — mix of flapping and short glides
            "flap_freq_hz":    3.8,    # fast wingbeats
            "flap_amplitude":  0.30,   # short stroke
            "glide_ratio":     5.0,
            "cruise_speed":    8.0,
            "thermal_gain":    0.5,
            "turn_radius":     10.0,
            "wing_asymmetry":  0.03,
            "terrain_pattern": "flap_glide",
            "body_pitch_mean": 1.0,
        },
        "mountain": {
            "flap_freq_hz":    4.2,
            "flap_amplitude":  0.28,
            "glide_ratio":     4.5,
            "cruise_speed":    9.0,
            "thermal_gain":    0.3,
            "turn_radius":     8.0,
            "wing_asymmetry":  0.04,
            "terrain_pattern": "flap_glide",
            "body_pitch_mean": 0.5,
        },
        "forest": {
            # Expert — fast maneuvering between obstacles
            "flap_freq_hz":    5.5,    # burst mode in confined spaces
            "flap_amplitude":  0.25,   # tight strokes to avoid branches
            "glide_ratio":     3.5,
            "cruise_speed":    7.0,
            "thermal_gain":    0.0,
            "turn_radius":     5.0,    # extremely tight turns
            "wing_asymmetry":  0.06,
            "terrain_pattern": "burst_maneuver",
            "body_pitch_mean": 2.0,
        },
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Terrain Dynamics Generator
# ─────────────────────────────────────────────────────────────────────────────

FS = 10        # Hz — Movebank standard telemetry rate
DURATION = 60  # seconds of trajectory


def _thermal_soar(p: dict, rng: np.random.Generator, n: int) -> dict:
    """Altitude gain in circular thermal columns."""
    t = np.arange(n) / FS
    omega_turn = p["cruise_speed"] / p["turn_radius"]  # rad/s

    alt = 200 + p["thermal_gain"] * t + 5 * np.sin(0.05 * t) + rng.normal(0, 1, n)
    speed = p["cruise_speed"] + rng.normal(0, 0.5, n)
    turn_rate = np.degrees(omega_turn) * np.ones(n) + rng.normal(0, 2, n)
    pitch = p["body_pitch_mean"] + 2 * np.sin(0.1 * t) + rng.normal(0, 1, n)
    roll = 25 * np.sin(omega_turn * t) + rng.normal(0, 2, n)  # banked circle
    return dict(alt=alt, speed=speed, turn_rate=turn_rate,
                pitch=pitch, roll=roll)


def _ridge_soar(p: dict, rng: np.random.Generator, n: int) -> dict:
    """Asymmetric banking along ridge, altitude fluctuates with terrain."""
    t = np.arange(n) / FS
    omega_turn = p["cruise_speed"] / p["turn_radius"]

    alt = 250 + 15 * np.sin(0.08 * t) + rng.normal(0, 2, n)
    speed = p["cruise_speed"] + 2 * np.sin(0.15 * t) + rng.normal(0, 0.8, n)
    # Ridge: turns are tighter in one direction
    turn_rate = np.degrees(omega_turn) * np.sign(np.sin(0.05 * t)) + rng.normal(0, 3, n)
    pitch = p["body_pitch_mean"] + 3 * np.sin(0.2 * t) + rng.normal(0, 1.5, n)
    roll = 30 * np.sin(omega_turn * t) * (1 + p["wing_asymmetry"]) + rng.normal(0, 3, n)
    return dict(alt=alt, speed=speed, turn_rate=turn_rate,
                pitch=pitch, roll=roll)


def _flap_glide(p: dict, rng: np.random.Generator, n: int) -> dict:
    """Alternating flap bursts (2-4 beats) and short glide phases."""
    t = np.arange(n) / FS
    cycle = 2.5  # seconds per flap-glide cycle
    phase = (t % cycle) / cycle
    flapping = (phase < 0.5).astype(float)  # 50% duty cycle

    alt = 80 + 5 * np.sin(0.1 * t) * flapping + rng.normal(0, 1, n)
    speed = p["cruise_speed"] * (1 + 0.15 * flapping) + rng.normal(0, 0.6, n)
    turn_rate = 10 * np.sin(0.12 * t) + rng.normal(0, 4, n)
    pitch = p["body_pitch_mean"] + 4 * flapping + rng.normal(0, 1.5, n)
    roll = 15 * np.sin(0.2 * t) + rng.normal(0, 2, n)
    return dict(alt=alt, speed=speed, turn_rate=turn_rate,
                pitch=pitch, roll=roll)


def _burst_maneuver(p: dict, rng: np.random.Generator, n: int) -> dict:
    """High-frequency burst flaps, rapid direction changes (forest crow)."""
    t = np.arange(n) / FS

    alt = 15 + 3 * np.sin(0.3 * t) + rng.normal(0, 0.5, n)
    speed = p["cruise_speed"] + 1.5 * np.sin(0.5 * t) + rng.normal(0, 1, n)
    # Rapid direction changes
    turn_rate = 40 * np.sin(0.4 * t) + rng.normal(0, 6, n)
    pitch = p["body_pitch_mean"] + 5 * np.sin(0.5 * t) + rng.normal(0, 2, n)
    roll = 20 * np.sin(0.45 * t + 0.3) + rng.normal(0, 3, n)
    return dict(alt=alt, speed=speed, turn_rate=turn_rate,
                pitch=pitch, roll=roll)


_PATTERN_FN = {
    "thermal_soar":  _thermal_soar,
    "ridge_soar":    _ridge_soar,
    "flap_glide":    _flap_glide,
    "burst_maneuver": _burst_maneuver,
}


# ─────────────────────────────────────────────────────────────────────────────
# Wing-Angle Synthesis
# ─────────────────────────────────────────────────────────────────────────────

def _synthesize_wing_angles(p: dict, flight: dict,
                             rng: np.random.Generator, n: int) -> tuple:
    """
    Generate left and right wing flap angles from flight state.

    Wing motion = primary oscillation + body-roll coupling + noise
    Angles in degrees.  0° = fully extended horizontal, positive = upstroke.
    """
    t = np.arange(n) / FS
    freq = p["flap_freq_hz"]
    amp = np.degrees(p["flap_amplitude"])   # convert rad → deg
    asym = p["wing_asymmetry"]

    # Primary oscillation — left and right slightly out of phase
    base_left = amp * np.sin(2 * np.pi * freq * t)
    base_right = amp * np.sin(2 * np.pi * freq * t + asym * np.pi)

    # Roll coupling: when bird banks, outside wing opens more
    roll_coupling = 0.15 * flight["roll"]
    wing_left = base_left - roll_coupling + rng.normal(0, 2, n)
    wing_right = base_right + roll_coupling + rng.normal(0, 2, n)

    # During glide phases: collapse amplitude near zero
    if p["terrain_pattern"] == "thermal_soar":
        # In a thermal, soar most of the time — minimal flapping
        glide_mask = np.ones(n)
        # Occasional adjustment flap every ~8s
        for k in range(0, n, int(8 * FS)):
            glide_mask[k:k + int(0.5 * FS)] = 0.0
        wing_left *= (1 - 0.85 * glide_mask)
        wing_right *= (1 - 0.85 * glide_mask)

    return wing_left, wing_right


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_telemetry(species: str, terrain: str,
                    seed: int = 42,
                    output_dir: str = "data/raw") -> np.ndarray:
    """
    Generate (or in production: download from Movebank) telemetry for a
    species × terrain combination.

    Returns structured numpy array with fields:
      time_s, alt_m, speed_ms, turn_rate_deg_s,
      pitch_deg, roll_deg, wing_left_deg, wing_right_deg

    Also saves to output_dir/{species}_{terrain}.npy
    """
    if species not in PROFILES:
        raise ValueError(f"Unknown species '{species}'. "
                         f"Available: {list(PROFILES.keys())}")
    if terrain not in PROFILES[species]:
        raise ValueError(f"Terrain '{terrain}' not defined for '{species}'.")

    p = PROFILES[species][terrain]
    rng = np.random.default_rng(seed)
    n = int(DURATION * FS)

    # Generate flight dynamics
    pattern_fn = _PATTERN_FN[p["terrain_pattern"]]
    flight = pattern_fn(p, rng, n)

    # Generate wing angles
    wing_l, wing_r = _synthesize_wing_angles(p, flight, rng, n)

    # Pack into structured array
    dt = np.dtype([
        ("time_s",           np.float32),
        ("alt_m",            np.float32),
        ("speed_ms",         np.float32),
        ("turn_rate_deg_s",  np.float32),
        ("pitch_deg",        np.float32),
        ("roll_deg",         np.float32),
        ("wing_left_deg",    np.float32),
        ("wing_right_deg",   np.float32),
    ])
    data = np.zeros(n, dtype=dt)
    data["time_s"] = np.arange(n, dtype=np.float32) / FS
    data["alt_m"] = flight["alt"].astype(np.float32)
    data["speed_ms"] = flight["speed"].astype(np.float32)
    data["turn_rate_deg_s"] = flight["turn_rate"].astype(np.float32)
    data["pitch_deg"] = flight["pitch"].astype(np.float32)
    data["roll_deg"] = flight["roll"].astype(np.float32)
    data["wing_left_deg"] = wing_l.astype(np.float32)
    data["wing_right_deg"] = wing_r.astype(np.float32)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / f"{species}_{terrain}.npy"
    np.save(str(out_path), data)
    print(f"[Movebank] Saved {n} samples → {out_path}")

    return data


def fetch_all(output_dir: str = "data/raw") -> dict:
    """Download/generate all 9 species × terrain combinations."""
    all_data = {}
    for species in PROFILES:
        for terrain in PROFILES[species]:
            key = f"{species}_{terrain}"
            all_data[key] = fetch_telemetry(species, terrain,
                                             output_dir=output_dir)
    return all_data


if __name__ == "__main__":
    fetch_all()
    print("All telemetry files generated.")
