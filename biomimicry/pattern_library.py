"""
pattern_library.py — Species Pattern Library Builder

Fits DiscreteDMP + RhythmicDMP to SLEAP-processed wing-beat cycles,
and writes a complete YAML profile per species × terrain.

YAML profile schema:
  species: str
  terrain: str
  flap_freq_hz: float
  glide_ratio: float
  cruise_speed_ms: float
  wing_asymmetry: float
  dmp_cruise_left: dict     # RhythmicDMP weights
  dmp_cruise_right: dict
  dmp_flap_burst_left: dict  # DiscreteDMP weights
  dmp_flap_burst_right: dict
  hopf: dict                 # HopfOscillator params
  stats: dict                # cycle statistics for validation
"""

import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Any

from dmp import DiscreteDMP, RhythmicDMP, HopfOscillator
from movebank_fetch import PROFILES


SPECIES_LIST = ["eagle", "vulture", "crow"]
TERRAIN_LIST = ["desert", "mountain", "forest"]


# ─────────────────────────────────────────────────────────────────────────────
# DMP Fitting
# ─────────────────────────────────────────────────────────────────────────────

def fit_rhythmic(mean_cycle: np.ndarray, period_s: float,
                 n_bfs: int = 25) -> RhythmicDMP:
    """
    Fit a RhythmicDMP to the mean wing-beat cycle.
    The mean cycle is one period repeated 3× for robust fitting.
    """
    # Replicate 3 cycles for the fitter
    demo = np.tile(mean_cycle, 3)
    dt = period_s / len(mean_cycle)

    rdmp = RhythmicDMP(n_bfs=n_bfs)
    rdmp.fit(demo, dt)
    return rdmp


def fit_discrete(mean_cycle: np.ndarray, period_s: float,
                 n_bfs: int = 20) -> DiscreteDMP:
    """
    Fit a DiscreteDMP to one full cycle (represents a single flap stroke).
    y0 = start of upstroke, goal = end of downstroke.
    """
    dt = period_s / len(mean_cycle)
    ddmp = DiscreteDMP(n_bfs=n_bfs, tau=period_s)
    ddmp.fit(mean_cycle, dt)
    return ddmp


def fit_hopf(period_s: float, amplitude: float) -> HopfOscillator:
    """
    Configure Hopf oscillator to match species wing-beat frequency.
    omega = 2π/T,  mu = amplitude² (limit cycle radius)
    """
    omega = 2.0 * np.pi / period_s
    mu = amplitude ** 2
    return HopfOscillator(omega=omega, mu=mu, epsilon=0.5)


# ─────────────────────────────────────────────────────────────────────────────
# Profile Statistics
# ─────────────────────────────────────────────────────────────────────────────

def compute_stats(cycles_left: np.ndarray,
                  cycles_right: np.ndarray,
                  period_s: float) -> dict:
    """Compute validation statistics over all detected cycles."""
    amp_left = (cycles_left.max(axis=1) - cycles_left.min(axis=1)) / 2.0
    amp_right = (cycles_right.max(axis=1) - cycles_right.min(axis=1)) / 2.0

    # Cycle-to-cycle consistency (lower = more regular)
    consistency = float(1.0 - np.std(cycles_left, axis=0).mean()
                        / (amp_left.mean() + 1e-6))

    return {
        "n_cycles": int(len(cycles_left)),
        "period_s": float(period_s),
        "freq_hz": float(1.0 / period_s),
        "amplitude_left_mean_deg": float(amp_left.mean()),
        "amplitude_right_mean_deg": float(amp_right.mean()),
        "amplitude_asymmetry": float(
            abs(amp_left.mean() - amp_right.mean()) / (amp_left.mean() + 1e-6)
        ),
        "cycle_consistency": float(np.clip(consistency, 0, 1)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_profile(species: str, terrain: str,
                  processed_dir: str = "data/processed",
                  profiles_dir: str = "species_profiles") -> dict:
    """
    Build and save a complete species × terrain YAML profile.

    Args:
        species:       "eagle", "vulture", or "crow"
        terrain:       "desert", "mountain", or "forest"
        processed_dir: directory containing *_cycles.npz files
        profiles_dir:  output directory for YAML profiles

    Returns the profile dict.
    """
    # ── Load processed cycles ─────────────────────────────────────────────
    npz_path = Path(processed_dir) / f"{species}_{terrain}_cycles.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {npz_path}\n"
            "Run sleap_extractor.extract_wing_cycles() first."
        )

    data = np.load(str(npz_path))
    cycles_left  = data["cycles_left"]
    cycles_right = data["cycles_right"]
    mean_left    = data["mean_cycle_left"]
    mean_right   = data["mean_cycle_right"]
    period_s     = float(data["cycle_period_s"][0])

    print(f"\n[Library] Building profile: {species}/{terrain}")
    print(f"  Period: {period_s:.3f}s  "
          f"Freq: {1/period_s:.2f}Hz  "
          f"Cycles: {len(cycles_left)}")

    # ── Retrieve ethological params ───────────────────────────────────────
    eth = PROFILES[species][terrain]

    # ── Fit DMPs ──────────────────────────────────────────────────────────
    print("  Fitting RhythmicDMP (cruise)...")
    rdmp_left  = fit_rhythmic(mean_left, period_s)
    rdmp_right = fit_rhythmic(mean_right, period_s)

    print("  Fitting DiscreteDMP (single stroke)...")
    ddmp_left  = fit_discrete(mean_left, period_s)
    ddmp_right = fit_discrete(mean_right, period_s)

    # ── Fit Hopf oscillator ───────────────────────────────────────────────
    amplitude = (mean_left.max() - mean_left.min()) / 2.0
    hopf = fit_hopf(period_s, amplitude)

    # ── Compute stats ─────────────────────────────────────────────────────
    stats = compute_stats(cycles_left, cycles_right, period_s)

    # ── Validate DMP reproduction quality ────────────────────────────────
    dt_rep = period_s / 100
    rdmp_replay = rdmp_left.rollout(dt_rep, n_cycles=1)
    # Align lengths for comparison
    n_compare = min(len(rdmp_replay), len(mean_left))
    rdmp_norm = rdmp_replay[:n_compare] / (np.abs(rdmp_replay[:n_compare]).max() + 1e-6)
    ref_norm  = mean_left[:n_compare]   / (np.abs(mean_left[:n_compare]).max() + 1e-6)
    rmse = float(np.sqrt(np.mean((rdmp_norm - ref_norm) ** 2)))
    print(f"  RhythmicDMP RMSE (normalized): {rmse:.4f}  "
          f"({'PASS ✓' if rmse < 0.15 else 'WARN — check fit'})")

    def _to_native(obj):
        """Recursively convert numpy scalars/arrays to native Python types."""
        if isinstance(obj, dict):
            return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_native(v) for v in obj]
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    # ── Assemble profile ──────────────────────────────────────────────────
    profile = _to_native({
        "species":        species,
        "terrain":        terrain,
        "flap_freq_hz":   round(1.0 / period_s, 3),
        "glide_ratio":    eth["glide_ratio"],
        "cruise_speed_ms": eth["cruise_speed"],
        "wing_asymmetry": eth["wing_asymmetry"],
        "body_pitch_mean_deg": eth["body_pitch_mean"],
        "terrain_pattern": eth["terrain_pattern"],
        "dmp_cruise_left":   rdmp_left.to_dict(),
        "dmp_cruise_right":  rdmp_right.to_dict(),
        "dmp_stroke_left":   ddmp_left.to_dict(),
        "dmp_stroke_right":  ddmp_right.to_dict(),
        "hopf":             hopf.to_dict(),
        "stats":            stats,
        "validation": {
            "rhythmic_rmse_normalized": rmse,
            "quality": "PASS" if rmse < 0.15 else "WARN",
        },
    })

    # ── Save YAML ─────────────────────────────────────────────────────────
    Path(profiles_dir).mkdir(parents=True, exist_ok=True)
    yaml_path = Path(profiles_dir) / f"{species}_{terrain}.yaml"
    with open(str(yaml_path), "w") as f:
        yaml.dump(profile, f, default_flow_style=False, sort_keys=False)
    print(f"  [Library] Profile saved → {yaml_path}")

    return profile


def build_all(processed_dir: str = "data/processed",
              profiles_dir: str = "species_profiles") -> Dict[str, dict]:
    """Build profiles for all 9 species × terrain combinations."""
    all_profiles = {}
    for species in SPECIES_LIST:
        for terrain in TERRAIN_LIST:
            key = f"{species}_{terrain}"
            all_profiles[key] = build_profile(
                species, terrain,
                processed_dir=processed_dir,
                profiles_dir=profiles_dir,
            )
    print(f"\n[Library] Built {len(all_profiles)} profiles.")
    return all_profiles


def load_profile(species: str, terrain: str,
                 profiles_dir: str = "species_profiles") -> dict:
    """Load a saved YAML profile and reconstruct DMP objects."""
    yaml_path = Path(profiles_dir) / f"{species}_{terrain}.yaml"
    with open(str(yaml_path), "r") as f:
        profile = yaml.safe_load(f)

    # Reconstruct DMP objects from dicts
    profile["_rdmp_left"]  = RhythmicDMP.from_dict(profile["dmp_cruise_left"])
    profile["_rdmp_right"] = RhythmicDMP.from_dict(profile["dmp_cruise_right"])
    profile["_ddmp_left"]  = DiscreteDMP.from_dict(profile["dmp_stroke_left"])
    profile["_ddmp_right"] = DiscreteDMP.from_dict(profile["dmp_stroke_right"])
    profile["_hopf"] = HopfOscillator(**profile["hopf"])

    return profile


if __name__ == "__main__":
    build_all()
