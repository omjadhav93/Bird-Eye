"""
evae/profile_encoder.py — DMP Profile ↔ Feature Vector Codec

Converts a loaded DMP profile dict into a fixed-length numerical vector
that the E-VAE can process, and decodes VAE output back to a usable
synthetic profile.

Feature vector layout (70 dimensions total):
  ┌─ Left wing DMP (30) ────────────────────────────────────────────┐
  │  weights[0:25]     — 25 RhythmicDMP basis function weights      │
  │  omega             — natural frequency (rad/s), log-normalized   │
  │  amplitude         — stroke amplitude (deg), normalized          │
  │  offset            — mean angle (deg), normalized                │
  │  tau               — time constant, log-normalized               │
  │  n_cycles_norm     — placeholder (1.0)                           │
  ├─ Right wing DMP (30) ───────────────────────────────────────────┤
  │  (same layout as left)                                           │
  ├─ Hopf oscillator (3) ───────────────────────────────────────────┤
  │  hopf_omega_norm   — log(omega)/log(30)                          │
  │  hopf_mu_norm      — sqrt(mu)/50                                 │
  │  hopf_epsilon      — coupling strength (already [0,1])           │
  └─ Ethological metadata (7) ──────────────────────────────────────┘
     flap_freq_norm    — freq_hz / 6.0
     glide_ratio_norm  — glide_ratio / 15.0
     cruise_speed_norm — cruise_speed_ms / 15.0
     wing_asymmetry    — raw (already [0, 0.2])
     body_pitch_norm   — body_pitch_mean_deg / 10.0
     terrain_idx/2     — desert=0, mountain=0.5, forest=1.0
     species_idx/2     — eagle=0, vulture=0.5, crow=1.0

Total: 30 + 30 + 3 + 7 = 70
"""

import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Optional, Tuple
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "biomimicry"))

FEATURE_DIM = 70
N_BFS       = 25    # must match Phase 1 DMP fitting

SPECIES_IDX  = {"eagle": 0.0, "vulture": 0.5, "crow": 1.0}
TERRAIN_IDX  = {"desert": 0.0, "mountain": 0.5, "forest": 1.0}

# Normalization constants (from observed range across all 9 profiles)
OMEGA_MAX   = 30.0      # rad/s  (crow/forest ~28)
AMP_MAX     = 40.0      # deg    (vulture/mountain ~31)
OFFSET_MAX  = 5.0       # deg
TAU_MAX     = 0.40      # s      (vulture/desert ~0.35)
MU_MAX_SQRT = 40.0      # sqrt(mu) ≈ amplitude, max ~31
FREQ_MAX    = 6.0       # Hz     (crow/forest ~4.5)
GLIDE_MAX   = 15.0
SPEED_MAX   = 15.0
PITCH_MAX   = 10.0


# ─────────────────────────────────────────────────────────────────────────────
# Encode: profile dict → 70-dim numpy vector
# ─────────────────────────────────────────────────────────────────────────────

def encode_profile(profile: dict) -> np.ndarray:
    """
    Encode a loaded profile dict (from pattern_library.load_profile or YAML)
    into a 70-dim float32 feature vector.

    Works with both:
      - Raw YAML dicts (keys: 'dmp_cruise_left', 'hopf', ...)
      - Loaded profile dicts that may also have '_rdmp_left' objects
    """
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)

    def _encode_dmp(dmp_dict: dict, offset: int) -> None:
        """Encode one RhythmicDMP dict into 30 elements starting at offset."""
        w = np.array(dmp_dict["weights"], dtype=np.float32)
        # Pad or trim to exactly N_BFS
        if len(w) < N_BFS:
            w = np.pad(w, (0, N_BFS - len(w)))
        else:
            w = w[:N_BFS]
        # Normalize weights by their L2 norm (shape, not scale)
        w_norm = float(np.linalg.norm(w))
        if w_norm > 1e-6:
            w = w / w_norm
        vec[offset:offset + N_BFS] = w.astype(np.float32)

        omega     = float(dmp_dict.get("omega", 1.0))
        amplitude = float(dmp_dict.get("amplitude", 1.0))
        offset_v  = float(dmp_dict.get("offset", 0.0))
        tau       = float(dmp_dict.get("tau", 0.1))

        vec[offset + N_BFS + 0] = float(np.log1p(omega)    / np.log1p(OMEGA_MAX))
        vec[offset + N_BFS + 1] = float(np.clip(amplitude / AMP_MAX, 0, 1))
        vec[offset + N_BFS + 2] = float(np.clip((offset_v + OFFSET_MAX) / (2*OFFSET_MAX), 0, 1))
        vec[offset + N_BFS + 3] = float(np.log1p(tau)      / np.log1p(TAU_MAX))
        vec[offset + N_BFS + 4] = 1.0   # placeholder

    # Left wing (dims 0–29)
    _encode_dmp(profile["dmp_cruise_left"], offset=0)

    # Right wing (dims 30–59)
    _encode_dmp(profile["dmp_cruise_right"], offset=30)

    # Hopf (dims 60–62)
    hopf = profile["hopf"]
    vec[60] = float(np.log1p(hopf["omega"]) / np.log1p(OMEGA_MAX))
    vec[61] = float(np.clip(np.sqrt(max(hopf["mu"], 0)) / MU_MAX_SQRT, 0, 1))
    vec[62] = float(np.clip(hopf.get("epsilon", 0.5), 0, 2) / 2.0)

    # Ethological metadata (dims 63–69)
    vec[63] = float(np.clip(profile.get("flap_freq_hz",   1.0) / FREQ_MAX,  0, 1))
    vec[64] = float(np.clip(profile.get("glide_ratio",    8.0) / GLIDE_MAX, 0, 1))
    vec[65] = float(np.clip(profile.get("cruise_speed_ms",10.0)/ SPEED_MAX, 0, 1))
    vec[66] = float(np.clip(profile.get("wing_asymmetry", 0.05), 0, 0.20) / 0.20)
    vec[67] = float(np.clip(profile.get("body_pitch_mean_deg", 0.0) + PITCH_MAX,
                             0, 2*PITCH_MAX) / (2*PITCH_MAX))
    vec[68] = float(TERRAIN_IDX.get(profile.get("terrain", "desert"), 0.0))
    vec[69] = float(SPECIES_IDX.get(profile.get("species", "eagle"),  0.0))

    return vec


# ─────────────────────────────────────────────────────────────────────────────
# Decode: 70-dim vector → synthetic profile dict
# ─────────────────────────────────────────────────────────────────────────────

def decode_to_profile(vec: np.ndarray,
                       species: str = "synthetic",
                       terrain: str = "desert",
                       w_norm_ref: Optional[float] = None) -> dict:
    """
    Decode a 70-dim feature vector back to a profile dict that can be
    loaded by pattern_library.load_profile_from_dict() and used by
    CPGNetwork.update_profile().

    Args:
        vec:         70-dim feature vector (output of VAE decoder)
        species:     label for the synthetic profile
        terrain:     label for the synthetic profile
        w_norm_ref:  reference weight L2 norm for de-normalizing weights.
                     If None, uses 1.0 (normalized weights fed to DMP directly).
    """
    vec = vec.astype(np.float32)

    def _decode_dmp(offset: int) -> dict:
        w = vec[offset:offset + N_BFS].copy()
        # Restore weight scale
        norm = w_norm_ref if w_norm_ref else 1.0
        w = w * norm

        omega_n     = float(np.clip(vec[offset + N_BFS + 0], 0, 1))
        amplitude_n = float(np.clip(vec[offset + N_BFS + 1], 0, 1))
        offset_n    = float(np.clip(vec[offset + N_BFS + 2], 0, 1))
        tau_n       = float(np.clip(vec[offset + N_BFS + 3], 0, 1))

        omega     = float(np.expm1(omega_n     * np.log1p(OMEGA_MAX)))
        amplitude = float(amplitude_n * AMP_MAX)
        offset_v  = float(offset_n  * 2*OFFSET_MAX - OFFSET_MAX)
        tau       = float(np.expm1(tau_n * np.log1p(TAU_MAX)))

        # Ensure physical plausibility
        omega     = max(omega,     0.5)
        amplitude = max(amplitude, 0.5)
        tau       = max(tau,       0.01)

        return {
            "type":      "rhythmic",
            "n_bfs":     N_BFS,
            "alpha_z":   25.0,
            "beta_z":    6.25,
            "tau":       tau,
            "omega":     omega,
            "amplitude": amplitude,
            "offset":    offset_v,
            "weights":   w.tolist(),
        }

    dmp_l = _decode_dmp(0)
    dmp_r = _decode_dmp(30)

    # Hopf
    hopf_omega = float(np.expm1(float(np.clip(vec[60], 0, 1)) * np.log1p(OMEGA_MAX)))
    hopf_mu_sq = float(np.clip(vec[61], 0, 1)) * MU_MAX_SQRT
    hopf_mu    = hopf_mu_sq ** 2
    hopf_eps   = float(np.clip(vec[62], 0, 1)) * 2.0

    hopf_omega = max(hopf_omega, 0.5)
    hopf_mu    = max(hopf_mu,    0.01)

    # Metadata (unnormalize)
    flap_freq    = float(np.clip(vec[63], 0, 1)) * FREQ_MAX
    glide_ratio  = float(np.clip(vec[64], 0, 1)) * GLIDE_MAX
    cruise_speed = float(np.clip(vec[65], 0, 1)) * SPEED_MAX
    wing_asym    = float(np.clip(vec[66], 0, 1)) * 0.20
    body_pitch   = float(np.clip(vec[67], 0, 1)) * 2*PITCH_MAX - PITCH_MAX

    flap_freq    = max(flap_freq, 0.3)
    glide_ratio  = max(glide_ratio, 1.0)
    cruise_speed = max(cruise_speed, 3.0)

    profile = {
        "species":            species,
        "terrain":            terrain,
        "flap_freq_hz":       round(flap_freq, 3),
        "glide_ratio":        round(glide_ratio, 2),
        "cruise_speed_ms":    round(cruise_speed, 2),
        "wing_asymmetry":     round(wing_asym, 4),
        "body_pitch_mean_deg":round(body_pitch, 2),
        "terrain_pattern":    "flap_glide",   # generic fallback
        "dmp_cruise_left":    dmp_l,
        "dmp_cruise_right":   dmp_r,
        "dmp_stroke_left":    dmp_l,           # reuse cruise for stroke
        "dmp_stroke_right":   dmp_r,
        "hopf": {
            "omega":   round(hopf_omega, 4),
            "mu":      round(hopf_mu, 4),
            "epsilon": round(hopf_eps, 4),
        },
        "stats": {
            "n_cycles": 0,
            "period_s": round(1.0 / flap_freq, 4),
            "freq_hz":  round(flap_freq, 3),
        },
        "validation": {"quality": "synthetic"},
    }
    return profile


# ─────────────────────────────────────────────────────────────────────────────
# Rebuild DMP objects from decoded profile
# ─────────────────────────────────────────────────────────────────────────────

def attach_dmp_objects(profile: dict) -> dict:
    """
    Add '_rdmp_left', '_rdmp_right', '_hopf' objects to a profile dict
    (same as pattern_library.load_profile does).
    Required before passing to CPGNetwork.update_profile().
    """
    from dmp import RhythmicDMP, DiscreteDMP, HopfOscillator
    profile["_rdmp_left"]  = RhythmicDMP.from_dict(profile["dmp_cruise_left"])
    profile["_rdmp_right"] = RhythmicDMP.from_dict(profile["dmp_cruise_right"])
    # Stroke DMPs in synthetic profiles are RhythmicDMP dicts (not DiscreteDMP)
    # — skip discrete loading for synthetic profiles, reuse rhythmic
    profile["_ddmp_left"]  = None
    profile["_ddmp_right"] = None
    profile["_hopf"]       = HopfOscillator(**profile["hopf"])
    return profile


# ─────────────────────────────────────────────────────────────────────────────
# Load all 9 profiles as feature matrix
# ─────────────────────────────────────────────────────────────────────────────

def load_all_as_matrix(profiles_dir: str) -> Tuple[np.ndarray, list]:
    """
    Load all YAML profiles and encode to (9, 70) feature matrix.

    Returns:
        X:      (9, 70) float32 feature matrix
        labels: list of (species, terrain) tuples
    """
    X, labels = [], []
    for f in sorted(Path(profiles_dir).glob("*.yaml")):
        with open(f) as fh:
            profile = yaml.safe_load(fh)
        X.append(encode_profile(profile))
        labels.append((profile["species"], profile["terrain"]))
    return np.array(X, dtype=np.float32), labels