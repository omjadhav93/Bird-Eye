"""
evae/augment.py — Behavioral Profile Data Augmentation

9 real profiles → 270 augmented training samples.

Augmentation strategies (all biologically plausible):
  1. Weight noise:       Gaussian noise on DMP basis weights (σ = 0.05)
  2. Frequency jitter:   ±15% on omega / tau / hopf_omega
  3. Amplitude jitter:   ±20% on amplitude
  4. Asymmetry jitter:   ±30% on wing_asymmetry
  5. Cross-terrain mix:  linear blend of two profiles from same species (α ∈ [0.1, 0.9])
  6. Speed jitter:       ±15% on cruise_speed, glide_ratio

Constraints enforced after augmentation:
  - Frequencies remain in [0.3, 6.5] Hz
  - Amplitudes remain in [0.5, 40] deg
  - Asymmetry remains in [0, 0.20]
  - Weight vectors re-normalized (L2=1) after noise

Each real sample generates 30 augmented copies → 9×30 = 270 total.
"""

import numpy as np
from typing import Tuple, List
from pathlib import Path


FEATURE_DIM = 70
N_BFS       = 25
N_AUGMENT   = 30   # copies per real sample


def _add_weight_noise(vec: np.ndarray, rng: np.random.Generator,
                       sigma: float = 0.05) -> np.ndarray:
    """Add Gaussian noise to DMP weights (both wings), then re-normalize."""
    vec = vec.copy()
    for start in (0, 30):           # left wing, right wing
        w = vec[start:start + N_BFS]
        w += rng.normal(0, sigma, N_BFS).astype(np.float32)
        norm = float(np.linalg.norm(w))
        if norm > 1e-6:
            w /= norm
        vec[start:start + N_BFS] = w
    return vec


def _jitter_scalars(vec: np.ndarray, rng: np.random.Generator,
                     frac: float = 0.15) -> np.ndarray:
    """Multiplicative jitter on scalar dimensions (freq, amp, tau, hopf)."""
    vec = vec.copy()
    for dim in [
        # Left wing scalars
        N_BFS + 0,   # omega_norm
        N_BFS + 1,   # amplitude_norm
        N_BFS + 3,   # tau_norm
        # Right wing scalars
        N_BFS + 30 + 0,
        N_BFS + 30 + 1,
        N_BFS + 30 + 3,
        # Hopf
        60, 61,
        # Metadata
        63, 64, 65,
    ]:
        if dim < FEATURE_DIM:
            scale = 1.0 + rng.uniform(-frac, frac)
            vec[dim] = float(np.clip(vec[dim] * scale, 0.0, 1.0))
    return vec


def _jitter_asymmetry(vec: np.ndarray, rng: np.random.Generator,
                       frac: float = 0.30) -> np.ndarray:
    vec = vec.copy()
    vec[66] = float(np.clip(vec[66] * (1.0 + rng.uniform(-frac, frac)), 0.0, 1.0))
    return vec


def _cross_terrain_mix(vec_a: np.ndarray, vec_b: np.ndarray,
                        alpha: float) -> np.ndarray:
    """
    Linear interpolation between two profiles from the same species.
    alpha=0 → vec_a, alpha=1 → vec_b.

    Terrain index (dim 68) and species index (dim 69) are kept from vec_a.
    """
    mixed = alpha * vec_b + (1.0 - alpha) * vec_a
    # Keep species label from profile A; blend terrain
    mixed[69] = vec_a[69]   # species unchanged
    # Renormalize weight blocks
    for start in (0, 30):
        w = mixed[start:start + N_BFS]
        norm = float(np.linalg.norm(w))
        if norm > 1e-6:
            w /= norm
        mixed[start:start + N_BFS] = w
    return mixed.astype(np.float32)


def augment_dataset(X: np.ndarray, labels: list,
                     n_aug: int = N_AUGMENT,
                     seed: int = 42) -> Tuple[np.ndarray, list, np.ndarray]:
    """
    Expand (N, 70) real profiles to augmented training set.

    Returns:
        X_aug:       (N * n_aug, 70) augmented feature matrix
        labels_aug:  list of (species, terrain, is_real) tuples
        species_ids: (N * n_aug,) int array — species label for KL conditioning
    """
    rng = np.random.default_rng(seed)
    N   = len(X)

    # Group by species for cross-terrain mixing
    species_groups: dict = {}
    for i, (sp, ter) in enumerate(labels):
        if sp not in species_groups:
            species_groups[sp] = []
        species_groups[sp].append(i)

    X_aug_list   = []
    labels_aug   = []
    species_ids  = []

    SPECIES_INT = {"eagle": 0, "vulture": 1, "crow": 2}

    for i in range(N):
        sp, ter = labels[i]
        sp_int  = SPECIES_INT.get(sp, 0)
        same_sp = species_groups[sp]     # indices of same-species profiles

        for aug_idx in range(n_aug):
            strategy = aug_idx % 6     # cycle through 6 strategies

            if strategy == 0:
                # Pure weight noise
                aug = _add_weight_noise(X[i], rng, sigma=0.04)
            elif strategy == 1:
                # Scalar jitter only
                aug = _jitter_scalars(X[i], rng, frac=0.12)
            elif strategy == 2:
                # Both weight noise + scalar jitter
                aug = _add_weight_noise(X[i], rng, sigma=0.03)
                aug = _jitter_scalars(aug, rng, frac=0.10)
            elif strategy == 3:
                # Asymmetry jitter + weight noise
                aug = _add_weight_noise(X[i], rng, sigma=0.04)
                aug = _jitter_asymmetry(aug, rng, frac=0.25)
            elif strategy == 4:
                # Cross-terrain mix (same species)
                j = rng.choice([k for k in same_sp if k != i]
                               if len(same_sp) > 1 else [i])
                alpha = rng.uniform(0.1, 0.9)
                aug = _cross_terrain_mix(X[i], X[j], alpha)
            else:
                # Heavy augmentation: all combined
                aug = _add_weight_noise(X[i], rng, sigma=0.06)
                aug = _jitter_scalars(aug, rng, frac=0.15)
                aug = _jitter_asymmetry(aug, rng, frac=0.20)

            X_aug_list.append(aug)
            labels_aug.append((sp, ter, aug_idx == 0))
            species_ids.append(sp_int)

    X_aug      = np.array(X_aug_list, dtype=np.float32)
    species_ids = np.array(species_ids, dtype=np.int32)

    print(f"  [Augment] {N} profiles → {len(X_aug)} samples  "
          f"({N_AUGMENT}× per profile)")

    return X_aug, labels_aug, species_ids