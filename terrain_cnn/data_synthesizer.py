"""
data_synthesizer.py — Aerial Terrain Image Synthesizer

Generates synthetic aerial-view terrain patches using OpenCV and numpy.
In production, replace/augment with real aerial imagery datasets:
  - UC Merced Land Use Dataset (21 classes, 256×256, 100 images/class)
  - NWPU-RESISC45 (45 classes, 256×256, 700 images/class)
  - AID (30 classes, variable resolution)

Terrain classes relevant to Bird-Eye:
  0: desert   — sand, sparse rock, low vegetation, warm palette
  1: mountain  — rock texture, snow patches, ridge lines, high contrast
  2: forest    — dense canopy, green palette, uniform texture

Output:
  data/synthetic/{terrain}/img_{i:04d}.png   — raw patches
  data/synthetic/manifest.csv               — path, label, split
"""

import cv2
import numpy as np
from pathlib import Path
import csv
from typing import Tuple

CLASSES   = ["desert", "mountain", "forest"]
IMG_SIZE  = 224   # MobileNetV3 standard input
N_TRAIN   = 300   # per class
N_VAL     = 60
N_TEST    = 60
SEED      = 42


# ─────────────────────────────────────────────────────────────────────────────
# Texture generators — each returns a uint8 BGR image (224×224)
# ─────────────────────────────────────────────────────────────────────────────

def _perlin_noise(shape: Tuple[int,int], scale: float,
                  rng: np.random.Generator) -> np.ndarray:
    """Fast approximate Perlin-like noise via summed octaves."""
    h, w = shape
    noise = np.zeros((h, w), dtype=np.float32)
    amplitude, frequency = 1.0, scale
    for _ in range(5):
        # Random phase offsets per octave
        ox, oy = rng.uniform(0, 100), rng.uniform(0, 100)
        xs = np.linspace(ox, ox + frequency, w)
        ys = np.linspace(oy, oy + frequency, h)
        xg, yg = np.meshgrid(xs, ys)
        # Use sin products as cheap smooth noise
        octave = (np.sin(xg * 3.7 + rng.uniform(0, np.pi))
                  * np.cos(yg * 3.7 + rng.uniform(0, np.pi)))
        noise += amplitude * octave
        amplitude *= 0.5
        frequency *= 2.0
    # Normalize to [0, 1]
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)
    return noise


def _generate_desert(rng: np.random.Generator) -> np.ndarray:
    """
    Desert aerial patch:
    - Sand dune ripples (directional noise)
    - Warm ochre/tan palette
    - Occasional dark rock outcrops
    - Low spatial frequency, smooth gradients
    """
    h, w = IMG_SIZE, IMG_SIZE
    # Base sand texture — low frequency, directional
    angle = rng.uniform(30, 150)   # dune direction degrees
    noise = _perlin_noise((h, w), scale=rng.uniform(2, 5), rng=rng)

    # Directional ripple on top
    rad = np.radians(angle)
    xs = np.arange(w); ys = np.arange(h)
    xg, yg = np.meshgrid(xs, ys)
    ripple_freq = rng.uniform(8, 20)
    ripple = 0.15 * np.sin((xg * np.cos(rad) + yg * np.sin(rad))
                            * ripple_freq / w * 2 * np.pi)
    base = np.clip(noise + ripple, 0, 1)

    # Color mapping: sandy tan → warm ochre
    r_base = rng.uniform(0.70, 0.88)
    g_base = rng.uniform(0.58, 0.72)
    b_base = rng.uniform(0.28, 0.42)
    R = np.clip(r_base + 0.12 * base + rng.normal(0, 0.01, (h, w)), 0, 1)
    G = np.clip(g_base + 0.10 * base + rng.normal(0, 0.01, (h, w)), 0, 1)
    B = np.clip(b_base + 0.05 * base + rng.normal(0, 0.01, (h, w)), 0, 1)

    # Sparse rock outcrops (dark blobs)
    n_rocks = rng.integers(0, 5)
    for _ in range(n_rocks):
        cx, cy = rng.integers(20, w-20), rng.integers(20, h-20)
        rx, ry = rng.integers(5, 25), rng.integers(5, 20)
        cv2.ellipse(R, (cx, cy), (rx, ry), rng.uniform(0, 180),
                    0, 360, -0.25, -1)
        cv2.ellipse(G, (cx, cy), (rx, ry), rng.uniform(0, 180),
                    0, 360, -0.20, -1)
        cv2.ellipse(B, (cx, cy), (rx, ry), rng.uniform(0, 180),
                    0, 360, -0.15, -1)

    img = np.clip(np.stack([B, G, R], axis=2) * 255, 0, 255).astype(np.uint8)
    return img


def _generate_mountain(rng: np.random.Generator) -> np.ndarray:
    """
    Mountain aerial patch:
    - High-frequency rock texture, ridge lines
    - High contrast, grey/brown palette
    - Snow patches at high brightness
    - Strong edge content (ridges)
    """
    h, w = IMG_SIZE, IMG_SIZE

    # High-frequency rocky base
    noise_hi = _perlin_noise((h, w), scale=rng.uniform(6, 12), rng=rng)
    noise_lo = _perlin_noise((h, w), scale=rng.uniform(2, 4),  rng=rng)
    base = 0.6 * noise_hi + 0.4 * noise_lo

    # Ridge lines — multiple linear features
    n_ridges = rng.integers(2, 6)
    ridge_map = np.zeros((h, w), dtype=np.float32)
    for _ in range(n_ridges):
        angle = rng.uniform(0, np.pi)
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        xs = np.arange(w); ys = np.arange(h)
        xg, yg = np.meshgrid(xs, ys)
        dist = np.abs((xg - cx) * np.sin(angle) - (yg - cy) * np.cos(angle))
        ridge_map += np.exp(-dist**2 / (2 * rng.uniform(3, 8)**2))
    ridge_map = np.clip(ridge_map, 0, 1)
    base = np.clip(base + 0.3 * ridge_map, 0, 1)

    # Grey-brown rock palette
    rock_r = rng.uniform(0.40, 0.60)
    rock_g = rng.uniform(0.38, 0.55)
    rock_b = rng.uniform(0.32, 0.50)
    R = np.clip(rock_r + 0.35 * base + rng.normal(0, 0.015, (h, w)), 0, 1)
    G = np.clip(rock_g + 0.32 * base + rng.normal(0, 0.015, (h, w)), 0, 1)
    B = np.clip(rock_b + 0.28 * base + rng.normal(0, 0.015, (h, w)), 0, 1)

    # Snow patches on high-elevation areas (bright pixels)
    if rng.random() > 0.4:
        snow_thresh = rng.uniform(0.65, 0.80)
        snow_mask = (base > snow_thresh).astype(np.float32)
        snow_mask = cv2.GaussianBlur(snow_mask, (7, 7), 2)
        R = np.clip(R + 0.5 * snow_mask, 0, 1)
        G = np.clip(G + 0.5 * snow_mask, 0, 1)
        B = np.clip(B + 0.55 * snow_mask, 0, 1)

    img = np.clip(np.stack([B, G, R], axis=2) * 255, 0, 255).astype(np.uint8)
    return img


def _generate_forest(rng: np.random.Generator) -> np.ndarray:
    """
    Forest aerial patch:
    - Dense canopy — uniform rounded blob texture
    - Green palette with shadow variation
    - Shadows between tree crowns (dark gaps)
    - High spatial frequency in blob boundaries
    """
    h, w = IMG_SIZE, IMG_SIZE

    # Base canopy — low variation green
    base = _perlin_noise((h, w), scale=rng.uniform(3, 6), rng=rng)

    # Individual tree crowns as circular blobs
    crown_layer = np.zeros((h, w), dtype=np.float32)
    shadow_layer = np.zeros((h, w), dtype=np.float32)
    n_trees = rng.integers(40, 120)
    for _ in range(n_trees):
        cx = rng.integers(0, w)
        cy = rng.integers(0, h)
        r  = rng.integers(8, 28)
        brightness = rng.uniform(0.6, 1.0)
        cv2.circle(crown_layer, (cx, cy), r, float(brightness), -1)
        # Shadow offset (sun direction)
        sx, sy = cx + rng.integers(3, 8), cy + rng.integers(3, 8)
        cv2.circle(shadow_layer, (sx, sy), r // 2, 0.4, -1)

    crown_layer = cv2.GaussianBlur(crown_layer, (5, 5), 1.5)
    shadow_layer = cv2.GaussianBlur(shadow_layer, (7, 7), 2.0)
    combined = np.clip(crown_layer - 0.3 * shadow_layer + 0.1 * base, 0, 1)

    # Green forest palette
    g_base = rng.uniform(0.30, 0.50)
    R = np.clip(0.10 + 0.15 * combined + rng.normal(0, 0.01, (h, w)), 0, 1)
    G = np.clip(g_base + 0.40 * combined + rng.normal(0, 0.01, (h, w)), 0, 1)
    B = np.clip(0.05 + 0.10 * combined + rng.normal(0, 0.01, (h, w)), 0, 1)

    # Occasional clearings or paths
    if rng.random() > 0.6:
        px = rng.integers(10, w - 10)
        pw = rng.integers(4, 12)
        R[:, max(0, px-pw):px+pw] = np.clip(
            R[:, max(0, px-pw):px+pw] + 0.3, 0, 1)
        G[:, max(0, px-pw):px+pw] = np.clip(
            G[:, max(0, px-pw):px+pw] + 0.15, 0, 1)

    img = np.clip(np.stack([B, G, R], axis=2) * 255, 0, 255).astype(np.uint8)
    return img


_GENERATORS = {
    "desert":   _generate_desert,
    "mountain": _generate_mountain,
    "forest":   _generate_forest,
}


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation
# ─────────────────────────────────────────────────────────────────────────────

def _augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Realistic aerial-view augmentations:
    - Random rotation (drone yaw)
    - Brightness / contrast jitter (time of day)
    - Gaussian blur (altitude / defocus)
    - Horizontal / vertical flip (view direction)
    - Slight haze overlay (atmospheric scattering)
    """
    h, w = img.shape[:2]

    # Rotation
    angle = rng.uniform(-180, 180)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Flip
    if rng.random() > 0.5:
        img = cv2.flip(img, rng.integers(-1, 2))  # -1=both, 0=vert, 1=horiz

    # Brightness / contrast
    alpha = rng.uniform(0.7, 1.3)    # contrast
    beta  = rng.uniform(-30, 30)     # brightness
    img = np.clip(alpha * img.astype(np.float32) + beta, 0, 255).astype(np.uint8)

    # Blur (altitude simulation)
    if rng.random() > 0.5:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # Atmospheric haze
    if rng.random() > 0.6:
        haze_strength = rng.uniform(0.05, 0.20)
        haze_color = np.array([200, 200, 220], dtype=np.float32)
        img = np.clip(
            (1 - haze_strength) * img.astype(np.float32)
            + haze_strength * haze_color, 0, 255
        ).astype(np.uint8)

    return img


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(output_dir: str = "data/synthetic",
                     n_train: int = N_TRAIN,
                     n_val: int = N_VAL,
                     n_test: int = N_TEST,
                     seed: int = SEED) -> str:
    """
    Generate synthetic aerial terrain dataset.

    Returns path to manifest CSV.
    """
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    manifest_rows = []

    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = out / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        gen_fn = _GENERATORS[cls_name]

        splits = (["train"] * n_train + ["val"] * n_val + ["test"] * n_test)
        total  = n_train + n_val + n_test

        print(f"  [Synth] Generating {total} images for '{cls_name}'...")
        for i, split in enumerate(splits):
            img = gen_fn(rng)
            if split == "train":
                img = _augment(img, rng)     # augment only training set
            fname = f"img_{i:04d}.png"
            fpath = cls_dir / fname
            cv2.imwrite(str(fpath), img)
            manifest_rows.append({
                "path":  str(fpath),
                "label": cls_name,
                "label_idx": cls_idx,
                "split": split,
            })

    manifest_path = out / "manifest.csv"
    with open(str(manifest_path), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path","label","label_idx","split"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"  [Synth] Dataset ready → {manifest_path}")
    print(f"          {n_train} train / {n_val} val / {n_test} test  ×  {len(CLASSES)} classes")
    return str(manifest_path)


if __name__ == "__main__":
    generate_dataset()