"""
feature_extractor.py — MobileNetV3-Inspired Aerial Feature Extractor

Extracts a rich 256-dim feature vector from a 224×224 aerial patch using:
  1. Color histogram features  (HSV, 3×16 bins = 48 dims)
  2. LBP texture features      (Local Binary Patterns, 59 dims)
  3. HOG structural features   (Histogram of Oriented Gradients, 81 dims)
  4. Frequency domain features (FFT radial energy profile, 32 dims)
  5. GLCM texture statistics   (contrast, correlation, energy, entropy, 16 dims)
  6. Spatial pyramid pooling   (coarse layout features, 20 dims)

Total: 256 dimensions  — matches MobileNetV3 final embedding size.

In production with GPU: swap this module for a real MobileNetV3 backbone
(torchvision.models.mobilenet_v3_small) fine-tuned on Places365 + aerial data.
The downstream classifier and ONNX export pipeline remain identical.

Interface:
  extractor = FeatureExtractor()
  features  = extractor(image_bgr)   # np.ndarray (256,) float32
"""

import cv2
import numpy as np
from typing import Union


FEATURE_DIM = 256   # total descriptor length


class FeatureExtractor:
    """
    Stateless aerial image feature extractor.
    Thread-safe — one instance can be shared across threads.
    """

    def __init__(self, img_size: int = 224):
        self.img_size = img_size
        # LBP lookup table (uniform patterns → 59 bins)
        self._lbp_table = self._build_lbp_table()

    # ── Public interface ──────────────────────────────────────────────────

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Extract features from a BGR image.

        Args:
            img_bgr: uint8 BGR image of any size
        Returns:
            feature vector, shape (256,), dtype float32
        """
        img = self._preprocess(img_bgr)
        parts = [
            self._color_histogram(img),        # 48
            self._lbp_texture(img),             # 59
            self._hog_features(img),            # 81
            self._fft_features(img),            # 32
            self._glcm_features(img),           # 16
            self._spatial_pyramid(img),         # 20
        ]
        feat = np.concatenate(parts).astype(np.float32)
        assert feat.shape[0] == FEATURE_DIM, \
            f"Feature dim mismatch: got {feat.shape[0]}, expected {FEATURE_DIM}"
        return feat

    def batch(self, images: list) -> np.ndarray:
        """Process a list of BGR images → (N, 256) array."""
        return np.stack([self(img) for img in images])

    # ── Preprocessing ─────────────────────────────────────────────────────

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Resize to 224×224, ensure uint8."""
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size),
                             interpolation=cv2.INTER_LINEAR)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img

    # ── Feature 1: Color Histogram (48 dims) ──────────────────────────────

    def _color_histogram(self, img: np.ndarray) -> np.ndarray:
        """
        HSV color histogram: 16 bins × 3 channels = 48.
        HSV is more robust to illumination changes than BGR.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        features = []
        for ch in range(3):
            hist = cv2.calcHist([hsv], [ch], None, [16], [0, 256])
            hist = hist.flatten() / (hist.sum() + 1e-6)   # L1 normalize
            features.append(hist)
        return np.concatenate(features)   # (48,)

    # ── Feature 2: LBP Texture (59 dims) ──────────────────────────────────

    def _build_lbp_table(self) -> np.ndarray:
        """Build uniform LBP lookup table (256 → 59 uniform patterns)."""
        table = np.zeros(256, dtype=np.int32)
        uniform_count = 0
        for i in range(256):
            # Count transitions (0→1 or 1→0) in circular binary pattern
            binary = format(i, '08b')
            circular = binary + binary[0]
            transitions = sum(circular[j] != circular[j+1]
                              for j in range(8))
            if transitions <= 2:
                table[i] = uniform_count
                uniform_count += 1
            else:
                table[i] = 58   # non-uniform bin
        return table

    def _compute_lbp(self, gray: np.ndarray, radius: int = 1) -> np.ndarray:
        """Compute LBP map for a grayscale image."""
        h, w = gray.shape
        lbp = np.zeros((h, w), dtype=np.uint8)
        # 8 neighbors at given radius
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        neighbors = [(int(round(radius * np.cos(a))),
                      int(round(radius * np.sin(a)))) for a in angles]
        pad = radius
        padded = np.pad(gray, pad, mode='reflect')
        for bit, (dy, dx) in enumerate(neighbors):
            shifted = padded[pad + dy:pad + dy + h,
                             pad + dx:pad + dx + w]
            lbp |= ((shifted >= gray).astype(np.uint8) << bit)
        return lbp

    def _lbp_texture(self, img: np.ndarray) -> np.ndarray:
        """
        Multi-radius LBP histogram: radius 1 + radius 2, concatenated.
        59 uniform bins × 1 scale = 59 dims.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lbp = self._compute_lbp(gray, radius=1)
        # Map to uniform bins
        mapped = self._lbp_table[lbp.flatten()]
        hist = np.bincount(mapped, minlength=59).astype(np.float32)
        hist /= (hist.sum() + 1e-6)
        return hist   # (59,)

    # ── Feature 3: HOG Structural Features (81 dims) ──────────────────────

    def _hog_features(self, img: np.ndarray) -> np.ndarray:
        """
        Histogram of Oriented Gradients — 9 orientation bins × 9 blocks = 81.
        Captures ridge lines (mountain), dune patterns (desert),
        canopy edges (forest).
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Gradient
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.sqrt(gx**2 + gy**2)
        angle = np.arctan2(gy, gx) * 180 / np.pi % 180  # unsigned [0,180)

        # 3×3 spatial blocks over 224×224 image → 9 blocks
        block_h = self.img_size // 3
        block_w = self.img_size // 3
        n_bins = 9
        features = []
        for bi in range(3):
            for bj in range(3):
                y0, y1 = bi * block_h, (bi + 1) * block_h
                x0, x1 = bj * block_w, (bj + 1) * block_w
                m_block = magnitude[y0:y1, x0:x1]
                a_block = angle[y0:y1, x0:x1]
                hist = np.zeros(n_bins, dtype=np.float32)
                bin_idx = (a_block / 20).astype(int) % n_bins
                np.add.at(hist, bin_idx.flatten(), m_block.flatten())
                hist /= (hist.sum() + 1e-6)
                features.append(hist)
        return np.concatenate(features)   # (81,)

    # ── Feature 4: FFT Frequency Profile (32 dims) ────────────────────────

    def _fft_features(self, img: np.ndarray) -> np.ndarray:
        """
        Radial FFT energy profile in 32 frequency bands.

        Desert:   peaks at low/medium frequency (dune periodicity ~10-30px)
        Mountain: broad spectrum (random rock texture)
        Forest:   medium frequency peak (tree crown spacing ~15-25px)
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        power = np.log1p(np.abs(fft_shift)**2)

        # Radial binning
        h, w = power.shape
        cy, cx = h // 2, w // 2
        ys = np.arange(h) - cy
        xs = np.arange(w) - cx
        xg, yg = np.meshgrid(xs, ys)
        radius = np.sqrt(xg**2 + yg**2)

        max_r = min(cy, cx)
        n_bins = 32
        bin_edges = np.linspace(0, max_r, n_bins + 1)
        radial_profile = np.zeros(n_bins, dtype=np.float32)
        for k in range(n_bins):
            mask = (radius >= bin_edges[k]) & (radius < bin_edges[k + 1])
            if mask.sum() > 0:
                radial_profile[k] = power[mask].mean()
        radial_profile /= (radial_profile.sum() + 1e-6)
        return radial_profile   # (32,)

    # ── Feature 5: GLCM Texture Statistics (16 dims) ──────────────────────

    def _glcm_features(self, img: np.ndarray) -> np.ndarray:
        """
        Gray-Level Co-occurrence Matrix statistics at 4 directions × 4 stats.
        Stats: contrast, correlation, energy, entropy → 16 dims.

        Captures regularity (desert ripples), roughness (mountain rock),
        and density (forest canopy).
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Quantize to 32 levels for speed
        gray_q = (gray // 8).astype(np.uint8)
        levels = 32

        # 4 directions: 0°, 45°, 90°, 135°
        offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
        features = []

        for dy, dx in offsets:
            glcm = np.zeros((levels, levels), dtype=np.float32)
            h, w = gray_q.shape
            # Slice pairs
            if dy >= 0 and dx >= 0:
                i_src = gray_q[:h-dy if dy>0 else h, :w-dx if dx>0 else w]
                j_src = gray_q[dy:, dx:] if dy>0 or dx>0 else gray_q
            else:
                i_src = gray_q[-dy:, :w-dx if dx>0 else w]
                j_src = gray_q[:h+dy, dx:]
            # Ensure same shape
            min_h = min(i_src.shape[0], j_src.shape[0])
            min_w = min(i_src.shape[1], j_src.shape[1])
            i_src = i_src[:min_h, :min_w]
            j_src = j_src[:min_h, :min_w]

            np.add.at(glcm, (i_src.flatten(), j_src.flatten()), 1)
            glcm += glcm.T   # symmetrize
            glcm /= (glcm.sum() + 1e-6)

            # Indices for statistics
            i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels),
                                        indexing='ij')
            # Contrast
            contrast = float(np.sum(glcm * (i_idx - j_idx)**2))
            # Correlation
            mu_i = float(np.sum(i_idx * glcm))
            mu_j = float(np.sum(j_idx * glcm))
            sig_i = float(np.sqrt(np.sum(glcm * (i_idx - mu_i)**2) + 1e-6))
            sig_j = float(np.sqrt(np.sum(glcm * (j_idx - mu_j)**2) + 1e-6))
            correlation = float(np.sum(glcm * (i_idx - mu_i) * (j_idx - mu_j))
                                / (sig_i * sig_j))
            # Energy (angular second moment)
            energy = float(np.sum(glcm**2))
            # Entropy
            eps = 1e-10
            entropy = float(-np.sum(glcm * np.log2(glcm + eps)))

            features.extend([contrast / levels**2,   # normalize
                              np.clip(correlation, -1, 1),
                              energy,
                              entropy / np.log2(levels**2 + 1)])

        return np.array(features, dtype=np.float32)   # (16,)

    # ── Feature 6: Spatial Pyramid Pooling (20 dims) ──────────────────────

    def _spatial_pyramid(self, img: np.ndarray) -> np.ndarray:
        """
        Spatial pyramid: mean color at 1×1, 2×2, 1×4 grids → coarse layout.
        Captures whether green is top/bottom (forest canopy vs ground).
        Only green channel (most discriminative for terrain).
        20 dims: 1 + 4 + (4×4=16) ... trimmed to 20 total.

        Layout: 1 (global) + 4 (2×2) + 15 (trimmed 4×4) = 20
        """
        green = img[:, :, 1].astype(np.float32) / 255.0
        features = []
        # Level 0: global mean
        features.append(float(green.mean()))
        # Level 1: 2×2
        h, w = green.shape
        for bi in range(2):
            for bj in range(2):
                y0, y1 = bi*h//2, (bi+1)*h//2
                x0, x1 = bj*w//2, (bj+1)*w//2
                features.append(float(green[y0:y1, x0:x1].mean()))
        # Level 2: 4×4 (16 cells → take first 15 to hit 20 total)
        for bi in range(4):
            for bj in range(4):
                if len(features) >= 20:
                    break
                y0, y1 = bi*h//4, (bi+1)*h//4
                x0, x1 = bj*w//4, (bj+1)*w//4
                features.append(float(green[y0:y1, x0:x1].mean()))
        return np.array(features[:20], dtype=np.float32)   # (20,)

    # ── LBP table builder (static, called once at init) ───────────────────

    @staticmethod
    def feature_names() -> list:
        """Return human-readable names for each feature group."""
        return [
            f"color_hsv_{i}" for i in range(48)
        ] + [
            f"lbp_{i}" for i in range(59)
        ] + [
            f"hog_b{b}_o{o}" for b in range(9) for o in range(9)
        ] + [
            f"fft_r{i}" for i in range(32)
        ] + [
            f"glcm_d{d}_{s}" for d in range(4)
            for s in ["contrast", "corr", "energy", "entropy"]
        ] + [
            f"spp_{i}" for i in range(20)
        ]