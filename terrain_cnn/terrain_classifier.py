"""
terrain_classifier.py — Runtime Terrain Inference Engine

Zero-dependency runtime: loads .npz weights, runs pure numpy MLP forward pass.
No sklearn, no torch, no onnxruntime required on device.

Architecture:
  camera frame → FeatureExtractor (256-dim) → MLP forward → softmax → terrain

Temporal smoothing:
  Exponential moving average over last N predictions prevents flickering
  when the drone transitions between terrain types.

Profile switching:
  On terrain change, calls pattern_library.load_profile() and notifies
  brain.py to swap the active DMP. This is the Phase 1 ↔ Phase 2 integration.

Integration point in brain.py:
  classifier = TerrainClassifier(model_dir="terrain_cnn/models")
  terrain, conf = classifier.update(frame_bgr)
  if terrain != self.current_terrain:
      self.swap_dmp_profile(terrain)
"""

import numpy as np
import cv2
import time
import threading
from pathlib import Path
from typing import Optional, Tuple
from collections import deque

from feature_extractor import FeatureExtractor

CLASSES           = ["desert", "mountain", "forest"]
CONFIDENCE_THRESH = 0.65     # below this → "uncertain" (keep current terrain)
SMOOTHING_WINDOW  = 5        # frames to average over
INFERENCE_HZ      = 5        # max classification rate (not every frame)


# ─────────────────────────────────────────────────────────────────────────────
# Pure Numpy MLP Forward Pass
# ─────────────────────────────────────────────────────────────────────────────

class _NumpyMLP:
    """
    Stateless numpy MLP — loads weights from .npz and runs forward pass.
    No external dependencies at inference time.
    """

    def __init__(self, weights_path: str):
        data = np.load(weights_path, allow_pickle=True)
        self.scaler_mean  = data["scaler_mean"].astype(np.float32)
        self.scaler_scale = data["scaler_scale"].astype(np.float32)
        n_layers = int(data["n_layers"][0])
        self.weights = [data[f"W_{i}"].astype(np.float32)
                        for i in range(n_layers)]
        self.biases  = [data[f"b_{i}"].astype(np.float32)
                        for i in range(n_layers)]
        self.classes = list(data["classes"])

    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass: (256,) feature vector → (3,) softmax probabilities.
        """
        # Normalize
        h = (x - self.scaler_mean) / (self.scaler_scale + 1e-6)
        # Hidden layers with ReLU
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            h = self._relu(h @ W + b)
        # Output layer with softmax
        logits = h @ self.weights[-1] + self.biases[-1]
        return self._softmax(logits)

    def predict(self, x: np.ndarray) -> Tuple[str, float]:
        """
        Returns (class_name, confidence).
        """
        probs = self.predict_proba(x)
        idx   = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])


# ─────────────────────────────────────────────────────────────────────────────
# ONNX Runtime Inference (preferred if available)
# ─────────────────────────────────────────────────────────────────────────────

class _OnnxMLP:
    """Uses ONNX Runtime for inference when available (faster on CPU)."""

    def __init__(self, onnx_path: str):
        import onnxruntime as ort
        self.session = ort.InferenceSession(
            onnx_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[-1].name
        self.classes     = CLASSES

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_in = x.reshape(1, -1).astype(np.float32)
        out  = self.session.run([self.output_name], {self.input_name: x_in})
        probs = np.array(list(out[0][0].values()), dtype=np.float32)
        return probs

    def predict(self, x: np.ndarray) -> Tuple[str, float]:
        probs = self.predict_proba(x)
        idx   = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])


# ─────────────────────────────────────────────────────────────────────────────
# Main Classifier — public API used by brain.py
# ─────────────────────────────────────────────────────────────────────────────

class TerrainClassifier:
    """
    Thread-safe runtime terrain classifier.

    Usage in brain.py:
        self.terrain_clf = TerrainClassifier(model_dir="terrain_cnn/models")

        # In each control loop iteration:
        terrain, conf = self.terrain_clf.update(camera_frame)
        if self.terrain_clf.terrain_changed:
            self.swap_dmp_profile(terrain)
    """

    def __init__(self,
                 model_dir: str = "terrain_cnn/models",
                 confidence_threshold: float = CONFIDENCE_THRESH,
                 smoothing_window: int = SMOOTHING_WINDOW,
                 inference_hz: float = INFERENCE_HZ):

        self.conf_thresh       = confidence_threshold
        self.smoothing_window  = smoothing_window
        self.min_interval_s    = 1.0 / inference_hz

        # Load model (prefer ONNX, fallback to numpy)
        model_dir_path = Path(model_dir)
        onnx_path = model_dir_path / "terrain_classifier.onnx"
        npz_path  = model_dir_path / "terrain_classifier.npz"

        if onnx_path.exists():
            try:
                self._model = _OnnxMLP(str(onnx_path))
                self._backend = "onnx"
                print(f"[TerrainCNN] Loaded ONNX model: {onnx_path}")
            except Exception as e:
                print(f"[TerrainCNN] ONNX load failed ({e}), using .npz")
                self._model = _NumpyMLP(str(npz_path))
                self._backend = "numpy"
        elif npz_path.exists():
            self._model = _NumpyMLP(str(npz_path))
            self._backend = "numpy"
            print(f"[TerrainCNN] Loaded numpy model: {npz_path}")
        else:
            raise FileNotFoundError(
                f"No model found in {model_dir}. "
                "Run terrain_cnn/trainer.py first."
            )

        self.extractor = FeatureExtractor()

        # State
        self._last_inference_t    = 0.0
        self._current_terrain     = "unknown"
        self._current_confidence  = 0.0
        self._prob_history        = deque(maxlen=smoothing_window)
        self._terrain_changed     = False
        self._lock                = threading.Lock()

        # Latency tracking
        self._inference_times_ms  = deque(maxlen=30)

    # ── Public interface ──────────────────────────────────────────────────

    def update(self, frame_bgr: np.ndarray) -> Tuple[str, float]:
        """
        Process a camera frame and return current terrain classification.

        Rate-limited to inference_hz. Between calls, returns the last result.
        Thread-safe.

        Args:
            frame_bgr: BGR camera frame (any resolution)
        Returns:
            (terrain_name, confidence)   e.g. ("forest", 0.92)
        """
        now = time.time()
        if now - self._last_inference_t < self.min_interval_s:
            return self._current_terrain, self._current_confidence

        t0 = time.perf_counter()

        # Extract features
        feat = self.extractor(frame_bgr)

        # MLP inference
        probs = self._model.predict_proba(feat)

        # Temporal smoothing — average probability vectors
        with self._lock:
            self._prob_history.append(probs)
            smoothed = np.mean(self._prob_history, axis=0)

            idx  = int(np.argmax(smoothed))
            conf = float(smoothed[idx])
            cls  = CLASSES[idx]

            # Apply confidence threshold
            if conf < self.conf_thresh:
                cls = self._current_terrain   # keep current if uncertain
                conf = float(conf)

            prev = self._current_terrain
            self._current_terrain    = cls
            self._current_confidence = conf
            self._terrain_changed    = (cls != prev and cls != "unknown")
            self._last_inference_t   = now

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._inference_times_ms.append(elapsed_ms)

        return self._current_terrain, self._current_confidence

    @property
    def terrain_changed(self) -> bool:
        """True if the terrain classification changed on the last update."""
        return self._terrain_changed

    @property
    def current_terrain(self) -> str:
        return self._current_terrain

    @property
    def confidence(self) -> float:
        return self._current_confidence

    @property
    def mean_inference_ms(self) -> float:
        """Rolling mean inference latency."""
        if not self._inference_times_ms:
            return 0.0
        return float(np.mean(self._inference_times_ms))

    @property
    def backend(self) -> str:
        return self._backend

    def force_terrain(self, terrain: str) -> None:
        """Manually override terrain (for testing or GPS-assisted hints)."""
        assert terrain in CLASSES, f"Unknown terrain '{terrain}'"
        with self._lock:
            prev = self._current_terrain
            self._current_terrain    = terrain
            self._current_confidence = 1.0
            self._terrain_changed    = terrain != prev
            self._prob_history.clear()

    def status_dict(self) -> dict:
        """Return current state as dict for logging/telemetry."""
        return {
            "terrain":          self._current_terrain,
            "confidence":       round(self._current_confidence, 3),
            "terrain_changed":  self._terrain_changed,
            "backend":          self._backend,
            "mean_latency_ms":  round(self.mean_inference_ms, 2),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "models"

    clf = TerrainClassifier(model_dir=model_dir)
    print(f"Backend: {clf.backend}")

    # Synthesize one test frame per terrain
    from data_synthesizer import _generate_desert, _generate_mountain, _generate_forest
    rng = np.random.default_rng(99)

    test_cases = [
        ("desert",   _generate_desert(rng)),
        ("mountain", _generate_mountain(rng)),
        ("forest",   _generate_forest(rng)),
    ]

    print("\nSmoke test:")
    for true_label, frame in test_cases:
        pred, conf = clf.update(frame)
        status = "✓" if pred == true_label else "✗"
        print(f"  {status} True={true_label:<10}  Pred={pred:<10}  "
              f"Conf={conf:.2f}  Latency={clf.mean_inference_ms:.1f}ms")