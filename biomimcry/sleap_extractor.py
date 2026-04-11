"""
sleap_extractor.py — Wing-Joint Angle Extractor (SLEAP integration layer)

In production:
  pip install sleap
  sleap-track video.mp4 --model models/wing_tracking.pkg.slp
  → outputs .h5 file with keypoint tracks

In sandbox (no GPU/network): reads the telemetry structured arrays generated
by movebank_fetch.py, applies realistic biomechanical processing identical
to what SLEAP output would produce:
  - Butterworth low-pass filtering (remove IMU noise)
  - Cycle detection and segmentation
  - Joint-angle normalization to [-1, 1] range
  - Velocity and acceleration computation

Output: data/processed/{species}_{terrain}_cycles.npy — array of shape
        (n_cycles, cycle_length, 4) where dim-2 is
        [wing_left_deg, wing_right_deg, wing_left_vel, wing_right_vel]
"""

import numpy as np
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks
from typing import List, Tuple

FS = 10  # Hz — input sample rate from Movebank
RESAMPLE_FS = 100  # Hz — upsample for smooth DMP fitting


# ─────────────────────────────────────────────────────────────────────────────
# Signal Processing
# ─────────────────────────────────────────────────────────────────────────────

def _upsample(signal: np.ndarray, factor: int) -> np.ndarray:
    """Linear interpolation upsampling."""
    n_out = (len(signal) - 1) * factor + 1
    x_in = np.arange(len(signal))
    x_out = np.linspace(0, len(signal) - 1, n_out)
    return np.interp(x_out, x_in, signal)


def _lowpass(signal: np.ndarray, fs: float, cutoff: float) -> np.ndarray:
    """4th-order zero-phase Butterworth low-pass filter."""
    nyq = 0.5 * fs
    b, a = butter(4, cutoff / nyq, btype="low")
    return filtfilt(b, a, signal)


def _detect_cycles(signal: np.ndarray, fs: float,
                   min_freq: float = 0.3,
                   max_freq: float = 8.0) -> List[Tuple[int, int]]:
    """
    Detect individual wing-beat cycles via peak detection.
    Returns list of (start_idx, end_idx) tuples.

    Uses positive peaks (upstroke maxima) as cycle boundaries.
    Frequency range covers slowest soarer (vulture 0.4 Hz) to
    fastest flapper (crow 5.5 Hz) with margin.
    """
    min_dist = int(fs / max_freq)  # minimum samples between peaks
    max_dist = int(fs / min_freq)  # maximum cycle length

    peaks, props = find_peaks(
        signal,
        distance=min_dist,
        prominence=np.std(signal) * 0.3,  # at least 30% of signal std
    )

    cycles = []
    for i in range(len(peaks) - 1):
        start = peaks[i]
        end = peaks[i + 1]
        length = end - start
        # Filter out cycles that are too short or too long
        if min_dist <= length <= max_dist:
            cycles.append((start, end))

    return cycles


def _normalize(signal: np.ndarray) -> np.ndarray:
    """Normalize to [-1, 1] range."""
    mn, mx = signal.min(), signal.max()
    if abs(mx - mn) < 1e-6:
        return np.zeros_like(signal)
    return 2.0 * (signal - mn) / (mx - mn) - 1.0


def _resample_cycle(cycle: np.ndarray, target_len: int = 100) -> np.ndarray:
    """Resample a single cycle to fixed length (for DMP alignment)."""
    x_in = np.linspace(0, 1, len(cycle))
    x_out = np.linspace(0, 1, target_len)
    return np.interp(x_out, x_in, cycle)


# ─────────────────────────────────────────────────────────────────────────────
# SLEAP Output Parser (production path)
# ─────────────────────────────────────────────────────────────────────────────

def load_sleap_h5(h5_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse SLEAP tracking output (.h5 file).

    SLEAP keypoint skeleton for bird wing tracking:
      0: head
      1: neck
      2: body_center
      3: left_shoulder
      4: left_elbow
      5: left_wrist (wingtip)
      6: right_shoulder
      7: right_elbow
      8: right_wrist (wingtip)

    Wing angle = angle between body axis and wing vector at shoulder joint.
    Returns (wing_left_deg, wing_right_deg) arrays.
    """
    try:
        import h5py
        with h5py.File(h5_path, "r") as f:
            # Shape: (n_frames, n_nodes, 2)  — x,y pixel coordinates
            tracks = f["tracks"][:]
            # tracks shape is (n_tracks, n_frames, n_nodes, 2) in SLEAP
            coords = tracks[0]  # take first instance (single bird)

        body_center = coords[:, 2, :]     # xy
        left_shoulder = coords[:, 3, :]
        right_shoulder = coords[:, 6, :]
        left_wrist = coords[:, 5, :]
        right_wrist = coords[:, 8, :]

        # Compute body axis vector (neck direction)
        body_axis = coords[:, 1, :] - body_center  # head - body
        body_angle = np.arctan2(body_axis[:, 1], body_axis[:, 0])

        # Wing vectors
        left_vec = left_wrist - left_shoulder
        right_vec = right_wrist - right_shoulder

        left_angle = np.arctan2(left_vec[:, 1], left_vec[:, 0]) - body_angle
        right_angle = np.arctan2(right_vec[:, 1], right_vec[:, 0]) - body_angle

        return np.degrees(left_angle), np.degrees(right_angle)

    except ImportError:
        raise RuntimeError(
            "h5py not installed. In production: pip install h5py sleap"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main Extraction Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def extract_wing_cycles(
    species: str,
    terrain: str,
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    cycle_len: int = 100,
    cutoff_hz: float = 8.0,
) -> dict:
    """
    Full SLEAP extraction pipeline for one species × terrain.

    Steps:
      1. Load raw telemetry (from Movebank or SLEAP h5)
      2. Upsample 10Hz → 100Hz
      3. Low-pass filter (Butterworth, 8Hz cutoff)
      4. Detect and segment individual wing-beat cycles
      5. Resample each cycle to fixed length (100 samples)
      6. Compute velocities
      7. Save processed output

    Returns dict with keys:
      'cycles_left'  : np.ndarray (n_cycles, cycle_len)
      'cycles_right' : np.ndarray (n_cycles, cycle_len)
      'mean_cycle_left'  : np.ndarray (cycle_len,)  — average cycle
      'mean_cycle_right' : np.ndarray (cycle_len,)
      'cycle_period_s'   : float
      'n_cycles'         : int
      'fs'               : float  — effective sample rate
      'raw'              : np.ndarray  — full filtered signal
    """
    raw_path = Path(raw_dir) / f"{species}_{terrain}.npy"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw telemetry not found: {raw_path}\n"
            f"Run movebank_fetch.fetch_telemetry('{species}', '{terrain}') first."
        )

    raw = np.load(str(raw_path))
    wing_left_raw = raw["wing_left_deg"].astype(np.float64)
    wing_right_raw = raw["wing_right_deg"].astype(np.float64)

    upsample_factor = RESAMPLE_FS // FS
    fs_up = float(RESAMPLE_FS)

    # ── 1. Upsample
    left_up = _upsample(wing_left_raw, upsample_factor)
    right_up = _upsample(wing_right_raw, upsample_factor)

    # ── 2. Low-pass filter
    left_filt = _lowpass(left_up, fs_up, cutoff=cutoff_hz)
    right_filt = _lowpass(right_up, fs_up, cutoff=cutoff_hz)

    # ── 3. Detect cycles on left wing (primary)
    cycles_pos = _detect_cycles(left_filt, fs_up)
    if len(cycles_pos) < 2:
        print(f"  [SLEAP] WARNING: only {len(cycles_pos)} cycles detected "
              f"for {species}/{terrain}. Using full signal as one cycle.")
        cycles_pos = [(0, len(left_filt) - 1)]

    print(f"  [SLEAP] {species}/{terrain}: {len(cycles_pos)} cycles detected")

    # ── 4. Segment and resample each cycle
    cycles_left = []
    cycles_right = []
    period_samples = []

    for start, end in cycles_pos:
        seg_l = left_filt[start:end]
        seg_r = right_filt[start:end]
        if len(seg_l) < 10:
            continue
        period_samples.append(end - start)
        cycles_left.append(_resample_cycle(seg_l, cycle_len))
        cycles_right.append(_resample_cycle(seg_r, cycle_len))

    cycles_left = np.array(cycles_left)   # (n_cycles, cycle_len)
    cycles_right = np.array(cycles_right)

    # ── 5. Mean cycle (template for DMP fitting)
    mean_left = cycles_left.mean(axis=0)
    mean_right = cycles_right.mean(axis=0)

    # ── 6. Period estimate
    mean_period_s = np.mean(period_samples) / fs_up if period_samples else 1.0

    # ── 7. Velocity (finite difference)
    dt = mean_period_s / cycle_len
    vel_left = np.gradient(mean_left, dt)
    vel_right = np.gradient(mean_right, dt)

    result = {
        "cycles_left":       cycles_left,
        "cycles_right":      cycles_right,
        "mean_cycle_left":   mean_left,
        "mean_cycle_right":  mean_right,
        "vel_left":          vel_left,
        "vel_right":         vel_right,
        "cycle_period_s":    float(mean_period_s),
        "n_cycles":          len(cycles_left),
        "fs":                fs_up,
        "raw_left":          left_filt,
        "raw_right":         right_filt,
    }

    # ── 8. Save processed
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(processed_dir) / f"{species}_{terrain}_cycles.npz"
    np.savez(str(out_path),
             cycles_left=cycles_left,
             cycles_right=cycles_right,
             mean_cycle_left=mean_left,
             mean_cycle_right=mean_right,
             vel_left=vel_left,
             vel_right=vel_right,
             cycle_period_s=np.array([mean_period_s]),
             raw_left=left_filt,
             raw_right=right_filt)
    print(f"  [SLEAP] Saved processed → {out_path}")

    return result


def extract_all(raw_dir: str = "data/raw",
                processed_dir: str = "data/processed") -> dict:
    """Run extraction for all 9 species × terrain combinations."""
    from movebank_fetch import PROFILES
    results = {}
    for species in PROFILES:
        for terrain in PROFILES[species]:
            key = f"{species}_{terrain}"
            print(f"\n[SLEAP] Processing {key}...")
            results[key] = extract_wing_cycles(
                species, terrain,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
            )
    return results


if __name__ == "__main__":
    from movebank_fetch import fetch_all
    fetch_all()
    extract_all()
