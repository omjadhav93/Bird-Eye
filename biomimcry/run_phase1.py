"""
run_phase1.py — Phase 1 Pipeline Runner

Executes the complete Phase 1 workflow:
  Step 1: Fetch / synthesize Movebank telemetry (9 combinations)
  Step 2: SLEAP extraction — filter, upsample, segment cycles
  Step 3: Build species YAML profiles (DMP fitting)
  Step 4: Validate DMP playback — generate reports + plots

Run from biomimicry/ directory:
  cd Bird-Eye/biomimicry
  python run_phase1.py
"""

import os
import sys
import time

# Make sure local imports work regardless of working dir
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from movebank_fetch import fetch_all
from sleap_extractor import extract_all
from pattern_library import build_all
from validate_playback import validate_all


def run_pipeline():
    t0 = time.time()

    print("\n" + "━" * 60)
    print("  BIRD-EYE   Phase 1 — Pattern Library")
    print("  3 species × 3 terrains = 9 DMP profiles")
    print("━" * 60)

    # ── Step 1: Telemetry ────────────────────────────────────────────────
    print("\n[Step 1/4] Fetching Movebank telemetry...")
    fetch_all(output_dir="data/raw")

    # ── Step 2: SLEAP extraction ─────────────────────────────────────────
    print("\n[Step 2/4] SLEAP wing-cycle extraction...")
    extract_all(raw_dir="data/raw", processed_dir="data/processed")

    # ── Step 3: Pattern library ──────────────────────────────────────────
    print("\n[Step 3/4] Fitting DMPs & building species profiles...")
    profiles = build_all(
        processed_dir="data/processed",
        profiles_dir="species_profiles",
    )

    # ── Step 4: Validation ───────────────────────────────────────────────
    print("\n[Step 4/4] Validating DMP playback quality...")
    report = validate_all(
        processed_dir="data/processed",
        profiles_dir="species_profiles",
        plots_dir="validation/plots",
    )

    elapsed = time.time() - t0
    summary = report.get("_summary", {})

    print(f"\n{'━'*60}")
    print(f"  Phase 1 Complete  ({elapsed:.1f}s)")
    print(f"  Profiles:  {len(profiles)}")
    print(f"  Passed:    {summary.get('passed', '?')}/{summary.get('total', '?')}"
          f"  ({summary.get('pass_rate', '?')})")
    print(f"  Plots:     validation/plots/")
    print(f"  Profiles:  species_profiles/")
    print(f"  Report:    validation/report.yaml")
    print(f"{'━'*60}\n")

    return report


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run_pipeline()
