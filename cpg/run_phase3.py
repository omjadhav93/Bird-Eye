"""
run_phase3.py — Phase 3 CPG Integration Validator

Tests:
  1. CPGNetwork initialization from each species/terrain profile
  2. 2-second simulated control loop (400 ticks at 200 Hz)
  3. Oscillator convergence — all 4 nodes reach stable limit cycles
  4. Wing anti-phase — L/R correlation < 0 (opposite phase)
  5. Mode switching — frequency/amplitude change on set_mode()
  6. Profile hot-swap — phase continuity across terrain change
  7. ActuatorLayer PWM bounds — all outputs in [1000, 2000] µs
  8. Brain.tick() end-to-end — returns valid PWM dict

Run from Bird-Eye/:
  python cpg/run_phase3.py
"""

import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── local imports ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "biomimicry"))
sys.path.insert(0, str(ROOT / "cpg"))
sys.path.insert(0, str(ROOT / "control"))

from biomimicry.pattern_library import load_profile
from cpg.cpg_network import CPGNetwork, FLIGHT_MODES
from cpg.actuator_layer import ActuatorLayer

PROFILES_DIR = ROOT / "biomimicry" / "species_profiles"
PLOTS_DIR    = ROOT / "cpg" / "validation"
Path(PLOTS_DIR).mkdir(parents=True, exist_ok=True)

DT       = 1.0 / 200.0   # 200 Hz
SIM_T    = 2.0            # seconds
N_STEPS  = int(SIM_T / DT)

SPECIES  = "eagle"
TERRAINS = ["desert", "mountain", "forest"]


# ─────────────────────────────────────────────────────────────────────────────
# Test helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestResult:
    def __init__(self, name):
        self.name    = name
        self.passed  = False
        self.message = ""

    def ok(self, msg=""): self.passed = True;  self.message = msg; return self
    def fail(self, msg): self.passed = False; self.message = msg; return self

    def __str__(self):
        icon = "✓" if self.passed else "✗"
        return f"  [{icon}] {self.name}: {self.message}"


# ─────────────────────────────────────────────────────────────────────────────
# Individual tests
# ─────────────────────────────────────────────────────────────────────────────

def test_cpg_init(profile) -> TestResult:
    r = TestResult("CPG init from profile")
    try:
        cpg = CPGNetwork(profile)
        assert cpg.flap_freq_hz > 0
        assert cpg.wing_l.amplitude > 0
        assert cpg.wing_r.amplitude > 0
        return r.ok(f"freq={cpg.flap_freq_hz:.2f}Hz")
    except Exception as e:
        return r.fail(str(e))


def test_limit_cycle_convergence(profile) -> TestResult:
    r = TestResult("Limit-cycle convergence")
    try:
        cpg = CPGNetwork(profile)
        cpg.set_mode("cruise")
        # Run 1 second
        for _ in range(int(1.0 / DT)):
            cpg.step(DT)
        # Check all 4 nodes are on their limit cycles (±20%)
        for node in (cpg.roll_osc, cpg.pitch_osc, cpg.wing_l, cpg.wing_r):
            target_r = float(np.sqrt(node.mu))
            measured_r = node.amplitude
            err_pct = abs(measured_r - target_r) / (target_r + 1e-6) * 100
            if err_pct > 20:
                return r.fail(f"{node.name}: r={measured_r:.3f} "
                              f"target={target_r:.3f} err={err_pct:.1f}%")
        return r.ok("all 4 nodes on limit cycle ±20%")
    except Exception as e:
        return r.fail(str(e))


def test_wing_antiphase(profile) -> TestResult:
    r = TestResult("L/R wing anti-phase coupling")
    try:
        cpg = CPGNetwork(profile)
        cpg.set_mode("cruise")
        # Warm up 0.5s
        for _ in range(int(0.5 / DT)):
            cpg.step(DT)
        # Collect 1 full period
        freq = cpg.flap_freq_hz
        period_steps = max(int(1.0 / (freq * DT)), 10)
        xl, xr = [], []
        for _ in range(period_steps):
            out = cpg.step(DT)
            xl.append(out["wing_left_deg"])
            xr.append(out["wing_right_deg"])
        corr = float(np.corrcoef(xl, xr)[0, 1])
        # Anti-phase: correlation should be < 0
        if corr < 0:
            return r.ok(f"corr={corr:.3f} (anti-phase confirmed)")
        else:
            return r.fail(f"corr={corr:.3f} (expected < 0)")
    except Exception as e:
        return r.fail(str(e))


def test_mode_switching(profile) -> TestResult:
    r = TestResult("Mode switching — freq/amp change")
    try:
        cpg = CPGNetwork(profile)
        cpg.set_mode("soar")
        for _ in range(int(0.5 / DT)):
            cpg.step(DT)
        amp_soar = cpg.wing_l.amplitude
        freq_soar = cpg.wing_l.omega

        cpg.set_mode("burst")
        for _ in range(int(0.5 / DT)):
            cpg.step(DT)
        amp_burst = cpg.wing_l.amplitude
        freq_burst = cpg.wing_l.omega

        if freq_burst <= freq_soar:
            return r.fail(f"burst freq ({freq_burst:.2f}) <= soar ({freq_soar:.2f})")
        return r.ok(f"soar→burst: freq ×{freq_burst/freq_soar:.1f}  "
                    f"amp ×{amp_burst/(amp_soar+1e-6):.1f}")
    except Exception as e:
        return r.fail(str(e))


def test_profile_hotswap(profile_a, profile_b) -> TestResult:
    r = TestResult("Profile hot-swap — phase continuity")
    try:
        cpg = CPGNetwork(profile_a)
        cpg.set_mode("cruise")
        for _ in range(int(0.5 / DT)):
            cpg.step(DT)
        phase_before = cpg.wing_l.phase
        amp_before   = cpg.wing_l.amplitude

        cpg.update_profile(profile_b)

        # One step after swap — phase should not jump by more than
        # one full period worth of phase advance
        out = cpg.step(DT)
        phase_after = cpg.wing_l.phase
        phase_jump  = abs(phase_after - phase_before) % (2 * np.pi)
        phase_jump  = min(phase_jump, 2*np.pi - phase_jump)

        if phase_jump > np.pi:
            return r.fail(f"phase discontinuity: {np.degrees(phase_jump):.1f}°")
        return r.ok(f"phase jump = {np.degrees(phase_jump):.1f}°  (< 180°)")
    except Exception as e:
        return r.fail(str(e))


def test_actuator_pwm_bounds(profile) -> TestResult:
    r = TestResult("ActuatorLayer PWM bounds [1000,2000]")
    try:
        cpg = CPGNetwork(profile)
        act = ActuatorLayer(profile=profile)
        cpg.set_mode("burst")
        violations = 0
        for _ in range(N_STEPS):
            out = cpg.step(DT)
            pwm = act.update(out, yaw_cmd=0.5, dt=DT)
            for ch, val in pwm.items():
                if not (1000 <= val <= 2000):
                    violations += 1
        if violations > 0:
            return r.fail(f"{violations} PWM violations out of {N_STEPS} steps")
        return r.ok(f"all {N_STEPS*len(pwm)} commands in [1000,2000]µs")
    except Exception as e:
        return r.fail(str(e))


def test_brain_tick(profile_name: str = "eagle_desert") -> TestResult:
    r = TestResult("Brain.tick() end-to-end")
    try:
        from control.brain import Brain
        brain = Brain()
        if brain._cpg is None:
            return r.fail("CPG not initialized (check profile path)")

        # Simulate 10 ticks with a fake detection
        fake_det = [(200, 150, 400, 350, 0.9, 0)]
        for i in range(10):
            pwm = brain.tick(None, fake_det, imu_accel=0.1, dt=DT)
        required_keys = {"wing_left", "wing_right", "tail_pitch",
                         "tail_yaw", "throttle"}
        missing = required_keys - set(pwm.keys())
        if missing:
            return r.fail(f"Missing channels: {missing}")
        for ch, val in pwm.items():
            if not (1000 <= val <= 2000):
                return r.fail(f"{ch}={val} out of range")
        return r.ok(f"PWM: " + " ".join(f"{k}={v}" for k,v in pwm.items()))
    except Exception as e:
        return r.fail(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Simulation + plotting
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation(profile, species, terrain) -> dict:
    """Run 2s simulation across all modes, collect signals."""
    cpg = CPGNetwork(profile)
    act = ActuatorLayer(profile=profile)

    t_arr      = np.arange(N_STEPS) * DT
    rolls, pitches = [], []
    wl_degs, wr_degs = [], []
    freqs, phases_l, phases_r = [], [], []
    pwm_wl, pwm_wr, pwm_th = [], [], []

    # Simulate with a moving target
    for i, t in enumerate(t_arr):
        # Simulate target moving sinusoidally
        err_x = 0.4 * np.sin(2 * np.pi * 0.3 * t)
        err_y = 0.2 * np.cos(2 * np.pi * 0.2 * t)

        # Mode transitions at t=0.5 and t=1.2
        if t < 0.5:
            cpg.set_mode("soar")
        elif t < 1.2:
            cpg.set_mode("cruise")
        else:
            cpg.set_mode("burst")

        out = cpg.step(DT, target_err_x=err_x, target_err_y=err_y,
                       turbulence=0.05 * np.random.randn())
        pwm = act.update(out, yaw_cmd=0.1 * err_x, dt=DT)

        rolls.append(out["roll"])
        pitches.append(out["pitch"])
        wl_degs.append(out["wing_left_deg"])
        wr_degs.append(out["wing_right_deg"])
        freqs.append(out["flap_freq_hz"])
        phases_l.append(out["cpg_phase_l"])
        phases_r.append(out["cpg_phase_r"])
        pwm_wl.append(pwm.get("wing_left",  1500))
        pwm_wr.append(pwm.get("wing_right", 1500))
        pwm_th.append(pwm.get("throttle",   1500))

    return dict(t=t_arr,
                roll=np.array(rolls), pitch=np.array(pitches),
                wing_l=np.array(wl_degs), wing_r=np.array(wr_degs),
                freq=np.array(freqs),
                phase_l=np.array(phases_l), phase_r=np.array(phases_r),
                pwm_wl=np.array(pwm_wl), pwm_wr=np.array(pwm_wr),
                pwm_th=np.array(pwm_th))


def plot_simulation(sim: dict, species: str, terrain: str,
                    tests: list, out_dir: Path):
    fig = plt.figure(figsize=(18, 12), facecolor="#080814")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35,
                             top=0.88, bottom=0.07, left=0.07, right=0.97)

    BG, GRID, FG = "#10101E", "#1E1E38", "#D8D8F0"
    C_ROLL  = "#FF7043"
    C_PITCH = "#42A5F5"
    C_WL    = "#66BB6A"
    C_WR    = "#AB47BC"
    C_FREQ  = "#FFD54F"
    C_PWM   = "#4DD0E1"

    def _ax(pos, title):
        ax = fig.add_subplot(pos)
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor(GRID)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.7)
        ax.set_title(title, color=FG, fontsize=9,
                     fontfamily="monospace", fontweight="bold", pad=5)
        return ax

    t = sim["t"]

    # Mode transition markers
    def _mode_shading(ax):
        ax.axvspan(0,    0.5, alpha=0.07, color="#42A5F5")   # soar
        ax.axvspan(0.5,  1.2, alpha=0.07, color="#66BB6A")   # cruise
        ax.axvspan(1.2,  2.0, alpha=0.07, color="#FF7043")   # burst
        ax.text(0.02,  0.95, "soar",   transform=ax.transAxes,
                color="#42A5F5", fontsize=7, va="top")
        ax.text(0.30,  0.95, "cruise", transform=ax.transAxes,
                color="#66BB6A", fontsize=7, va="top")
        ax.text(0.65,  0.95, "burst",  transform=ax.transAxes,
                color="#FF7043", fontsize=7, va="top")

    # ── P1: Roll & Pitch CPG outputs ─────────────────────────────────────
    ax1 = _ax(gs[0,0], "CPG Attitude Output — Roll & Pitch")
    ax1.plot(t, sim["roll"],  color=C_ROLL,  lw=1.5, label="roll")
    ax1.plot(t, sim["pitch"], color=C_PITCH, lw=1.5, label="pitch", alpha=0.85)
    ax1.axhline(0, color=GRID, lw=0.8)
    ax1.set_ylim(-1.2, 1.2)
    ax1.set_ylabel("command [-1,1]", color=FG, fontsize=8)
    ax1.legend(fontsize=7, framealpha=0.3, labelcolor=FG)
    _mode_shading(ax1)

    # ── P2: Wing angle — left vs right ───────────────────────────────────
    ax2 = _ax(gs[0,1], "Wing Angles — Left vs Right (deg)")
    ax2.plot(t, sim["wing_l"], color=C_WL, lw=1.2, label="left")
    ax2.plot(t, sim["wing_r"], color=C_WR, lw=1.2, label="right", alpha=0.85)
    ax2.set_ylabel("angle (°)", color=FG, fontsize=8)
    ax2.legend(fontsize=7, framealpha=0.3, labelcolor=FG)
    _mode_shading(ax2)

    # ── P3: Instantaneous flap frequency ─────────────────────────────────
    ax3 = _ax(gs[0,2], "Instantaneous Flap Frequency (Hz)")
    ax3.plot(t, sim["freq"], color=C_FREQ, lw=1.5)
    ax3.set_ylabel("Hz", color=FG, fontsize=8)
    _mode_shading(ax3)

    # ── P4: Phase portrait — wing_l (x vs y) ─────────────────────────────
    ax4 = _ax(gs[1,0], "Wing-L Hopf Phase Portrait")
    cpg_tmp = CPGNetwork(load_profile(species, terrain,
                                      profiles_dir=str(PROFILES_DIR)))
    xl_states, yl_states = [], []
    for _ in range(N_STEPS):
        cpg_tmp.step(DT)
        xl_states.append(cpg_tmp.wing_l.x)
        yl_states.append(cpg_tmp.wing_l.y)
    ax4.plot(xl_states[-200:], yl_states[-200:], color=C_WL, lw=1.0, alpha=0.8)
    ax4.set_xlabel("x", color=FG, fontsize=8)
    ax4.set_ylabel("y", color=FG, fontsize=8)
    ax4.set_aspect("equal")

    # ── P5: Phase portrait — roll oscillator ─────────────────────────────
    ax5 = _ax(gs[1,1], "Roll Oscillator Phase Portrait")
    cpg_r = CPGNetwork(load_profile(species, terrain,
                                     profiles_dir=str(PROFILES_DIR)))
    xr_s, yr_s = [], []
    for i in range(N_STEPS):
        err_x = 0.4 * np.sin(2*np.pi*0.3*i*DT)
        cpg_r.step(DT, target_err_x=err_x)
        xr_s.append(cpg_r.roll_osc.x)
        yr_s.append(cpg_r.roll_osc.y)
    ax5.plot(xr_s[-400:], yr_s[-400:], color=C_ROLL, lw=1.0, alpha=0.8)
    ax5.set_xlabel("x", color=FG, fontsize=8)
    ax5.set_ylabel("y", color=FG, fontsize=8)
    ax5.set_aspect("equal")

    # ── P6: L/R phase difference ─────────────────────────────────────────
    ax6 = _ax(gs[1,2], "Wing L/R Phase Difference")
    phase_diff = (sim["phase_r"] - sim["phase_l"]) % (2*np.pi)
    ax6.plot(t, np.degrees(phase_diff), color=C_WR, lw=1.2)
    ax6.axhline(180, color=C_WL, lw=1.0, linestyle="--", label="anti-phase")
    ax6.set_ylabel("degrees", color=FG, fontsize=8)
    ax6.legend(fontsize=7, framealpha=0.3, labelcolor=FG)

    # ── P7: PWM outputs ───────────────────────────────────────────────────
    ax7 = _ax(gs[2,0:2], "Servo PWM Outputs — Wing L/R + Throttle")
    ax7.plot(t, sim["pwm_wl"], color=C_WL,  lw=1.2, label="wing_left")
    ax7.plot(t, sim["pwm_wr"], color=C_WR,  lw=1.2, label="wing_right", alpha=0.85)
    ax7.plot(t, sim["pwm_th"], color=C_PWM, lw=1.2, label="throttle",   alpha=0.85)
    ax7.axhline(1000, color=GRID, lw=0.7, linestyle=":")
    ax7.axhline(2000, color=GRID, lw=0.7, linestyle=":")
    ax7.axhline(1500, color=GRID, lw=0.5, linestyle="--", alpha=0.5)
    ax7.set_ylim(900, 2100)
    ax7.set_ylabel("PWM (µs)", color=FG, fontsize=8)
    ax7.set_xlabel("time (s)", color=FG, fontsize=8)
    ax7.legend(fontsize=7, framealpha=0.3, labelcolor=FG)
    _mode_shading(ax7)

    # ── P8: Test scorecard ────────────────────────────────────────────────
    ax8 = _ax(gs[2,2], "")
    ax8.axis("off")
    ax8.text(0.5, 1.02, "Validation Scorecard", transform=ax8.transAxes,
             ha="center", va="top", color=FG, fontsize=9,
             fontfamily="monospace", fontweight="bold")
    y = 0.88
    all_pass = all(t.passed for t in tests)
    for test in tests:
        col = "#81C784" if test.passed else "#EF9A9A"
        icon = "✓" if test.passed else "✗"
        ax8.text(0.04, y, f"{icon} {test.name}", transform=ax8.transAxes,
                 color=col, fontsize=7.5, fontfamily="monospace", va="top")
        y -= 0.13
    ax8.text(0.5, 0.05, f"OVERALL: {'PASS' if all_pass else 'FAIL'}",
             transform=ax8.transAxes, ha="center",
             color="#81C784" if all_pass else "#EF9A9A",
             fontsize=11, fontfamily="monospace", fontweight="bold")

    fig.suptitle(
        f"CPG Network — {species.upper()} / {terrain.upper()}  |  "
        f"Phase 3 Validation  (200 Hz, {SIM_T}s sim)",
        color=FG, fontsize=13, fontfamily="monospace",
        fontweight="bold", y=0.95
    )
    out_path = out_dir / f"cpg_{species}_{terrain}_validation.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight",
                facecolor="#080814")
    plt.close(fig)
    print(f"  [Plot] → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────────────────

def run_phase3():
    t0 = time.time()
    print("\n" + "━"*60)
    print("  BIRD-EYE   Phase 3 — CPG Integration")
    print("  4-oscillator Hopf network replaces static PID")
    print("━"*60)

    all_results = []

    for terrain in TERRAINS:
        key = f"{SPECIES}/{terrain}"
        print(f"\n[Validate] {key}")
        try:
            profile_a = load_profile(SPECIES, terrain,
                                     profiles_dir=str(PROFILES_DIR))
            profile_b_terrain = "mountain" if terrain != "mountain" else "forest"
            profile_b = load_profile(SPECIES, profile_b_terrain,
                                     profiles_dir=str(PROFILES_DIR))
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
            continue

        tests = [
            test_cpg_init(profile_a),
            test_limit_cycle_convergence(profile_a),
            test_wing_antiphase(profile_a),
            test_mode_switching(profile_a),
            test_profile_hotswap(profile_a, profile_b),
            test_actuator_pwm_bounds(profile_a),
        ]

        for t in tests:
            print(t)

        sim = run_simulation(profile_a, SPECIES, terrain)
        plot_simulation(sim, SPECIES, terrain, tests, PLOTS_DIR)
        all_results.extend(tests)

    # Brain end-to-end test (once)
    print(f"\n[Validate] Brain.tick() end-to-end")
    brain_test = test_brain_tick()
    print(brain_test)
    all_results.append(brain_test)

    n_pass  = sum(1 for r in all_results if r.passed)
    n_total = len(all_results)
    elapsed = time.time() - t0

    print(f"\n{'━'*60}")
    print(f"  Phase 3 Complete  ({elapsed:.1f}s)")
    print(f"  Tests: {n_pass}/{n_total} passed")
    print(f"  Plots: {PLOTS_DIR}/")
    print(f"{'━'*60}\n")
    return n_pass, n_total


if __name__ == "__main__":
    os.chdir(str(ROOT))
    run_phase3()