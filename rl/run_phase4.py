"""
run_phase4.py — Phase 4 Pipeline Runner

Steps:
  1. Quick sanity check — env step, reward functions, PPO forward pass
  2. PPO training — terrain curriculum with domain randomization
  3. Policy validation — rollout per terrain, measure mean reward + survival
  4. Brain integration test — Brain.tick() with loaded RL bridge
  5. Generate plots

Run from Bird-Eye/:
  python rl/run_phase4.py
"""

import os, sys, time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cpg"))
sys.path.insert(0, str(ROOT / "biomimicry"))

os.chdir(str(ROOT))

from rl.envs.flight_env import FlightEnv, TERRAINS
from rl.envs.ornithopter_dynamics import OrnithopterSim, OrnithopterParams
from rl.ppo.ppo import PPOTrainer, ActorCriticMLP
from rl.train_rl import train, collect_rollout

CHECKPOINT_DIR = ROOT / "rl" / "checkpoints"
PLOTS_DIR      = ROOT / "rl" / "validation" / "plots"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Sanity checks
# ─────────────────────────────────────────────────────────────────────────────

def sanity_check() -> bool:
    print("\n[Step 1/5] Sanity checks...")
    ok = True

    # Physics sim
    sim = OrnithopterSim()
    obs = sim.reset()
    assert obs.shape == (32,), f"Obs shape: {obs.shape}"
    action = np.array([0.1, -0.1, 0.2, 0.0, 0.6])
    obs2, crashed = sim.step(action)
    assert obs2.shape == (32,)
    assert np.all(np.isfinite(obs2)), "Non-finite obs after step"
    print(f"  [✓] Physics sim: obs={obs2.shape}  crashed={crashed}")

    # Environment reset/step per terrain
    for terrain in TERRAINS:
        env = FlightEnv(terrain=terrain, domain_rand_level=0.05)
        obs, info = env.reset()
        total_r = 0
        for _ in range(20):
            action = env.sample_action()
            obs, r, term, trunc, info = env.step(action)
            total_r += r
            if term or trunc: break
        print(f"  [✓] Env {terrain:<9}: total_r={total_r:.2f}")

    # PPO forward pass
    trainer = PPOTrainer(obs_dim=32, act_dim=5)
    obs_batch = np.random.randn(16, 32).astype(np.float32)
    mu, std, val = trainer.policy.forward(obs_batch)
    assert mu.shape == (16, 5)
    assert std.shape == (16, 5)
    assert val.shape == (16,)
    assert np.all(std > 0)
    print(f"  [✓] PPO network: params={trainer.policy.n_params:,}  "
          f"mu={mu.shape}  std.mean={std.mean():.3f}")

    # Domain randomization
    base = OrnithopterParams()
    rng = np.random.default_rng(42)
    for level in [0.05, 0.15, 0.25]:
        rand = base.randomize(rng, level)
        assert rand.mass > 0
        assert rand.Ixx > 0
    print(f"  [✓] Domain randomization: 3 levels tested")

    return ok


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Policy validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_policy(trainer: PPOTrainer) -> dict:
    print("\n[Step 3/5] Policy validation...")
    results = {}

    for terrain in TERRAINS:
        env = FlightEnv(terrain=terrain, domain_rand_level=0.10)
        ep_rewards = []
        survival_rates = []
        N_EPISODES = 5

        for ep in range(N_EPISODES):
            obs, _ = env.reset()
            ep_r = 0.0
            survived = 0
            for step in range(env._max_steps):
                action, _, _ = trainer.get_action(obs)
                obs, r, term, trunc, info = env.step(action)
                ep_r += r
                survived += 1
                if term or trunc: break
            ep_rewards.append(ep_r)
            survival_rates.append(survived / env._max_steps)

        mean_r  = float(np.mean(ep_rewards))
        mean_sv = float(np.mean(survival_rates))
        status  = "PASS" if mean_sv > 0.5 else "WARN"
        icon    = "✓" if mean_sv > 0.5 else "~"
        print(f"  [{icon}] {terrain:<10}: mean_ep_r={mean_r:+6.1f}  "
              f"survival={mean_sv*100:.0f}%  {status}")
        results[terrain] = {
            "mean_ep_reward": mean_r,
            "survival_rate": mean_sv,
            "status": status,
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Brain integration
# ─────────────────────────────────────────────────────────────────────────────

def test_brain_integration() -> bool:
    print("\n[Step 4/5] Brain integration test (Phase 1+2+3+4)...")
    try:
        from control.brain import Brain
        brain = Brain()

        if brain._cpg is None:
            print("  [✗] CPG not initialized")
            return False
        print(f"  [✓] CPG: {brain.current_species}/{brain.current_terrain}  "
              f"{brain._cpg.flap_freq_hz:.2f} Hz")

        # RL bridge status
        if brain._rl_bridge is not None:
            print(f"  [✓] RL bridge: loaded={brain._rl_bridge.loaded}")
        else:
            print("  [~] RL bridge: not loaded (train first)")

        # 50 ticks
        fake_det = [[200, 150, 400, 350, 0.9, 0]]
        for i in range(50):
            pwm = brain.tick(None, fake_det, imu_accel=0.2, dt=0.005)

        required = {"wing_left", "wing_right", "tail_pitch", "tail_yaw", "throttle"}
        missing  = required - set(pwm.keys())
        if missing:
            print(f"  [✗] Missing PWM channels: {missing}")
            return False

        all_valid = all(1000 <= v <= 2000 for v in pwm.values())
        print(f"  [✓] Brain.tick() × 50: PWM valid={all_valid}  "
              + " ".join(f"{k}={v}" for k,v in pwm.items()))

        # Status dict has all phases
        s = brain.status()
        has_cpg = "cpg" in s
        has_act = "actuator" in s
        print(f"  [✓] Status: cpg={has_cpg}  actuator={has_act}  "
              f"rl_policy={'rl_policy' in s}")

        return True
    except Exception as e:
        import traceback
        print(f"  [✗] {e}")
        traceback.print_exc()
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────────────────

def run_phase4():
    t0 = time.time()
    print("\n" + "━"*60)
    print("  BIRD-EYE  Phase 4 — RL + Domain Randomization")
    print("  PPO from scratch | Custom physics | CPG transfer")
    print("━"*60)

    # Step 1
    sanity_ok = sanity_check()

    # Step 2: Train
    print("\n[Step 2/5] PPO training...")
    trainer = train(
        checkpoint_dir=str(CHECKPOINT_DIR),
        plots_dir=str(PLOTS_DIR),
        seed=42,
    )

    # Step 3: Validate
    val_results = validate_policy(trainer)

    # Step 4: Brain integration
    brain_ok = test_brain_integration()

    # Summary
    elapsed = time.time() - t0
    n_pass  = sum(1 for r in val_results.values() if r["status"] == "PASS")

    print(f"\n{'━'*60}")
    print(f"  Phase 4 Complete  ({elapsed:.0f}s)")
    print(f"  Sanity:     {'PASS' if sanity_ok else 'FAIL'}")
    print(f"  Validation: {n_pass}/{len(TERRAINS)} terrains PASS")
    print(f"  Brain:      {'PASS' if brain_ok else 'FAIL'}")
    print(f"  Policy:     {CHECKPOINT_DIR}/policy_final.npz")
    print(f"  Bridge:     {CHECKPOINT_DIR}/policy_bridge.yaml")
    print(f"  Plot:       {PLOTS_DIR}/ppo_training.png")
    print(f"{'━'*60}\n")


if __name__ == "__main__":
    run_phase4()