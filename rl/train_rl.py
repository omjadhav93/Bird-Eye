"""
rl/train_rl.py — PPO Training Loop with Terrain Curriculum

Training schedule:
  Phase A: Desert (thermal soar) — 200 rollouts, DR 0→10%
  Phase B: Mountain (ridge soar) — 200 rollouts, DR 5→15%
  Phase C: Forest  (agile)       — 200 rollouts, DR 10→20%
  Phase D: Mixed  (all terrains) — 200 rollouts, DR 15→25%

After training, exports policy to:
  rl/checkpoints/policy_final.npz    — weights
  rl/checkpoints/norm_final.npz      — obs normalizer
  rl/checkpoints/policy_bridge.yaml  — CPG modulation params

Policy → CPG bridge:
  The RL policy outputs 5-dim continuous actions. At runtime:
    action[0:2] → wing amplitude modulation (added to CPG base amplitude)
    action[2]   → tail pitch (fed directly to ActuatorLayer)
    action[3]   → tail yaw
    action[4]   → throttle override
  The CPG continues generating wing-beat rhythm; RL modulates amplitude only.
"""

import sys, os, time
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import List, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cpg"))
sys.path.insert(0, str(ROOT / "biomimicry"))

from rl.envs.flight_env import FlightEnv, TERRAINS
from rl.ppo.ppo import PPOTrainer, compute_gae

CHECKPOINT_DIR = ROOT / "rl" / "checkpoints"
PLOTS_DIR      = ROOT / "rl" / "validation" / "plots"

# ─────────────────────────────────────────────────────────────────────────────
# Rollout collection
# ─────────────────────────────────────────────────────────────────────────────

def collect_rollout(env: FlightEnv,
                    trainer: PPOTrainer,
                    n_steps: int = 400) -> dict:
    """
    Collect n_steps of experience from the environment.
    Returns a rollout dict ready for PPO update.
    """
    obs_buf    = []
    act_buf    = []
    rew_buf    = []
    done_buf   = []
    logp_buf   = []
    val_buf    = []

    obs, _ = env.reset()
    episode_rewards = []
    ep_reward = 0.0

    for _ in range(n_steps):
        action, logp, val = trainer.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        obs_buf.append(obs.copy())
        act_buf.append(action.copy())
        rew_buf.append(float(reward))
        done_buf.append(float(done))
        logp_buf.append(float(logp))
        val_buf.append(float(val))

        ep_reward += reward
        obs = next_obs

        if done:
            episode_rewards.append(ep_reward)
            ep_reward = 0.0
            obs, _ = env.reset()

    return {
        "obs":         np.array(obs_buf,  dtype=np.float32),
        "actions":     np.array(act_buf,  dtype=np.float32),
        "rewards":     np.array(rew_buf,  dtype=np.float32),
        "dones":       np.array(done_buf, dtype=np.float32),
        "old_logp":    np.array(logp_buf, dtype=np.float32),
        "old_values":  np.array(val_buf,  dtype=np.float32),
        "last_obs":    obs.copy(),
        "episode_rewards": episode_rewards,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Curriculum Schedule
# ─────────────────────────────────────────────────────────────────────────────

CURRICULUM = [
    # (terrain, n_rollouts, dr_start, dr_end, label)
    ("desert",   50, 0.00, 0.08, "Phase A: Desert thermal soar"),
    ("mountain", 50, 0.05, 0.12, "Phase B: Mountain ridge soar"),
    ("forest",   50, 0.08, 0.18, "Phase C: Forest agile flight"),
    # Mixed phase — random terrain each rollout
    ("mixed",    50, 0.12, 0.22, "Phase D: Mixed terrain transfer"),
]

STEPS_PER_ROLLOUT = 400    # environment steps per PPO update


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(checkpoint_dir: str = str(CHECKPOINT_DIR),
          plots_dir: str = str(PLOTS_DIR),
          seed: int = 42) -> PPOTrainer:

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(plots_dir).mkdir(parents=True, exist_ok=True)

    trainer = PPOTrainer(obs_dim=32, act_dim=5, hidden=64,
                         lr=3e-4, gamma=0.99, lam=0.95,
                         clip_eps=0.20, vf_coef=0.5, ent_coef=0.01,
                         n_epochs=4, batch_size=64, seed=seed)

    # Training history
    history: List[Dict] = []
    total_steps = 0
    t0 = time.time()

    print("\n" + "━"*60)
    print("  BIRD-EYE  Phase 4 — PPO Training")
    print("  Ornithopter flight via terrain-conditioned RL")
    print("━"*60)

    rng = np.random.default_rng(seed)

    for terrain_key, n_rollouts, dr_start, dr_end, phase_label in CURRICULUM:
        print(f"\n{'─'*55}")
        print(f"  {phase_label}")
        print(f"  Rollouts: {n_rollouts}  DR: {dr_start:.0%}→{dr_end:.0%}")
        print(f"{'─'*55}")

        mixed = (terrain_key == "mixed")

        for rollout_idx in range(n_rollouts):
            # Curriculum: linearly increase DR
            dr_level = dr_start + (dr_end - dr_start) * rollout_idx / max(n_rollouts-1, 1)

            # Select terrain
            if mixed:
                terrain = rng.choice(TERRAINS)
            else:
                terrain = terrain_key

            env = FlightEnv(terrain=terrain,
                            domain_rand_level=dr_level,
                            dt=0.005, seed=int(rng.integers(0, 99999)))

            rollout = collect_rollout(env, trainer, n_steps=STEPS_PER_ROLLOUT)
            metrics = trainer.update(rollout)

            total_steps += STEPS_PER_ROLLOUT
            ep_rews = rollout["episode_rewards"]
            mean_ep_rew = float(np.mean(ep_rews)) if ep_rews else 0.0

            record = {
                "rollout":      rollout_idx + sum(n for _,n,*_ in
                                                   CURRICULUM[:CURRICULUM.index(
                                                   (terrain_key, n_rollouts,
                                                    dr_start, dr_end, phase_label))]),
                "phase":        phase_label[:8],
                "terrain":      terrain,
                "dr_level":     round(dr_level, 3),
                "total_steps":  total_steps,
                "mean_ep_rew":  mean_ep_rew,
                "n_episodes":   len(ep_rews),
                **metrics,
            }
            history.append(record)

            if (rollout_idx + 1) % 10 == 0 or rollout_idx == 0:
                elapsed = time.time() - t0
                print(f"  [{rollout_idx+1:3d}/{n_rollouts}] "
                      f"terrain={terrain:<9} dr={dr_level:.2f}  "
                      f"ep_rew={mean_ep_rew:+6.1f}  "
                      f"pg_loss={metrics.get('policy_loss',0):+.3f}  "
                      f"vf_loss={metrics.get('value_loss',0):.3f}  "
                      f"ent={metrics.get('entropy',0):.3f}  "
                      f"({elapsed:.0f}s)")

        # Checkpoint after each phase
        phase_tag = phase_label[:7].replace(" ", "_").replace(":", "")
        trainer.save(checkpoint_dir, tag=phase_tag)
        print(f"  Checkpoint saved: {checkpoint_dir}/{phase_tag}")

    # Final checkpoint
    trainer.save(checkpoint_dir, tag="final")
    print(f"\n  Final checkpoint → {checkpoint_dir}/policy_final.npz")

    # Export policy → CPG bridge YAML
    _export_cpg_bridge(trainer, checkpoint_dir)

    # Generate training plots
    _plot_training(history, plots_dir)

    elapsed = time.time() - t0
    print(f"\n{'━'*60}")
    print(f"  Training complete  ({elapsed:.0f}s)")
    print(f"  Total env steps:   {total_steps:,}")
    print(f"  Final mean reward: {history[-1]['mean_ep_rew']:.1f}")
    print(f"{'━'*60}\n")

    return trainer


# ─────────────────────────────────────────────────────────────────────────────
# Policy → CPG Bridge Export
# ─────────────────────────────────────────────────────────────────────────────

def _export_cpg_bridge(trainer: PPOTrainer, checkpoint_dir: str) -> None:
    """
    Export learned policy action statistics as CPG modulation params.

    At runtime, the RL policy outputs are interpreted as:
      action[0]: left wing amplitude delta  → CPGNetwork wing_l.mu modifier
      action[1]: right wing amplitude delta → CPGNetwork wing_r.mu modifier
      action[2]: tail pitch command         → ActuatorLayer tail_pitch
      action[3]: tail yaw command           → ActuatorLayer tail_yaw
      action[4]: throttle override          → ActuatorLayer throttle

    We save the policy's mean action for each terrain (learned baseline)
    so the CPG can use it as a feed-forward offset even without RL inference.
    """
    bridge = {
        "description": "RL policy → CPG modulation bridge (Phase 4)",
        "action_mapping": {
            0: "wing_left_amp_delta  → CPG wing_l amplitude scale",
            1: "wing_right_amp_delta → CPG wing_r amplitude scale",
            2: "tail_pitch           → ActuatorLayer direct",
            3: "tail_yaw             → ActuatorLayer direct",
            4: "throttle_override    → ActuatorLayer throttle",
        },
        "terrain_baselines": {},
    }

    # Sample policy mean for a neutral observation per terrain
    for terrain in TERRAINS:
        env = FlightEnv(terrain=terrain, domain_rand_level=0.0)
        obs, _ = env.reset()
        obs_n = trainer.norm.normalize(obs)
        mu, std, val = trainer.policy.forward(obs_n)
        bridge["terrain_baselines"][terrain] = {
            "mean_action":  [round(float(v), 4) for v in mu],
            "std_action":   [round(float(v), 4) for v in std],
            "baseline_value": round(float(val), 3),
        }

    path = Path(checkpoint_dir) / "policy_bridge.yaml"
    with open(str(path), "w") as f:
        yaml.dump(bridge, f, default_flow_style=False)
    print(f"  CPG bridge → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Training plots
# ─────────────────────────────────────────────────────────────────────────────

def _plot_training(history: List[Dict], plots_dir: str) -> None:
    if not history:
        return
    fig = plt.figure(figsize=(18, 10), facecolor="#080814")
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35,
                             top=0.88, bottom=0.08, left=0.06, right=0.97)
    BG, GRID, FG = "#10101E", "#1E1E38", "#D8D8F0"
    TC = {"desert": "#E8A020", "mountain": "#7B9ED9", "forest": "#5BBF6A",
          "mixed":  "#CE93D8"}

    def _ax(pos, title):
        ax = fig.add_subplot(pos)
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor(GRID)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.7)
        ax.set_title(title, color=FG, fontsize=9,
                     fontfamily="monospace", fontweight="bold", pad=5)
        return ax

    steps  = [h["total_steps"]  for h in history]
    ep_rew = [h["mean_ep_rew"]  for h in history]
    pg     = [h.get("policy_loss", 0) for h in history]
    vf     = [h.get("value_loss",  0) for h in history]
    ent    = [h.get("entropy",     0) for h in history]
    clip_f = [h.get("clip_frac",   0) for h in history]
    exp_v  = [h.get("explained_var",0) for h in history]
    dr_lvl = [h.get("dr_level", 0) for h in history]
    terrains = [h.get("terrain","") for h in history]

    # Phase boundary markers
    phase_steps = []
    cur = 0
    for _, n, *_ in CURRICULUM:
        cur += n * STEPS_PER_ROLLOUT
        phase_steps.append(cur)

    def _phase_lines(ax):
        labels = ["Desert", "Mountain", "Forest", "Mixed"]
        for i, ps in enumerate(phase_steps[:-1]):
            ax.axvline(ps, color="#FF7043", lw=0.8, linestyle="--", alpha=0.5)
            if i < len(labels):
                ax.text(ps, ax.get_ylim()[1]*0.92, labels[i],
                        color="#FF7043", fontsize=6, rotation=90, va="top")

    # ── P1: Episode reward per terrain ───────────────────────────────────
    ax1 = _ax(gs[0,0], "Episode Reward vs Steps")
    for t in TERRAINS + ["mixed"]:
        idx = [i for i,h in enumerate(history) if h.get("terrain") == t]
        if idx:
            s_t = [steps[i] for i in idx]
            r_t = [ep_rew[i] for i in idx]
            ax1.scatter(s_t, r_t, c=TC.get(t,"#888"), s=6, alpha=0.6, label=t)
    # Smoothed overall
    w = max(1, len(ep_rew)//20)
    sm = np.convolve(ep_rew, np.ones(w)/w, mode="same")
    ax1.plot(steps, sm, color="#FF6B6B", lw=1.5, label="smoothed")
    ax1.legend(fontsize=6, framealpha=0.3, labelcolor=FG)
    ax1.set_xlabel("env steps", color=FG, fontsize=8)
    ax1.set_ylabel("mean ep reward", color=FG, fontsize=8)

    # ── P2: Policy & value loss ───────────────────────────────────────────
    ax2 = _ax(gs[0,1], "Policy & Value Loss")
    ax2.plot(steps, pg, color="#FF6B6B", lw=1.2, label="policy loss")
    ax2t = ax2.twinx()
    ax2t.plot(steps, vf, color="#42A5F5", lw=1.2, label="value loss")
    ax2t.tick_params(colors=FG, labelsize=7)
    ax2t.spines["right"].set_edgecolor(GRID)
    ax2.set_ylabel("policy loss", color="#FF6B6B", fontsize=8)
    ax2t.set_ylabel("value loss", color="#42A5F5", fontsize=8)
    ax2.legend(fontsize=7, loc="upper left", framealpha=0.3, labelcolor=FG)

    # ── P3: Entropy ───────────────────────────────────────────────────────
    ax3 = _ax(gs[0,2], "Policy Entropy")
    ax3.plot(steps, ent, color="#FFD54F", lw=1.5)
    ax3.set_ylabel("entropy (nats)", color=FG, fontsize=8)

    # ── P4: Clip fraction + explained variance ────────────────────────────
    ax4 = _ax(gs[0,3], "Clip Fraction & Explained Var")
    ax4.plot(steps, clip_f, color="#CE93D8", lw=1.2, label="clip frac")
    ax4.plot(steps, exp_v,  color="#80CBC4", lw=1.2, label="explained var")
    ax4.axhline(0.1, color="#FF6B6B", lw=0.8, linestyle="--",
                label="clip target")
    ax4.set_ylim(-0.1, 1.1)
    ax4.legend(fontsize=6, framealpha=0.3, labelcolor=FG)

    # ── P5: Domain randomization level ───────────────────────────────────
    ax5 = _ax(gs[1,0], "Domain Randomization Level")
    ax5.plot(steps, dr_lvl, color="#FF8A65", lw=1.5)
    ax5.fill_between(steps, 0, dr_lvl, alpha=0.2, color="#FF8A65")
    ax5.set_ylabel("DR level", color=FG, fontsize=8)
    ax5.set_ylim(0, 0.30)

    # ── P6: Reward by terrain (box plots) ────────────────────────────────
    ax6 = _ax(gs[1,1], "Reward Distribution by Terrain")
    terrain_rews = {t: [h["mean_ep_rew"] for h in history
                        if h.get("terrain") == t]
                    for t in TERRAINS}
    data_vals = [v for v in terrain_rews.values() if v]
    data_labs = [t for t, v in terrain_rews.items() if v]
    if data_vals:
        bp = ax6.boxplot(data_vals, patch_artist=True,
                         medianprops=dict(color="white", lw=2))
        for patch, lab in zip(bp["boxes"], data_labs):
            patch.set_facecolor(TC.get(lab, "#888"))
            patch.set_alpha(0.7)
        ax6.set_xticklabels(data_labs, fontsize=8, color=FG)
        ax6.set_ylabel("episode reward", color=FG, fontsize=8)

    # ── P7: Reward learning curves per terrain ────────────────────────────
    ax7 = _ax(gs[1,2], "Per-Terrain Learning Curves")
    for t in TERRAINS:
        idx = [i for i, h in enumerate(history) if h.get("terrain") == t]
        if len(idx) > 3:
            r_t = [ep_rew[i] for i in idx]
            sm_t = np.convolve(r_t, np.ones(3)/3, mode="same")
            ax7.plot(range(len(sm_t)), sm_t, color=TC[t], lw=1.5, label=t)
    ax7.legend(fontsize=7, framealpha=0.3, labelcolor=FG)
    ax7.set_xlabel("rollout (per terrain)", color=FG, fontsize=8)
    ax7.set_ylabel("mean ep reward", color=FG, fontsize=8)

    # ── P8: Final reward summary bar ──────────────────────────────────────
    ax8 = _ax(gs[1,3], "Final 10-Rollout Mean Reward")
    final_means = {}
    for t in TERRAINS:
        rews = [h["mean_ep_rew"] for h in history[-40:] if h.get("terrain") == t]
        if rews:
            final_means[t] = float(np.mean(rews))
    if final_means:
        labels = list(final_means.keys())
        vals   = list(final_means.values())
        colors = [TC.get(l, "#888") for l in labels]
        bars = ax8.barh(labels, vals, color=colors, height=0.5, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax8.text(v + 0.2, bar.get_y() + bar.get_height()/2,
                     f"{v:.1f}", va="center", color=FG, fontsize=9,
                     fontfamily="monospace")
        ax8.set_xlabel("mean episode reward", color=FG, fontsize=8)

    fig.suptitle(
        "PPO Training — Terrain-Conditioned Ornithopter Flight  "
        f"({sum(n for _,n,*_ in CURRICULUM)} rollouts × {STEPS_PER_ROLLOUT} steps)",
        color=FG, fontsize=12, fontfamily="monospace",
        fontweight="bold", y=0.95
    )
    out = Path(plots_dir) / "ppo_training.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor="#080814")
    plt.close(fig)
    print(f"  [Plot] Training curves → {out}")


if __name__ == "__main__":
    os.chdir(str(ROOT))
    train()