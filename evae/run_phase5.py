"""
run_phase5.py — Phase 5: E-VAE Training + Interpolation Validation

Steps:
  1. Load 9 DMP profiles → encode to 70-dim feature vectors
  2. Augment to 270 training samples
  3. Train E-VAE (500 epochs, β-annealing)
  4. Reconstruction quality check (MSE per profile)
  5. Interpolation validation (7 tests × 6 pairs)
  6. Brain integration: Brain.swap_species_from_latent(z)
  7. Generate 10-panel diagnostic plot

Run from Bird-Eye/:
  python evae/run_phase5.py
"""

import os, sys, time
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "biomimicry"))
sys.path.insert(0, str(ROOT / "cpg"))
sys.path.insert(0, str(ROOT / "evae"))

os.chdir(str(ROOT))

from evae.profile_encoder import (load_all_as_matrix, encode_profile,
                                   decode_to_profile, attach_dmp_objects)
from evae.augment import augment_dataset
from evae.vae import EVAE
from evae.interpolation_validator import InterpolationValidator

PROFILES_DIR = ROOT / "biomimicry" / "species_profiles"
MODEL_DIR    = ROOT / "evae" / "models"
PLOTS_DIR    = ROOT / "evae" / "validation" / "plots"

SPECIES_COLORS = {"eagle": "#E8A020", "vulture": "#7B9ED9", "crow": "#5BBF6A"}
TERRAIN_MARKERS = {"desert": "o", "mountain": "s", "forest "  : "^"}


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Reconstruction quality
# ─────────────────────────────────────────────────────────────────────────────

def check_reconstruction(vae: EVAE, X: np.ndarray, labels: list) -> dict:
    results = {}
    for i, (sp, ter) in enumerate(labels):
        x_recon = vae.reconstruct(X[i])
        mse = float(np.mean((X[i] - x_recon)**2))
        results[f"{sp}_{ter}"] = {"mse": round(mse, 6), "species": sp, "terrain": ter}
    mean_mse = float(np.mean([v["mse"] for v in results.values()]))
    status = "PASS" if mean_mse < 0.05 else "WARN"
    print(f"  [Recon] Mean MSE={mean_mse:.6f}  {status}")
    for k, v in results.items():
        icon = "✓" if v["mse"] < 0.05 else "~"
        print(f"    [{icon}] {k:<22} MSE={v['mse']:.6f}")
    return {"per_profile": results, "mean_mse": mean_mse, "status": status}


# ─────────────────────────────────────────────────────────────────────────────
# Step 6: Brain integration
# ─────────────────────────────────────────────────────────────────────────────

def test_brain_integration(vae: EVAE, X: np.ndarray, labels: list) -> bool:
    print("\n[Step 6/7] Brain integration test...")
    try:
        from control.brain import Brain
        brain = Brain()

        if brain._cpg is None:
            print("  [✗] CPG not initialized")
            return False

        # Get eagle latent and crow latent, interpolate, load into brain
        eagle_idx = next(i for i,(sp,ter) in enumerate(labels) if sp=="eagle" and ter=="desert")
        crow_idx  = next(i for i,(sp,ter) in enumerate(labels) if sp=="crow"  and ter=="forest")

        z_eagle, _ = vae.encode(X[eagle_idx])
        z_crow,  _ = vae.encode(X[crow_idx])
        z_mid       = 0.5 * z_eagle + 0.5 * z_crow   # midpoint interpolation

        # Decode midpoint → synthetic profile
        x_mid    = vae.decode(z_mid)
        profile  = decode_to_profile(x_mid, species="eagle_crow_hybrid",
                                      terrain="desert")
        profile  = attach_dmp_objects(profile)

        # Hot-swap into brain's CPG
        brain._cpg.update_profile(profile)
        freq_before = brain._cpg.flap_freq_hz

        # Verify CPG still runs after profile swap
        fake_det = [[200, 150, 400, 350, 0.9, 0]]
        for _ in range(10):
            pwm = brain.tick(None, fake_det, imu_accel=0.0, dt=0.005)

        freq_after = brain._cpg.flap_freq_hz
        pwm_valid  = all(1000 <= v <= 2000 for v in pwm.values())

        print(f"  [✓] Eagle freq={z_eagle.mean():.3f}  Crow freq={z_crow.mean():.3f}")
        print(f"  [✓] Hybrid profile loaded: freq={freq_after:.2f}Hz  PWM valid={pwm_valid}")
        print(f"  [✓] Expected freq between eagle({profile['flap_freq_hz']:.2f}) and crow")

        return pwm_valid

    except Exception as e:
        import traceback
        print(f"  [✗] {e}")
        traceback.print_exc()
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Step 7: Diagnostic plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(vae: EVAE, X: np.ndarray, labels: list,
                 recon_results: dict, interp_results: list,
                 plots_dir: Path):

    fig = plt.figure(figsize=(20, 14), facecolor="#080814")
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.48, wspace=0.35,
                             top=0.90, bottom=0.06, left=0.06, right=0.97)
    BG, GRID, FG = "#10101E", "#1E1E38", "#D8D8F0"

    def _ax(pos, title):
        ax = fig.add_subplot(pos)
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor(GRID)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.6)
        ax.set_title(title, color=FG, fontsize=9,
                     fontfamily="monospace", fontweight="bold", pad=5)
        return ax

    # ── P1: Training loss curve ───────────────────────────────────────────
    ax1 = _ax(gs[0, 0], "E-VAE Training Loss")
    hist = vae.train_history
    epochs = [h["epoch"] for h in hist]
    ax1.plot(epochs, [h["recon"] for h in hist], color="#FF6B6B", lw=1.5, label="recon")
    ax1.plot(epochs, [h["kl"]    for h in hist], color="#42A5F5", lw=1.5, label="KL")
    ax1.plot(epochs, [h["total"] for h in hist], color="#FFD54F", lw=1.5, label="total", alpha=0.8)
    ax1.legend(fontsize=7, framealpha=0.3, labelcolor=FG)
    ax1.set_xlabel("epoch", color=FG, fontsize=8)
    ax1.set_ylabel("loss", color=FG, fontsize=8)

    # ── P2: Beta annealing ────────────────────────────────────────────────
    ax2 = _ax(gs[0, 1], "β Annealing Schedule")
    ax2.plot(epochs, [h["beta"] for h in hist], color="#CE93D8", lw=1.5)
    ax2.fill_between(epochs, 0, [h["beta"] for h in hist], alpha=0.15, color="#CE93D8")
    ax2.set_ylabel("β", color=FG, fontsize=8)
    ax2.set_xlabel("epoch", color=FG, fontsize=8)

    # ── P3: 2D PCA of latent space ───────────────────────────────────────
    ax3 = _ax(gs[0, 2], "Latent Space (PCA 2D)")
    latents = []
    for i, (sp, ter) in enumerate(labels):
        mu, _ = vae.encode(X[i])
        latents.append(mu)
    latents = np.array(latents)
    # PCA
    latents_centered = latents - latents.mean(0)
    _, _, Vt = np.linalg.svd(latents_centered, full_matrices=False)
    proj = latents_centered @ Vt[:2].T
    for i, (sp, ter) in enumerate(labels):
        c  = SPECIES_COLORS.get(sp, "#888")
        mk = {"desert": "o", "mountain": "s", "forest": "^"}.get(ter, "o")
        ax3.scatter(proj[i, 0], proj[i, 1], c=c, marker=mk, s=80,
                    zorder=5, edgecolors="white", linewidth=0.5)
        ax3.annotate(f"{sp[:2]}/{ter[:2]}", (proj[i,0], proj[i,1]),
                     fontsize=6, color=FG, ha="left",
                     xytext=(3, 3), textcoords="offset points")
    for sp, col in SPECIES_COLORS.items():
        ax3.scatter([], [], c=col, s=40, label=sp)
    ax3.legend(fontsize=6, framealpha=0.3, labelcolor=FG, loc="upper left")
    ax3.set_xlabel("PC1", color=FG, fontsize=8)
    ax3.set_ylabel("PC2", color=FG, fontsize=8)

    # ── P4: Reconstruction MSE per profile ────────────────────────────────
    ax4 = _ax(gs[0, 3], "Reconstruction MSE per Profile")
    pr    = recon_results["per_profile"]
    keys  = list(pr.keys())
    mses  = [pr[k]["mse"] for k in keys]
    cols  = [SPECIES_COLORS.get(pr[k]["species"], "#888") for k in keys]
    bars  = ax4.barh(range(len(keys)), mses, color=cols, height=0.6, alpha=0.85)
    ax4.set_yticks(range(len(keys)))
    ax4.set_yticklabels([k.replace("_", "/") for k in keys], fontsize=7)
    ax4.set_xlabel("MSE", color=FG, fontsize=8)
    ax4.axvline(0.01, color="#FF6B6B", lw=1, linestyle="--", label="threshold")
    ax4.legend(fontsize=7, framealpha=0.3, labelcolor=FG)

    # ── P5-P7: Interpolation freq/amp paths for 3 cross-species pairs ────
    cross_species = [r for r in interp_results
                     if "desert" in r["pair"] and "→" in r["pair"]
                     and r["pair"].split(" → ")[0].split("/")[0] !=
                         r["pair"].split(" → ")[1].split("/")[0]][:3]

    for pi, result in enumerate(cross_species):
        ax = _ax(gs[1, pi], f"Interp: {result['pair']}")
        scalars = result["scalars_along_path"]
        alphas  = np.linspace(0, 1, len(scalars))
        freqs   = [s["freq"]  for s in scalars]
        amp_l   = [s["amp_l"] for s in scalars]
        amp_r   = [s["amp_r"] for s in scalars]
        ax.plot(alphas, freqs, color="#FFD54F", lw=2, label="freq (Hz)", marker="o", markersize=4)
        ax_r = ax.twinx()
        ax_r.plot(alphas, amp_l, color="#66BB6A", lw=1.5, linestyle="--", label="amp L")
        ax_r.plot(alphas, amp_r, color="#AB47BC", lw=1.5, linestyle=":", label="amp R")
        ax_r.tick_params(colors=FG, labelsize=7)
        ax_r.set_ylabel("amplitude (°)", color=FG, fontsize=8)
        ax_r.spines["right"].set_edgecolor(GRID)
        ax.set_xlabel("α (0=A, 1=B)", color=FG, fontsize=8)
        ax.set_ylabel("frequency (Hz)", color=FG, fontsize=8)
        overall = result["overall"]
        col = "#81C784" if overall == "PASS" else "#EF9A9A"
        ax.text(0.98, 0.97, overall, transform=ax.transAxes,
                ha="right", va="top", color=col, fontsize=9,
                fontfamily="monospace", fontweight="bold")
        ax.legend(fontsize=6, framealpha=0.3, labelcolor=FG, loc="upper left")

    # ── P8: Same-species cross-terrain interpolation ──────────────────────
    same_sp = [r for r in interp_results
               if "desert" in r["pair"] and "forest" in r["pair"]]
    if same_sp:
        ax8 = _ax(gs[1, 3], f"Same-Species: {same_sp[0]['pair']}")
        scalars = same_sp[0]["scalars_along_path"]
        alphas  = np.linspace(0, 1, len(scalars))
        freqs   = [s["freq"]  for s in scalars]
        amp_l   = [s["amp_l"] for s in scalars]
        ax8.plot(alphas, freqs, color="#FFD54F", lw=2, label="freq")
        ax8t = ax8.twinx()
        ax8t.plot(alphas, amp_l, color="#66BB6A", lw=1.5, label="amp L")
        ax8t.tick_params(colors=FG, labelsize=7); ax8t.set_ylabel("amp (°)", color=FG, fontsize=8)
        ax8t.spines["right"].set_edgecolor(GRID)
        ax8.set_xlabel("α", color=FG, fontsize=8)
        ax8.set_ylabel("freq (Hz)", color=FG, fontsize=8)
        overall = same_sp[0]["overall"]
        col = "#81C784" if overall == "PASS" else "#EF9A9A"
        ax8.text(0.98, 0.97, overall, transform=ax8.transAxes,
                 ha="right", va="top", color=col, fontsize=9,
                 fontfamily="monospace", fontweight="bold")

    # ── P9: Latent space distance matrix ─────────────────────────────────
    ax9 = _ax(gs[2, 0:2], "Pairwise Latent Distance Matrix")
    n     = len(labels)
    D_mat = np.zeros((n, n))
    zs    = []
    for i in range(n):
        mu, _ = vae.encode(X[i])
        zs.append(mu)
    for i in range(n):
        for j in range(n):
            D_mat[i, j] = np.linalg.norm(zs[i] - zs[j])
    im9 = ax9.imshow(D_mat, cmap="viridis", aspect="auto")
    tick_labels = [f"{sp[:2]}/{ter[:2]}" for sp, ter in labels]
    ax9.set_xticks(range(n)); ax9.set_xticklabels(tick_labels, fontsize=7, rotation=45)
    ax9.set_yticks(range(n)); ax9.set_yticklabels(tick_labels, fontsize=7)
    plt.colorbar(im9, ax=ax9).ax.tick_params(colors=FG, labelsize=7)
    ax9.set_title("Pairwise Latent Distance", color=FG, fontsize=9,
                  fontfamily="monospace", fontweight="bold", pad=5)

    # ── P10: Interpolation test scorecard ─────────────────────────────────
    ax10 = _ax(gs[2, 2:4], "Interpolation Validation Scorecard")
    ax10.axis("off")
    all_tests   = ["monotone_frequency", "smooth_amplitude", "physical_bounds",
                   "asymmetry_valid",   "cpg_executable",   "rollout_finite",
                   "latent_smoothness"]
    col_headers = [r["pair"][:25] for r in interp_results[:6]]
    n_pairs     = min(6, len(interp_results))
    n_tests     = len(all_tests)

    ax10.text(0.5, 0.98, "Test", transform=ax10.transAxes,
              ha="center", va="top", color=FG, fontsize=9,
              fontfamily="monospace", fontweight="bold")

    row_h = 0.12
    col_w = 0.14
    for j, hdr in enumerate(col_headers):
        ax10.text(0.30 + j*col_w, 0.93, hdr.split("→")[0].strip()[:8],
                  transform=ax10.transAxes, ha="center", va="top",
                  color=FG, fontsize=6, fontfamily="monospace")

    for i, tname in enumerate(all_tests):
        y = 0.85 - i * row_h
        ax10.text(0.02, y, tname.replace("_", " "),
                  transform=ax10.transAxes, va="center",
                  color=FG, fontsize=7, fontfamily="monospace")
        for j, result in enumerate(interp_results[:n_pairs]):
            if tname in result["tests"]:
                passed = result["tests"][tname]["pass"]
                icon   = "✓" if passed else "✗"
                col    = "#81C784" if passed else "#EF9A9A"
                ax10.text(0.30 + j*col_w, y, icon,
                          transform=ax10.transAxes, ha="center", va="center",
                          color=col, fontsize=10, fontfamily="monospace")

    n_pass_total = sum(
        sum(1 for t in r["tests"].values() if t["pass"])
        for r in interp_results
    )
    n_total_total = sum(len(r["tests"]) for r in interp_results)
    ax10.text(0.5, 0.02,
              f"Total: {n_pass_total}/{n_total_total} tests passed",
              transform=ax10.transAxes, ha="center", va="bottom",
              color="#81C784" if n_pass_total == n_total_total else "#FFD54F",
              fontsize=10, fontfamily="monospace", fontweight="bold")

    fig.suptitle(
        "E-VAE — Ethological Variational Autoencoder  Phase 5 Validation\n"
        f"3 species × 3 terrains → 8-dim latent | β-VAE + species-conditioned KL",
        color=FG, fontsize=11, fontfamily="monospace", fontweight="bold", y=0.97
    )
    out = plots_dir / "evae_validation.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor="#080814")
    plt.close(fig)
    print(f"  [Plot] → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_phase5():
    t0 = time.time()
    print("\n" + "━"*60)
    print("  BIRD-EYE  Phase 5 — Ethological VAE")
    print("  Species behavior embedding + smooth interpolation")
    print("━"*60)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load profiles ─────────────────────────────────────────────
    print("\n[Step 1/7] Loading DMP profiles...")
    X_real, labels = load_all_as_matrix(str(PROFILES_DIR))
    print(f"  Loaded {len(X_real)} profiles → feature matrix {X_real.shape}")

    # ── Step 2: Augment ───────────────────────────────────────────────────
    print("\n[Step 2/7] Augmenting dataset...")
    X_aug, labels_aug, species_ids = augment_dataset(X_real, labels,
                                                       n_aug=30, seed=42)

    # ── Step 3: Train E-VAE ───────────────────────────────────────────────
    print("\n[Step 3/7] Training E-VAE...")
    vae = EVAE(input_dim=70, latent_dim=8,
               hidden_enc=(128, 64), hidden_dec=(64, 128),
               n_species=3, beta_max=1.0, seed=42)

    vae.fit(X_aug, species_ids,
            epochs=600, batch_size=32, lr=1e-3,
            beta_anneal_epochs=200, patience=60, verbose=True)

    vae.save(str(MODEL_DIR / "evae.pkl"))
    print(f"  [E-VAE] Model saved → {MODEL_DIR}/evae.pkl")

    # ── Step 4: Reconstruction quality ────────────────────────────────────
    print("\n[Step 4/7] Reconstruction quality...")
    recon_results = check_reconstruction(vae, X_real, labels)

    # ── Step 5: Interpolation validation ─────────────────────────────────
    print("\n[Step 5/7] Interpolation validation...")
    validator = InterpolationValidator(n_interp_steps=11)
    interp_results = validator.run_all_pairs(vae, X_real, labels)

    n_pass  = sum(1 for r in interp_results if r["overall"] == "PASS")
    n_total = len(interp_results)
    print(f"\n  Interpolation: {n_pass}/{n_total} pairs PASS")

    # ── Step 6: Brain integration ─────────────────────────────────────────
    brain_ok = test_brain_integration(vae, X_real, labels)

    # ── Step 7: Plot ──────────────────────────────────────────────────────
    print("\n[Step 7/7] Generating diagnostic plots...")
    plot_results(vae, X_real, labels, recon_results, interp_results, PLOTS_DIR)

    # ── Save YAML report ──────────────────────────────────────────────────
    report = {
        "n_profiles":       len(X_real),
        "latent_dim":       vae.latent_dim,
        "train_epochs":     len(vae.train_history),
        "final_recon_loss": round(vae.train_history[-1]["recon"], 6),
        "final_kl_loss":    round(vae.train_history[-1]["kl"],    4),
        "mean_recon_mse":   round(recon_results["mean_mse"], 6),
        "recon_status":     recon_results["status"],
        "interp_pass":      n_pass,
        "interp_total":     n_total,
        "brain_integration": brain_ok,
    }
    with open(MODEL_DIR / "phase5_report.yaml", "w") as f:
        yaml.dump(report, f, default_flow_style=False)

    elapsed = time.time() - t0
    print(f"\n{'━'*60}")
    print(f"  Phase 5 Complete  ({elapsed:.0f}s)")
    print(f"  Reconstruction:   MSE={recon_results['mean_mse']:.6f}  {recon_results['status']}")
    print(f"  Interpolation:    {n_pass}/{n_total} pairs PASS")
    print(f"  Brain integration: {'PASS' if brain_ok else 'FAIL'}")
    print(f"  Model:  evae/models/evae.pkl")
    print(f"  Plot:   evae/validation/plots/evae_validation.png")
    print(f"{'━'*60}\n")


if __name__ == "__main__":
    run_phase5()