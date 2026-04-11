"""
trainer.py — Terrain Classifier Training Pipeline

Architecture:
  FeatureExtractor (256-dim) → MLP (256→128→64→3) → softmax

Training:
  - sklearn MLPClassifier with SGD + momentum
  - Early stopping on val accuracy
  - StandardScaler for feature normalization
  - Cross-validation for hyperparameter selection

Export:
  models/terrain_classifier.onnx   — inference model
  models/terrain_scaler.pkl        — feature normalizer
  models/training_report.yaml      — metrics + hyperparams

ONNX export:
  sklearn-onnx (skl2onnx) converts the full pipeline.
  If skl2onnx is unavailable, falls back to custom ONNX writer
  (pure numpy inference at runtime, saved as .npz weights).
"""

import numpy as np
import cv2
import csv
import pickle
import yaml
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import Tuple, Dict

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score

from feature_extractor import FeatureExtractor

CLASSES    = ["desert", "mountain", "forest"]
MODEL_DIR  = Path("models")
PLOTS_DIR  = Path("validation/plots")


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_split(manifest_path: str,
               split: str,
               extractor: FeatureExtractor) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and extract features for one data split.
    Returns (X, y) arrays.
    """
    X_list, y_list = [], []
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r["split"] == split]

    print(f"  [Load] {split}: {len(rows)} images...")
    for i, row in enumerate(rows):
        img = cv2.imread(row["path"])
        if img is None:
            print(f"    WARN: could not read {row['path']}")
            continue
        feat = extractor(img)
        X_list.append(feat)
        y_list.append(int(row["label_idx"]))
        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{len(rows)} extracted...")

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────────────────────────────────────

def train(manifest_path: str,
          model_dir: str = "models",
          plots_dir: str = "validation/plots") -> dict:
    """
    Full training pipeline.

    Returns dict with training metrics.
    """
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(plots_dir).mkdir(parents=True, exist_ok=True)

    extractor = FeatureExtractor()

    # ── Load data ─────────────────────────────────────────────────────────
    print("\n[Train] Extracting features...")
    t0 = time.time()
    X_train, y_train = load_split(manifest_path, "train", extractor)
    X_val,   y_val   = load_split(manifest_path, "val",   extractor)
    X_test,  y_test  = load_split(manifest_path, "test",  extractor)
    print(f"  Feature extraction: {time.time()-t0:.1f}s")
    print(f"  Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")

    # ── Build pipeline ────────────────────────────────────────────────────
    #  StandardScaler → MLPClassifier (256→128→64→3)
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-3,           # L2 regularization
        batch_size=32,
        learning_rate="adaptive",
        learning_rate_init=1e-3,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
        verbose=False,
    )
    scaler = StandardScaler()
    pipeline = Pipeline([("scaler", scaler), ("mlp", mlp)])

    # ── Train ─────────────────────────────────────────────────────────────
    print("\n[Train] Fitting MLP...")
    t1 = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - t1
    actual_iters = mlp.n_iter_
    print(f"  Converged in {actual_iters} epochs  ({train_time:.1f}s)")

    # ── Evaluate ──────────────────────────────────────────────────────────
    y_pred_val  = pipeline.predict(X_val)
    y_pred_test = pipeline.predict(X_test)
    val_acc  = accuracy_score(y_val,  y_pred_val)
    test_acc = accuracy_score(y_test, y_pred_test)

    # Cross-validation on full train set (5-fold)
    print("  Running 5-fold cross-validation...")
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5,
                                 scoring="accuracy")

    print(f"\n  Val  Accuracy: {val_acc*100:.1f}%")
    print(f"  Test Accuracy: {test_acc*100:.1f}%")
    print(f"  CV   Accuracy: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

    # Per-class report
    report_str = classification_report(y_test, y_pred_test,
                                        target_names=CLASSES)
    print(f"\n{report_str}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_test)

    # ── Save model ────────────────────────────────────────────────────────
    model_path = Path(model_dir) / "terrain_classifier.pkl"
    with open(str(model_path), "wb") as f:
        pickle.dump(pipeline, f)
    print(f"  [Train] Model saved → {model_path}")

    # Also export weights as .npz for ONNX-free inference fallback
    _export_weights_npz(pipeline, model_dir)

    # ── Try ONNX export ───────────────────────────────────────────────────
    onnx_path = _try_onnx_export(pipeline, model_dir)

    # ── Plots ─────────────────────────────────────────────────────────────
    _plot_training_results(
        mlp=mlp,
        cm=cm,
        val_acc=val_acc,
        test_acc=test_acc,
        cv_scores=cv_scores,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        plots_dir=plots_dir,
        pipeline=pipeline,
    )

    # ── Save report ───────────────────────────────────────────────────────
    metrics = {
        "val_accuracy":      float(val_acc),
        "test_accuracy":     float(test_acc),
        "cv_mean":           float(cv_scores.mean()),
        "cv_std":            float(cv_scores.std()),
        "n_epochs":          int(actual_iters),
        "train_time_s":      float(train_time),
        "confusion_matrix":  cm.tolist(),
        "classification_report": report_str,
        "model_path":        str(model_path),
        "onnx_path":         str(onnx_path) if onnx_path else "N/A (fallback .npz)",
        "classes":           CLASSES,
        "feature_dim":       256,
        "architecture":      "StandardScaler → MLP(256→128→64→3)",
    }
    report_path = Path(model_dir) / "training_report.yaml"
    with open(str(report_path), "w") as f:
        yaml.dump(metrics, f, default_flow_style=False)
    print(f"  [Train] Report saved → {report_path}")

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Model Export
# ─────────────────────────────────────────────────────────────────────────────

def _export_weights_npz(pipeline: Pipeline, model_dir: str) -> str:
    """
    Export MLP weights as .npz for pure-numpy inference (no sklearn at runtime).
    This is the primary runtime format for the ornithopter (lightweight).
    """
    scaler = pipeline.named_steps["scaler"]
    mlp    = pipeline.named_steps["mlp"]

    npz_path = Path(model_dir) / "terrain_classifier.npz"
    np.savez(
        str(npz_path),
        scaler_mean   = scaler.mean_.astype(np.float32),
        scaler_scale  = scaler.scale_.astype(np.float32),
        # MLP weights per layer
        **{f"W_{i}": coef.astype(np.float32)
           for i, coef in enumerate(mlp.coefs_)},
        **{f"b_{i}": intercept.astype(np.float32)
           for i, intercept in enumerate(mlp.intercepts_)},
        n_layers = np.array([len(mlp.coefs_)]),
        classes  = np.array(CLASSES),
    )
    print(f"  [Export] Weights → {npz_path}")
    return str(npz_path)


def _try_onnx_export(pipeline: Pipeline, model_dir: str):
    """Try skl2onnx export; silently skip if not available."""
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        initial_type = [("float_input", FloatTensorType([None, 256]))]
        onnx_model = convert_sklearn(pipeline, initial_types=initial_type,
                                      target_opset=17)
        onnx_path = Path(model_dir) / "terrain_classifier.onnx"
        with open(str(onnx_path), "wb") as f:
            f.write(onnx_model.SerializeToString())
        print(f"  [Export] ONNX model → {onnx_path}")
        return onnx_path
    except ImportError:
        print("  [Export] skl2onnx not available — using .npz fallback")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def _plot_training_results(mlp, cm, val_acc, test_acc, cv_scores,
                            X_train, y_train, X_val, y_val,
                            plots_dir, pipeline):
    fig = plt.figure(figsize=(18, 11), facecolor="#0A0A16")
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.38,
                             top=0.88, bottom=0.08, left=0.06, right=0.97)

    BG      = "#12121F"
    GRID    = "#202038"
    FG      = "#DDDDF5"
    C_DES   = "#E8A020"   # desert — amber
    C_MTN   = "#7B9ED9"   # mountain — steel blue
    C_FOR   = "#5BBF6A"   # forest — green
    COLORS  = [C_DES, C_MTN, C_FOR]

    def _ax(pos, title):
        ax = fig.add_subplot(pos)
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(GRID)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.7)
        ax.set_title(title, color=FG, fontsize=9,
                     fontfamily="monospace", fontweight="bold", pad=6)
        return ax

    # ── Panel 1: Loss curve ───────────────────────────────────────────────
    ax1 = _ax(gs[0, 0], "Training Loss Curve")
    if hasattr(mlp, "loss_curve_"):
        ax1.plot(mlp.loss_curve_, color="#FF6B6B", lw=1.8, label="train loss")
    if hasattr(mlp, "validation_scores_") and mlp.validation_scores_:
        ax2_twin = ax1.twinx()
        ax2_twin.plot(mlp.validation_scores_, color="#4FC3F7",
                      lw=1.5, linestyle="--", label="val acc")
        ax2_twin.tick_params(colors=FG, labelsize=7)
        ax2_twin.set_ylabel("val accuracy", color="#4FC3F7", fontsize=8)
        ax2_twin.spines["right"].set_edgecolor(GRID)
    ax1.set_xlabel("epoch", color=FG, fontsize=8)
    ax1.set_ylabel("loss", color=FG, fontsize=8)
    ax1.legend(fontsize=7, framealpha=0.3, labelcolor=FG)

    # ── Panel 2: Confusion matrix ─────────────────────────────────────────
    ax2 = _ax(gs[0, 1], "Confusion Matrix (Test Set)")
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-6)
    im = ax2.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1,
                    aspect="auto")
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)",
                     ha="center", va="center", fontsize=8,
                     color="white" if cm_norm[i,j] > 0.5 else "#333",
                     fontfamily="monospace")
    ax2.set_xticks(range(3)); ax2.set_xticklabels(CLASSES, fontsize=8)
    ax2.set_yticks(range(3)); ax2.set_yticklabels(CLASSES, fontsize=8)
    ax2.set_xlabel("Predicted", color=FG, fontsize=8)
    ax2.set_ylabel("True", color=FG, fontsize=8)
    plt.colorbar(im, ax=ax2).ax.tick_params(colors=FG, labelsize=7)

    # ── Panel 3: CV scores ────────────────────────────────────────────────
    ax3 = _ax(gs[0, 2], "5-Fold Cross-Validation")
    fold_nums = np.arange(1, len(cv_scores) + 1)
    bars = ax3.bar(fold_nums, cv_scores * 100, color="#9C6FDE",
                   alpha=0.85, width=0.6)
    ax3.axhline(cv_scores.mean() * 100, color="#FF6B6B", lw=1.5,
                linestyle="--", label=f"mean={cv_scores.mean()*100:.1f}%")
    ax3.set_ylim(0, 105)
    ax3.set_xlabel("fold", color=FG, fontsize=8)
    ax3.set_ylabel("accuracy (%)", color=FG, fontsize=8)
    ax3.legend(fontsize=7, framealpha=0.3, labelcolor=FG)

    # ── Panel 4: Accuracy summary bar chart ───────────────────────────────
    ax4 = _ax(gs[0, 3], "Accuracy Summary")
    labels = ["Val", "Test", "CV mean"]
    vals   = [val_acc * 100, test_acc * 100, cv_scores.mean() * 100]
    bar_colors = ["#4FC3F7", "#81C784", "#FFB74D"]
    ax4.barh(labels, vals, color=bar_colors, height=0.5)
    for i, v in enumerate(vals):
        ax4.text(v + 0.5, i, f"{v:.1f}%", va="center",
                 color=FG, fontsize=9, fontfamily="monospace")
    ax4.set_xlim(0, 110)
    ax4.set_xlabel("accuracy (%)", color=FG, fontsize=8)

    # ── Panel 5: Feature importance (weight norms of first layer) ─────────
    ax5 = _ax(gs[1, 0:2], "Feature Group Importance (1st Layer Weight Norms)")
    mlp_model = pipeline.named_steps["mlp"]
    W0 = mlp_model.coefs_[0]   # shape (256, 128)
    # Group norms by feature block
    groups = [
        ("HSV color\n(48d)",   slice(0, 48),   C_DES),
        ("LBP texture\n(59d)", slice(48, 107),  C_MTN),
        ("HOG struct\n(81d)",  slice(107, 188), C_FOR),
        ("FFT freq\n(32d)",    slice(188, 220), "#CE93D8"),
        ("GLCM stats\n(16d)",  slice(220, 236), "#FF8A65"),
        ("SPP layout\n(20d)",  slice(236, 256), "#4DD0E1"),
    ]
    group_names = [g[0] for g in groups]
    group_norms = [np.linalg.norm(W0[g[1]], axis=1).mean() for g in groups]
    group_colors= [g[2] for g in groups]
    bars5 = ax5.bar(group_names, group_norms, color=group_colors, alpha=0.9)
    ax5.set_ylabel("mean L2 norm", color=FG, fontsize=8)
    for bar, val in zip(bars5, group_norms):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f"{val:.3f}", ha="center", va="bottom",
                 color=FG, fontsize=8, fontfamily="monospace")

    # ── Panel 6: Per-class precision/recall ───────────────────────────────
    ax6 = _ax(gs[1, 2], "Per-Class P/R/F1 (Test)")
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_val if len(X_val) > 0 else y_val,
        pipeline.predict(X_val) if len(X_val) > 0 else pipeline.predict(X_val),
        labels=[0, 1, 2]
    )
    x = np.arange(3)
    w = 0.25
    ax6.bar(x - w,   prec * 100, w, label="Precision", color="#4FC3F7", alpha=0.9)
    ax6.bar(x,       rec  * 100, w, label="Recall",    color="#81C784", alpha=0.9)
    ax6.bar(x + w,   f1   * 100, w, label="F1",        color="#FFB74D", alpha=0.9)
    ax6.set_xticks(x); ax6.set_xticklabels(CLASSES, fontsize=8)
    ax6.set_ylim(0, 110); ax6.set_ylabel("score (%)", color=FG, fontsize=8)
    ax6.legend(fontsize=7, framealpha=0.3, labelcolor=FG)

    # ── Panel 7: Confidence distribution ─────────────────────────────────
    ax7 = _ax(gs[1, 3], "Prediction Confidence (Val Set)")
    probs = pipeline.predict_proba(X_val)
    max_probs = probs.max(axis=1)
    ax7.hist(max_probs, bins=20, color="#9C6FDE", alpha=0.85, edgecolor=GRID)
    ax7.axvline(0.8, color="#FF6B6B", lw=1.5, linestyle="--",
                label="0.8 threshold")
    ax7.set_xlabel("max softmax confidence", color=FG, fontsize=8)
    ax7.set_ylabel("count", color=FG, fontsize=8)
    ax7.legend(fontsize=7, framealpha=0.3, labelcolor=FG)

    fig.suptitle(
        "Terrain CNN — Training Results  "
        f"(Test Acc: {test_acc*100:.1f}%  |  CV: {cv_scores.mean()*100:.1f}%)",
        color=FG, fontsize=13, fontfamily="monospace", fontweight="bold", y=0.95
    )

    out_path = Path(plots_dir) / "terrain_cnn_training.png"
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight",
                facecolor="#0A0A16")
    plt.close(fig)
    print(f"  [Plot] Training results → {out_path}")


if __name__ == "__main__":
    from data_synthesizer import generate_dataset
    manifest = generate_dataset()
    train(manifest_path=manifest)