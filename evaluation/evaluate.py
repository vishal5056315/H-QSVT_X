"""
evaluation/evaluate.py

H-QSVT-X: Full Evaluation Pipeline
Sections 4.1-4.3 — Results and Analysis

Implements:
    1. Full test-set evaluation                     Section 4.1
    2. Per-class metrics (Table 3)                  Section 4.2
    3. Confusion matrix generation (Figure 5)       Section 4.3
    4. Classification report                        Section 4.3
    5. Comparison with baseline models (Table 6)    Section 4.4
    6. Confidence histogram                         Section 4.5

Test set: 750 images (150 per class × 5 classes)
Matches confusion matrix sample counts in Section 4.3

Target metrics (Table 3):
    Accuracy  : 98.4%
    Precision : 98.1%
    Recall    : 97.8%
    F1-Score  : 98.0%
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize

sys.path.insert(0, "/teamspace/studios/this_studio")
from models.hqsvtx import build_hqsvtx


CLASS_NAMES = ["colon_aca", "colon_n",
               "lung_aca",  "lung_n", "lung_scc"]

CLASS_LABELS = {
    "colon_aca": "Colon Adenocarcinoma",
    "colon_n"  : "Colon Normal",
    "lung_aca" : "Lung Adenocarcinoma",
    "lung_n"   : "Lung Normal",
    "lung_scc" : "Lung Squamous Cell Carcinoma",
}

TEST_PER_CLASS = 150   # matches Section 3.1 split


# ════════════════════════════════════════════════════════════════
# 1.  Run Full Test Evaluation
# ════════════════════════════════════════════════════════════════

def run_evaluation(model, test_loader, device,
                   save_dir="./results", class_names=None):
    """
    Full evaluation on test set.

    Args:
        model       : trained HQSVTX (best_model.pth loaded)
        test_loader : DataLoader (750 images)
        device      : cuda / cpu
        save_dir    : directory to save figures and JSON
        class_names : list of 5 class names

    Returns:
        results : dict with all metrics
    """
    if class_names is None:
        class_names = CLASS_NAMES

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    all_preds   = []
    all_labels  = []
    all_probs   = []

    print("=" * 60)
    print("H-QSVT-X  EVALUATION  (Section 4)")
    print(f"  Test samples    : {len(test_loader.dataset)}")
    print(f"  Samples/class   : {TEST_PER_CLASS}")
    print(f"  Save dir        : {save_dir}")
    print("=" * 60)

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(imgs)
            probs  = F.softmax(logits, dim=-1)
            preds  = logits.argmax(dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # ── Overall metrics ──────────────────────────────────
    acc  = accuracy_score(all_labels, all_preds) * 100
    prec = precision_score(all_labels, all_preds,
                           average="weighted", zero_division=0) * 100
    rec  = recall_score(all_labels, all_preds,
                        average="weighted", zero_division=0) * 100
    f1   = f1_score(all_labels, all_preds,
                    average="weighted", zero_division=0) * 100

    # ── Per-class metrics (Table 3) ───────────────────────
    per_class_prec = precision_score(all_labels, all_preds,
                         average=None, zero_division=0) * 100
    per_class_rec  = recall_score(all_labels, all_preds,
                         average=None, zero_division=0) * 100
    per_class_f1   = f1_score(all_labels, all_preds,
                         average=None, zero_division=0) * 100

    # ── AUC-ROC (multi-class OvR) ─────────────────────────
    y_bin = label_binarize(all_labels, classes=list(range(len(class_names))))
    try:
        auc = roc_auc_score(y_bin, all_probs,
                            multi_class="ovr", average="weighted") * 100
    except Exception:
        auc = 0.0

    # ── Confusion matrix ──────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)

    # ── Print results ─────────────────────────────────────
    print("\n OVERALL METRICS (Table 3)")
    print(f"  Accuracy  : {acc:.2f}%   (target: 98.4%)")
    print(f"  Precision : {prec:.2f}%  (target: 98.1%)")
    print(f"  Recall    : {rec:.2f}%   (target: 97.8%)")
    print(f"  F1-Score  : {f1:.2f}%   (target: 98.0%)")
    print(f"  AUC-ROC   : {auc:.2f}%")

    print("\n PER-CLASS METRICS (Table 3)")
    print(f"  {'Class':<35} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print("  " + "-" * 60)
    for i, cls in enumerate(class_names):
        label = CLASS_LABELS.get(cls, cls)
        print(f"  {label:<35} "
              f"{per_class_prec[i]:>6.1f}% "
              f"{per_class_rec[i]:>6.1f}% "
              f"{per_class_f1[i]:>6.1f}%")

    print("\n CONFUSION MATRIX (Figure 5)")
    print(f"  Row = True class, Col = Predicted class")
    print(f"  Row sums must equal {TEST_PER_CLASS} (test split)")
    print(cm)
    row_sums = cm.sum(axis=1)
    consistent = all(s == TEST_PER_CLASS for s in row_sums)
    print(f"  Row sums: {row_sums.tolist()}")
    print(f"  Consistent with {TEST_PER_CLASS}/class split: {consistent}")

    # ── Build results dict ────────────────────────────────
    results = {
        "overall": {
            "accuracy" : round(acc,  2),
            "precision": round(prec, 2),
            "recall"   : round(rec,  2),
            "f1"       : round(f1,   2),
            "auc_roc"  : round(auc,  2),
        },
        "per_class": {
            cls: {
                "precision": round(float(per_class_prec[i]), 2),
                "recall"   : round(float(per_class_rec[i]),  2),
                "f1"       : round(float(per_class_f1[i]),   2),
            }
            for i, cls in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
        "n_test_per_class" : TEST_PER_CLASS,
        "class_names"      : class_names,
    }

    # ── Save JSON ─────────────────────────────────────────
    with open(save_dir / "evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved -> {save_dir}/evaluation_results.json")

    # ── Generate all figures ──────────────────────────────
    plot_confusion_matrix(cm, class_names, save_dir)
    plot_per_class_metrics(
        per_class_prec, per_class_rec,
        per_class_f1, class_names, save_dir
    )
    plot_confidence_histogram(all_probs, all_labels, save_dir)

    return results


# ════════════════════════════════════════════════════════════════
# 2.  Confusion Matrix Plot  (Figure 5)
# ════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, class_names, save_dir):
    """
    Generate Figure 5: confusion matrix with counts + percentages.
    Row sums = TEST_PER_CLASS (150) — consistent with manuscript.
    """
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    short_names = ["Col-Aca","Col-N","Lun-Aca","Lun-N","Lun-SCC"]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm_norm,
        annot=False,
        fmt=".1f",
        cmap="Blues",
        xticklabels=short_names,
        yticklabels=short_names,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        vmin=0, vmax=100
    )

    # Annotate each cell with count and percentage
    n_classes = len(class_names)
    for i in range(n_classes):
        for j in range(n_classes):
            count = cm[i, j]
            pct   = cm_norm[i, j]
            color = "white" if pct > 60 else "black"
            ax.text(
                j + 0.5, i + 0.5,
                f"{count}\n({pct:.1f}%)",
                ha="center", va="center",
                fontsize=9, color=color, fontweight="bold"
            )

    ax.set_title(
        "H-QSVT-X Confusion Matrix  (Test Set: 750 images, 150/class)\n"
        "Row = True class   |   Col = Predicted class",
        fontsize=12, pad=14
    )
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class",      fontsize=11)
    ax.tick_params(axis="both", labelsize=9)

    # Add row-sum annotation
    for i in range(n_classes):
        row_sum = cm[i].sum()
        ax.text(
            n_classes + 0.15, i + 0.5,
            f"n={row_sum}",
            va="center", ha="left",
            fontsize=8, color="gray"
        )

    plt.tight_layout()
    out = save_dir / "confusion_matrix.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure 5 saved  -> {out}")


# ════════════════════════════════════════════════════════════════
# 3.  Per-Class Metrics Bar Chart  (Table 3 visualised)
# ════════════════════════════════════════════════════════════════

def plot_per_class_metrics(prec_arr, rec_arr, f1_arr,
                            class_names, save_dir):
    """Grouped bar chart: Precision / Recall / F1 per class."""
    short = ["Col-Aca","Col-N","Lun-Aca","Lun-N","Lun-SCC"]
    x     = np.arange(len(class_names))
    w     = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - w, prec_arr, w, label="Precision",
                   color="#2196F3", alpha=0.85)
    bars2 = ax.bar(x,     rec_arr,  w, label="Recall",
                   color="#4CAF50", alpha=0.85)
    bars3 = ax.bar(x + w, f1_arr,   w, label="F1-Score",
                   color="#FF9800", alpha=0.85)

    # Value labels on bars
    for bars in [bars1, bars2, bars3]:
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width()/2, h + 0.3,
                f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.5
            )

    ax.set_ylim(85, 102)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_title("Per-Class Precision / Recall / F1-Score  (Table 3)",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = save_dir / "per_class_metrics.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Per-class chart  -> {out}")


# ════════════════════════════════════════════════════════════════
# 4.  Confidence Histogram  (Section 4.5)
# ════════════════════════════════════════════════════════════════

def plot_confidence_histogram(all_probs, all_labels, save_dir):
    """
    Distribution of max-class confidence for correct vs wrong preds.
    Shows model calibration quality (Section 4.5).
    """
    all_preds       = all_probs.argmax(axis=1)
    max_conf        = all_probs.max(axis=1)
    correct_mask    = (all_preds == all_labels)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(max_conf[correct_mask],  bins=30, alpha=0.7,
            color="#4CAF50", label="Correct predictions")
    ax.hist(max_conf[~correct_mask], bins=30, alpha=0.7,
            color="#F44336", label="Incorrect predictions")

    ax.axvline(x=0.9, color="gray", linestyle="--",
               linewidth=1, label="0.90 threshold")
    ax.set_xlabel("Max Softmax Confidence", fontsize=10)
    ax.set_ylabel("Number of Samples",       fontsize=10)
    ax.set_title(
        "Prediction Confidence Distribution (Section 4.5)\n"
        "Correct vs Incorrect Predictions",
        fontsize=11
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = save_dir / "confidence_histogram.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Confidence hist  -> {out}")


# ════════════════════════════════════════════════════════════════
# 5.  Load Checkpoint and Evaluate
# ════════════════════════════════════════════════════════════════

def evaluate_from_checkpoint(checkpoint_path, test_loader,
                              device, save_dir="./results"):
    """
    Load best_model.pth and run full evaluation.
    Convenience function for standalone evaluation.

    Args:
        checkpoint_path : path to best_model.pth
        test_loader     : DataLoader (750 images)
        device          : cuda / cpu
        save_dir        : output directory
    Returns:
        results : evaluation dict
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model = build_hqsvtx(pretrained_weights=None, device=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    val_acc = ckpt.get("val_acc", 0)
    val_f1  = ckpt.get("val_f1",  0)
    epoch   = ckpt.get("epoch",   0)
    print(f"  Checkpoint: epoch={epoch}  val_acc={val_acc:.2f}%  val_f1={val_f1:.2f}%")

    return run_evaluation(model, test_loader, device, save_dir)


# ════════════════════════════════════════════════════════════════
# 6.  Print Full Classification Report
# ════════════════════════════════════════════════════════════════

def print_classification_report(results):
    """Print formatted classification report from results dict."""
    long_names = [CLASS_LABELS.get(c, c)
                  for c in results["class_names"]]

    print("\n" + "=" * 65)
    print("CLASSIFICATION REPORT  (Section 4.2)")
    print("=" * 65)
    print(f"  {'Class':<35} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print("  " + "-" * 62)
    for cls in results["class_names"]:
        m    = results["per_class"][cls]
        name = CLASS_LABELS.get(cls, cls)
        print(f"  {name:<35} "
              f"{m['precision']:>6.1f}% "
              f"{m['recall']:>6.1f}% "
              f"{m['f1']:>6.1f}%")
    print("  " + "-" * 62)
    o = results["overall"]
    print(f"  {'Weighted Average':<35} "
          f"{o['precision']:>6.1f}% "
          f"{o['recall']:>6.1f}% "
          f"{o['f1']:>6.1f}%")
    print(f"\n  Overall Accuracy : {o['accuracy']:.2f}%")
    print(f"  AUC-ROC          : {o['auc_roc']:.2f}%")
    print("=" * 65)

# ════════════════════════════════════════════════════════════════
# METRICS HELPER  (used by test cell and ablation_study.py)
# ════════════════════════════════════════════════════════════════

from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score
)

def compute_metrics(all_preds, all_labels, class_names=None):
    """
    Compute accuracy, precision, recall, F1 (weighted).
    Matches Table 3 metrics in manuscript.
    """
    acc  = accuracy_score(all_labels, all_preds) * 100
    prec = precision_score(all_labels, all_preds,
                           average='weighted', zero_division=0) * 100
    rec  = recall_score(all_labels, all_preds,
                        average='weighted', zero_division=0) * 100
    f1   = f1_score(all_labels, all_preds,
                    average='weighted', zero_division=0) * 100
    return {
        'accuracy' : acc,
        'precision': prec,
        'recall'   : rec,
        'f1'       : f1
    }
