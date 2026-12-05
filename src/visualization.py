"""Matplotlib visualization helpers for subject-wise evaluation and EDA."""

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from .config import SUBJECT_COLUMN, TARGET_COLUMN


def plot_model_comparison(comparison_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot cross-validated F1 and ROC-AUC scores with standard deviation error bars."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = comparison_df.sort_values("f1_mean", ascending=True)

    y_pos = np.arange(len(ordered))
    height = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(
        y_pos - height / 2,
        ordered["f1_mean"],
        height=height,
        xerr=ordered["f1_std"],
        capsize=3,
        color="#2a9d8f",
        label="F1-Score (mean ± std)",
    )
    ax.barh(
        y_pos + height / 2,
        ordered["roc_auc_mean"],
        height=height,
        xerr=ordered["roc_auc_std"],
        capsize=3,
        color="#264653",
        label="ROC-AUC (mean ± std)",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ordered["model"])
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Score (5-Fold StratifiedGroupKFold)")
    ax.set_title("Parkinson's Voice Classification — Subject-Wise CV Comparison")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")

    for i, (f1_val, auc_val) in enumerate(zip(ordered["f1_mean"], ordered["roc_auc_mean"])):
        ax.text(f1_val + 0.01, i - height / 2, f"{f1_val:.3f}", va="center", fontsize=8)
        ax.text(auc_val + 0.01, i + height / 2, f"{auc_val:.3f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_roc_pr_curves(
    oof_curves: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
) -> Path:
    """Plot out-of-fold ROC and Precision-Recall curves for top models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))

    for name, arrays in oof_curves.items():
        y_true = arrays["y_true"]
        y_prob = arrays["y_prob"]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_val = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_val:.3f})")

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_val = auc(recall, precision)
        ax_pr.plot(recall, precision, linewidth=2, label=f"{name} (PR-AUC = {pr_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title("Out-of-Fold ROC Curves")
    ax_roc.grid(alpha=0.3)
    ax_roc.legend(loc="lower right", fontsize=8)

    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Out-of-Fold Precision-Recall Curves")
    ax_pr.grid(alpha=0.3)
    ax_pr.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path,
) -> Path:
    """Plot aggregated out-of-fold confusion matrix with counts and row percentages."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, where=row_sums != 0) * 100.0

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Healthy (0)", "Parkinson's (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=f"Aggregated Out-of-Fold Confusion Matrix\n({model_name})",
    )

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_feature_importance(
    importance_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 12,
) -> Path:
    """Plot top biomarkers by held-out cross-validated permutation importance."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top = importance_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(
        top["Feature"],
        top["Importance"],
        xerr=top["Std"],
        capsize=3,
        color="#e76f51",
        alpha=0.9,
    )
    ax.set_xlabel("Mean F1 Drop on Held-Out Subject Folds")
    ax.set_title(f"Top {len(top)} Voice Biomarkers (CV Permutation Importance)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_subject_distribution(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot number of voice recordings per subject grouped by clinical status."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped = (
        df.groupby(SUBJECT_COLUMN)[TARGET_COLUMN]
        .agg(["count", "first"])
        .sort_values(["first", "count"], ascending=[True, False])
    )
    colors = ["#2a9d8f" if status == 0 else "#e63946" for status in grouped["first"]]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(range(len(grouped)), grouped["count"], color=colors)
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels([idx.replace("phon_R01_", "") for idx in grouped.index], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Recordings per Subject")
    ax.set_title("Oxford Parkinson's Dataset: Recordings per Subject (32 Subjects, 195 Samples)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="#2a9d8f", label="Healthy (8 subjects, 48 recordings)"),
            Patch(facecolor="#e63946", label="Parkinson's (24 subjects, 147 recordings)"),
        ],
        loc="upper right",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
