"""Reproducible CLI to benchmark, tune, evaluate, and persist the Parkinson's pipeline."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_STATE,
    RESULTS_DIR,
)
from src.data import get_dataset_summary, load_parkinsons_dataset
from src.features import VoiceFeatureEngineer
from src.interpretability import compute_cv_permutation_importance
from src.models import get_candidate_models
from src.sampling import apply_smote
from src.tuning import find_optimal_f1_threshold, get_param_grids, tune_model_subject_cv
from src.validation import evaluate_subject_cv
from src.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_pr_curves,
    plot_subject_distribution,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Parkinson's voice classifiers with subject-wise CV."
    )
    parser.add_argument("--n-splits", type=int, default=N_SPLITS, help="Number of CV folds.")
    parser.add_argument("--no-smote", action="store_true", help="Disable fold-level SMOTE.")
    parser.add_argument("--no-fe", action="store_true", help="Disable engineered voice features.")
    return parser.parse_args()


def fit_final_inference_pipeline(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    use_feature_engineering: bool,
    use_smote: bool,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Fit preprocessing on raw data and classifier on fold-consistent resampled features."""
    steps = []
    if use_feature_engineering:
        fe = VoiceFeatureEngineer()
        X_proc = fe.fit_transform(X)
        steps.append(("feature_engineering", fe))
    else:
        X_proc = X[FEATURE_COLUMNS].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_proc)
    steps.append(("scaler", scaler))

    if use_smote:
        X_fit, y_fit = apply_smote(X_scaled, y.to_numpy(), random_state=random_state)
    else:
        X_fit, y_fit = X_scaled, y.to_numpy()

    clf = clone(estimator)
    clf.fit(X_fit, y_fit)
    steps.append(("classifier", clf))

    return Pipeline(steps)


def main() -> None:
    args = parse_args()
    use_smote = not args.no_smote
    use_fe = not args.no_fe

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups, df = load_parkinsons_dataset()
    dataset_summary = get_dataset_summary(df)
    print(
        f"Loaded {dataset_summary['n_recordings']} recordings across "
        f"{dataset_summary['n_subjects']} unique subjects "
        f"({dataset_summary['n_parkinsons_subjects']} PD, "
        f"{dataset_summary['n_healthy_subjects']} healthy)."
    )

    # 1. Benchmark baseline candidate models with StratifiedGroupKFold
    candidates = get_candidate_models(random_state=RANDOM_STATE)
    baseline_summaries: List[Dict[str, Any]] = []
    all_fold_records: List[Dict[str, Any]] = []

    for model_name, estimator in candidates.items():
        res = evaluate_subject_cv(
            estimator=estimator,
            X=X,
            y=y,
            groups=groups,
            model_name=model_name,
            strategy="stratified_group",
            n_splits=args.n_splits,
            use_feature_engineering=use_fe,
            use_smote=use_smote,
            random_state=RANDOM_STATE,
        )
        baseline_summaries.append(res["summary"])
        all_fold_records.extend(res["fold_records"])

    comparison_df = pd.DataFrame(baseline_summaries).sort_values(
        by=["f1_mean", "roc_auc_mean"], ascending=False, ignore_index=True
    )
    comparison_df.to_csv(RESULTS_DIR / "cv_model_comparison.csv", index=False)
    pd.DataFrame(all_fold_records).to_csv(RESULTS_DIR / "fold_metrics.csv", index=False)

    print("\n=== Baseline Candidate Benchmark (5-Fold StratifiedGroupKFold) ===")
    print(
        comparison_df[
            ["model", "f1_mean", "f1_std", "balanced_accuracy_mean", "roc_auc_mean"]
        ].to_string(index=False)
    )

    # 2. Subject-wise hyperparameter tuning
    param_grids = get_param_grids()
    tuned_summaries: List[Dict[str, Any]] = []
    tuned_results: Dict[str, Dict[str, Any]] = {}

    for model_name, grid in param_grids.items():
        tuned = tune_model_subject_cv(
            base_estimator=candidates[model_name],
            param_grid=grid,
            X=X,
            y=y,
            groups=groups,
            model_name=model_name,
            use_feature_engineering=use_fe,
            use_smote=use_smote,
            n_splits=args.n_splits,
            random_state=RANDOM_STATE,
        )
        summary = dict(tuned["best_eval"]["summary"])
        summary["best_params"] = json.dumps(tuned["best_params"])
        tuned_summaries.append(summary)
        tuned_results[model_name] = tuned

    tuned_df = pd.DataFrame(tuned_summaries).sort_values(
        by=["f1_mean", "roc_auc_mean"], ascending=False, ignore_index=True
    )
    tuned_df.to_csv(RESULTS_DIR / "tuned_model_comparison.csv", index=False)

    best_row = tuned_df.iloc[0]
    best_model_name = str(best_row["model"])
    best_bundle = tuned_results[best_model_name]
    best_eval = best_bundle["best_eval"]

    opt_threshold, oof_opt_f1 = find_optimal_f1_threshold(
        best_eval["oof_y_true"], best_eval["oof_y_prob"]
    )

    print(f"\nBest Tuned Model: {best_model_name}")
    print(f"Best Params: {best_bundle['best_params']}")
    print(
        f"CV F1: {best_row['f1_mean']:.4f} ± {best_row['f1_std']:.4f} | "
        f"Balanced Acc: {best_row['balanced_accuracy_mean']:.4f} ± {best_row['balanced_accuracy_std']:.4f} | "
        f"ROC-AUC: {best_row['roc_auc_mean']:.4f} ± {best_row['roc_auc_std']:.4f}"
    )
    print(f"OOF Calibrated Threshold: {opt_threshold:.2f} (OOF F1={oof_opt_f1:.4f})")

    # 3. Held-out CV permutation importance for the best model
    importance_df = compute_cv_permutation_importance(
        estimator=best_bundle["best_estimator"],
        X=X,
        y=y,
        groups=groups,
        use_feature_engineering=use_fe,
        use_smote=use_smote,
        n_splits=args.n_splits,
        n_repeats=10,
        random_state=RANDOM_STATE,
    )
    importance_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # 4. Generate figures
    plot_subject_distribution(df, FIGURES_DIR / "subject_distribution.png")
    plot_model_comparison(comparison_df, FIGURES_DIR / "model_comparison.png")
    plot_confusion_matrix(
        best_eval["oof_y_true"],
        best_eval["oof_y_pred"],
        best_model_name,
        FIGURES_DIR / "confusion_matrix.png",
    )
    plot_feature_importance(importance_df, FIGURES_DIR / "feature_importance.png")

    top_three = tuned_df["model"].head(3).tolist()
    oof_curves = {
        name: {
            "y_true": tuned_results[name]["best_eval"]["oof_y_true"],
            "y_prob": tuned_results[name]["best_eval"]["oof_y_prob"],
        }
        for name in top_three
    }
    plot_roc_pr_curves(oof_curves, FIGURES_DIR / "roc_pr_curves.png")

    # 5. Persist final inference pipeline and metadata
    final_pipeline = fit_final_inference_pipeline(
        estimator=best_bundle["best_estimator"],
        X=X,
        y=y,
        use_feature_engineering=use_fe,
        use_smote=use_smote,
        random_state=RANDOM_STATE,
    )
    model_path = MODELS_DIR / "best_parkinsons_model.joblib"
    joblib.dump(final_pipeline, model_path)

    metadata = {
        "best_model": best_model_name,
        "best_params": best_bundle["best_params"],
        "cv_strategy": f"{args.n_splits}-fold StratifiedGroupKFold by subject_id",
        "use_feature_engineering": use_fe,
        "use_smote_in_folds": use_smote,
        "default_threshold": 0.5,
        "oof_calibrated_threshold": opt_threshold,
        "metrics": {
            "f1_mean": float(best_row["f1_mean"]),
            "f1_std": float(best_row["f1_std"]),
            "accuracy_mean": float(best_row["accuracy_mean"]),
            "accuracy_std": float(best_row["accuracy_std"]),
            "balanced_accuracy_mean": float(best_row["balanced_accuracy_mean"]),
            "balanced_accuracy_std": float(best_row["balanced_accuracy_std"]),
            "precision_mean": float(best_row["precision_mean"]),
            "precision_std": float(best_row["precision_std"]),
            "recall_mean": float(best_row["recall_mean"]),
            "recall_std": float(best_row["recall_std"]),
            "specificity_mean": float(best_row["specificity_mean"]),
            "specificity_std": float(best_row["specificity_std"]),
            "roc_auc_mean": float(best_row["roc_auc_mean"]),
            "roc_auc_std": float(best_row["roc_auc_std"]),
            "pr_auc_mean": float(best_row["pr_auc_mean"]),
            "pr_auc_std": float(best_row["pr_auc_std"]),
        },
        "dataset": dataset_summary,
        "feature_columns": FEATURE_COLUMNS,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(RESULTS_DIR / "validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved model artifact to {model_path}")
    print(f"Saved metrics to {RESULTS_DIR} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
