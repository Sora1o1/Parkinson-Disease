"""Subject-wise cross-validation and clinical evaluation metrics without data leakage."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .config import N_SPLITS, RANDOM_STATE
from .features import VoiceFeatureEngineer
from .sampling import apply_smote


def build_subject_splitter(
    strategy: str = "stratified_group",
    n_splits: int = N_SPLITS,
) -> Any:
    """Return a subject-aware cross-validation splitter."""
    if strategy == "stratified_group":
        return StratifiedGroupKFold(n_splits=n_splits)
    if strategy == "group":
        return GroupKFold(n_splits=n_splits)
    raise ValueError(f"Unsupported CV strategy '{strategy}'. Expected 'stratified_group' or 'group'.")


def assert_no_subject_overlap(
    groups: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    """Raise AssertionError if any subject appears in both training and test folds."""
    train_subjects = set(groups.iloc[train_idx].unique())
    test_subjects = set(groups.iloc[test_idx].unique())
    overlap = train_subjects & test_subjects
    if overlap:
        raise AssertionError(f"Subject leakage detected across fold split: {sorted(overlap)}")


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute classification metrics including clinical sensitivity and specificity."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_prob is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    return metrics


def evaluate_subject_cv(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    model_name: str,
    strategy: str = "stratified_group",
    n_splits: int = N_SPLITS,
    use_feature_engineering: bool = False,
    use_smote: bool = True,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Evaluate an estimator with leak-free subject-wise cross-validation.

    All preprocessing (feature engineering, StandardScaler, and optional SMOTE)
    is fitted strictly inside each training fold.
    """
    splitter = build_subject_splitter(strategy=strategy, n_splits=n_splits)

    fold_records: List[Dict[str, Any]] = []
    oof_y_true = np.zeros(len(y), dtype=int)
    oof_y_pred = np.zeros(len(y), dtype=int)
    oof_y_prob = np.zeros(len(y), dtype=float)

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        assert_no_subject_overlap(groups, train_idx, test_idx)

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx].to_numpy()
        y_test = y.iloc[test_idx].to_numpy()

        if use_feature_engineering:
            fe = VoiceFeatureEngineer()
            X_train_proc = fe.fit_transform(X_train)
            X_test_proc = fe.transform(X_test)
        else:
            X_train_proc = X_train
            X_test_proc = X_test

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_proc)
        X_test_scaled = scaler.transform(X_test_proc)

        if use_smote:
            X_fit, y_fit = apply_smote(X_train_scaled, y_train, random_state=random_state + fold_idx)
        else:
            X_fit, y_fit = X_train_scaled, y_train

        clf = clone(estimator)
        clf.fit(X_fit, y_fit)

        y_pred = clf.predict(X_test_scaled)
        if hasattr(clf, "predict_proba"):
            y_prob = clf.predict_proba(X_test_scaled)[:, 1]
        elif hasattr(clf, "decision_function"):
            decision = clf.decision_function(X_test_scaled)
            y_prob = 1.0 / (1.0 + np.exp(-decision))
        else:
            y_prob = y_pred.astype(float)

        fold_metrics = compute_binary_metrics(y_test, y_pred, y_prob)
        fold_metrics.update(
            {
                "model": model_name,
                "fold": fold_idx,
                "n_train_samples": int(len(train_idx)),
                "n_test_samples": int(len(test_idx)),
                "n_train_subjects": int(groups.iloc[train_idx].nunique()),
                "n_test_subjects": int(groups.iloc[test_idx].nunique()),
            }
        )
        fold_records.append(fold_metrics)

        oof_y_true[test_idx] = y_test
        oof_y_pred[test_idx] = y_pred
        oof_y_prob[test_idx] = y_prob

    fold_df = pd.DataFrame(fold_records)
    metric_keys = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "pr_auc",
    ]

    summary: Dict[str, Any] = {
        "model": model_name,
        "feature_engineering": use_feature_engineering,
        "smote": use_smote,
        "cv_strategy": strategy,
        "n_splits": n_splits,
    }
    for key in metric_keys:
        summary[f"{key}_mean"] = float(np.nanmean(fold_df[key]))
        summary[f"{key}_std"] = float(np.nanstd(fold_df[key]))

    oof_metrics = compute_binary_metrics(oof_y_true, oof_y_pred, oof_y_prob)
    summary["oof_f1"] = oof_metrics["f1"]
    summary["oof_roc_auc"] = oof_metrics["roc_auc"]

    return {
        "summary": summary,
        "fold_records": fold_records,
        "oof_y_true": oof_y_true,
        "oof_y_pred": oof_y_pred,
        "oof_y_prob": oof_y_prob,
    }
