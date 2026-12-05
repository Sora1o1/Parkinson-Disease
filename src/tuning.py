"""Subject-wise hyperparameter tuning and decision threshold analysis."""

from itertools import product
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import f1_score

from .config import N_SPLITS, RANDOM_STATE
from .validation import evaluate_subject_cv


def get_param_grids() -> Dict[str, Dict[str, List[Any]]]:
    """Return compact, domain-appropriate parameter grids for top candidate families."""
    return {
        "Random Forest": {
            "n_estimators": [150, 300],
            "max_depth": [None, 6, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        "Extra Trees": {
            "n_estimators": [150, 300],
            "max_depth": [None, 8],
            "min_samples_leaf": [1, 2],
        },
        "Gradient Boosting": {
            "n_estimators": [80, 150],
            "learning_rate": [0.03, 0.08],
            "max_depth": [2, 3],
        },
        "SVM (RBF)": {
            "C": [0.5, 1.0, 3.0, 10.0],
            "gamma": ["scale", 0.05, 0.1],
        },
        "Logistic Regression": {
            "C": [0.1, 0.5, 1.0, 5.0],
        },
    }


def _expand_grid(param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def tune_model_subject_cv(
    base_estimator: BaseEstimator,
    param_grid: Dict[str, List[Any]],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    model_name: str,
    use_feature_engineering: bool = True,
    use_smote: bool = True,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Select hyperparameters using leak-free subject-wise cross-validation."""
    candidates = _expand_grid(param_grid)
    best_score = -1.0
    best_params: Dict[str, Any] = {}
    best_eval: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    for params in candidates:
        est = clone(base_estimator).set_params(**params)
        eval_res = evaluate_subject_cv(
            estimator=est,
            X=X,
            y=y,
            groups=groups,
            model_name=model_name,
            strategy="stratified_group",
            n_splits=n_splits,
            use_feature_engineering=use_feature_engineering,
            use_smote=use_smote,
            random_state=random_state,
        )
        score = eval_res["summary"]["f1_mean"]
        history.append({"params": params, "f1_mean": score, "roc_auc_mean": eval_res["summary"]["roc_auc_mean"]})

        if score > best_score:
            best_score = score
            best_params = params
            best_eval = eval_res

    best_estimator = clone(base_estimator).set_params(**best_params)
    return {
        "model_name": model_name,
        "best_params": best_params,
        "best_estimator": best_estimator,
        "best_eval": best_eval,
        "search_history": history,
    }


def find_optimal_f1_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_thresh: float = 0.25,
    max_thresh: float = 0.75,
    steps: int = 51,
) -> Tuple[float, float]:
    """Find the probability threshold maximizing F1 on out-of-fold predictions."""
    thresholds = np.linspace(min_thresh, max_thresh, steps)
    best_t = 0.5
    best_f1 = -1.0
    for thresh in thresholds:
        preds = (y_prob >= thresh).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(round(thresh, 4))
    return best_t, best_f1
