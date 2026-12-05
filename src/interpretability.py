"""Cross-validated permutation importance and tree-based biomarker ranking."""

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler

from .config import N_SPLITS, RANDOM_STATE
from .features import VoiceFeatureEngineer
from .sampling import apply_smote
from .validation import assert_no_subject_overlap, build_subject_splitter


def compute_cv_permutation_importance(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    use_feature_engineering: bool = True,
    use_smote: bool = True,
    n_splits: int = N_SPLITS,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute permutation importance on held-out subject folds across CV splits."""
    splitter = build_subject_splitter(strategy="stratified_group", n_splits=n_splits)
    fold_importances: List[np.ndarray] = []
    feature_names: List[str] = []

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
            feature_names = list(X_train_proc.columns)
        else:
            X_train_proc = X_train
            X_test_proc = X_test
            feature_names = list(X.columns)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_proc)
        X_test_scaled = scaler.transform(X_test_proc)

        if use_smote:
            X_fit, y_fit = apply_smote(X_train_scaled, y_train, random_state=random_state + fold_idx)
        else:
            X_fit, y_fit = X_train_scaled, y_train

        clf = clone(estimator)
        clf.fit(X_fit, y_fit)

        perm = permutation_importance(
            clf,
            X_test_scaled,
            y_test,
            scoring="f1",
            n_repeats=n_repeats,
            random_state=random_state + fold_idx,
        )
        fold_importances.append(perm.importances_mean)

    imp_matrix = np.vstack(fold_importances)
    result = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": np.mean(imp_matrix, axis=0),
            "Std": np.std(imp_matrix, axis=0),
        }
    ).sort_values("Importance", ascending=False, ignore_index=True)
    return result
