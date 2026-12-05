"""Candidate classifier registry and inference pipeline builders."""

from typing import Dict

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import RANDOM_STATE
from .features import VoiceFeatureEngineer


def get_candidate_models(random_state: int = RANDOM_STATE) -> Dict[str, BaseEstimator]:
    """Return a curated dictionary of classifiers suitable for small tabular medical data."""
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    et = ExtraTreesClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        random_state=random_state,
    )
    svm = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=random_state,
    )
    lr = LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=random_state,
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        alpha=0.01,
        max_iter=600,
        early_stopping=True,
        n_iter_no_change=20,
        random_state=random_state,
    )
    voting = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=random_state, n_jobs=-1)),
            ("gb", GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=random_state)),
            ("svm", SVC(kernel="rbf", C=1.0, probability=True, random_state=random_state)),
        ],
        voting="soft",
    )

    return {
        "Logistic Regression": lr,
        "SVM (RBF)": svm,
        "Random Forest": rf,
        "Extra Trees": et,
        "Gradient Boosting": gb,
        "MLP Neural Network": mlp,
        "Soft Voting Ensemble": voting,
    }


def build_inference_pipeline(
    estimator: BaseEstimator,
    use_feature_engineering: bool = True,
) -> Pipeline:
    """Wrap an estimator in a leak-free preprocessing pipeline for training and inference."""
    steps = []
    if use_feature_engineering:
        steps.append(("feature_engineering", VoiceFeatureEngineer()))
    steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator))
    return Pipeline(steps)
