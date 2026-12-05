"""Leak-free domain feature engineering transformer for voice biomarkers."""

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import FEATURE_COLUMNS

ENGINEERED_FEATURE_NAMES: List[str] = [
    "freq_range",
    "freq_rel_range",
    "jitter_shimmer_ratio",
    "log_nhr",
    "log_jitter_pct",
    "nonlinear_energy",
]


class VoiceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic, row-wise acoustic biomarker features without data leakage.

    All derived features are computed purely per recording so that fitting inside a
    cross-validation fold never leaks distribution statistics across subjects.
    """

    def __init__(self, feature_names: Optional[Sequence[str]] = None) -> None:
        self.feature_names = list(feature_names) if feature_names is not None else list(FEATURE_COLUMNS)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "VoiceFeatureEngineer":
        """Fit is stateless because engineered features are purely row-wise."""
        self.n_features_in_ = len(self.feature_names)
        self.feature_names_out_ = list(self.feature_names) + list(ENGINEERED_FEATURE_NAMES)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Append engineered acoustic features to a copy of the input frame."""
        df = self._to_dataframe(X)

        eps = 1e-8
        df["freq_range"] = df["MDVP:Fhi(Hz)"] - df["MDVP:Flo(Hz)"]
        df["freq_rel_range"] = df["freq_range"] / (df["MDVP:Fo(Hz)"].abs() + eps)
        df["jitter_shimmer_ratio"] = df["MDVP:Jitter(%)"] / (df["MDVP:Shimmer"].abs() + eps)
        df["log_nhr"] = np.log1p(np.clip(df["NHR"], a_min=0.0, a_max=None))
        df["log_jitter_pct"] = np.log1p(np.clip(df["MDVP:Jitter(%)"], a_min=0.0, a_max=None) * 100.0)
        df["nonlinear_energy"] = df["RPDE"] * df["PPE"]
        return df

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        """Return output feature names for scikit-learn pipeline compatibility."""
        base = list(input_features) if input_features is not None else list(self.feature_names)
        return np.asarray(base + list(ENGINEERED_FEATURE_NAMES), dtype=object)

    def _to_dataframe(self, X: pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[self.feature_names].copy()
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return pd.DataFrame(arr, columns=self.feature_names)
