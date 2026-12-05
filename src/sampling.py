"""Fold-safe SMOTE oversampling utilities implemented with scikit-learn and NumPy."""

from typing import Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Oversample the minority class using SMOTE strictly on training fold data.

    Parameters
    ----------
    X_train : np.ndarray
        Scaled training feature matrix of shape (n_samples, n_features).
    y_train : np.ndarray
        Binary training labels of shape (n_samples,).
    k_neighbors : int
        Number of nearest neighbors used for synthetic sample interpolation.
    random_state : int
        Seed for reproducible synthetic sample generation.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Resampled (X_resampled, y_resampled) training arrays.
    """
    X_arr = np.asarray(X_train, dtype=float)
    y_arr = np.asarray(y_train)

    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2 or counts[0] == counts[1]:
        return X_arr, y_arr

    minority_idx_pos = int(np.argmin(counts))
    majority_count = int(counts.max())
    minority_class = classes[minority_idx_pos]
    minority_count = int(counts[minority_idx_pos])
    n_synthetic = majority_count - minority_count

    if n_synthetic <= 0 or minority_count <= 1:
        return X_arr, y_arr

    X_minority = X_arr[y_arr == minority_class]
    effective_k = min(k_neighbors, minority_count - 1)

    nn = NearestNeighbors(n_neighbors=effective_k + 1)
    nn.fit(X_minority)
    neighbor_indices = nn.kneighbors(X_minority, return_distance=False)[:, 1:]

    rng = np.random.default_rng(random_state)
    base_indices = rng.integers(0, minority_count, size=n_synthetic)
    chosen_neighbors = neighbor_indices[
        base_indices, rng.integers(0, effective_k, size=n_synthetic)
    ]
    gaps = rng.random((n_synthetic, 1))

    synthetic_X = X_minority[base_indices] + gaps * (
        X_minority[chosen_neighbors] - X_minority[base_indices]
    )
    synthetic_y = np.full(n_synthetic, minority_class, dtype=y_arr.dtype)

    X_resampled = np.vstack([X_arr, synthetic_X])
    y_resampled = np.concatenate([y_arr, synthetic_y])
    return X_resampled, y_resampled
