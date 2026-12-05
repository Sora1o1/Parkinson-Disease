"""Dataset loading, subject ID extraction, and schema validation utilities."""

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import pandas as pd

from .config import (
    DATA_PATH,
    FEATURE_COLUMNS,
    NAME_COLUMN,
    SUBJECT_COLUMN,
    SUBJECT_ID_REGEX,
    TARGET_COLUMN,
)


def extract_subject_id(names: pd.Series) -> pd.Series:
    """Extract subject identifiers from recording names (e.g., phon_R01_S01_1 -> phon_R01_S01)."""
    subjects = names.astype(str).str.extract(SUBJECT_ID_REGEX, expand=False)
    if subjects.isna().any():
        missing_examples = names[subjects.isna()].head(5).tolist()
        raise ValueError(
            f"Failed to extract subject IDs for {int(subjects.isna().sum())} rows; "
            f"examples: {missing_examples}"
        )
    return subjects


def validate_dataset_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate that required columns exist, contain no nulls, and have valid types."""
    required = list(FEATURE_COLUMNS)
    if require_target:
        required.extend([NAME_COLUMN, TARGET_COLUMN])

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    if df[FEATURE_COLUMNS].isna().any().any():
        null_cols = df[FEATURE_COLUMNS].columns[df[FEATURE_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Feature columns contain missing values: {null_cols}")

    if require_target:
        unique_targets = set(df[TARGET_COLUMN].dropna().unique().tolist())
        if not unique_targets.issubset({0, 1}):
            raise ValueError(f"Target column must contain only {{0, 1}}, found: {unique_targets}")


def load_parkinsons_dataset(
    path: Union[str, Path, None] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Load the Oxford Parkinson's dataset and return (X, y, groups, full_df)."""
    dataset_path = Path(path) if path is not None else DATA_PATH
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    validate_dataset_schema(df, require_target=True)

    df[SUBJECT_COLUMN] = extract_subject_id(df[NAME_COLUMN])

    # Each subject should map cleanly to a single clinical status label
    per_subject_status_count = df.groupby(SUBJECT_COLUMN)[TARGET_COLUMN].nunique()
    inconsistent = per_subject_status_count[per_subject_status_count > 1]
    if not inconsistent.empty:
        raise ValueError(f"Subjects with inconsistent labels found: {inconsistent.index.tolist()}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    groups = df[SUBJECT_COLUMN].copy()
    return X, y, groups, df


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute recording-level and subject-level summary statistics."""
    if SUBJECT_COLUMN not in df.columns:
        df = df.copy()
        df[SUBJECT_COLUMN] = extract_subject_id(df[NAME_COLUMN])

    subject_status = df.groupby(SUBJECT_COLUMN)[TARGET_COLUMN].first()
    recordings_per_subject = df.groupby(SUBJECT_COLUMN).size()

    return {
        "n_recordings": int(len(df)),
        "n_features": len(FEATURE_COLUMNS),
        "n_subjects": int(df[SUBJECT_COLUMN].nunique()),
        "n_parkinsons_recordings": int((df[TARGET_COLUMN] == 1).sum()),
        "n_healthy_recordings": int((df[TARGET_COLUMN] == 0).sum()),
        "n_parkinsons_subjects": int((subject_status == 1).sum()),
        "n_healthy_subjects": int((subject_status == 0).sum()),
        "min_recordings_per_subject": int(recordings_per_subject.min()),
        "max_recordings_per_subject": int(recordings_per_subject.max()),
        "mean_recordings_per_subject": float(round(recordings_per_subject.mean(), 2)),
    }
