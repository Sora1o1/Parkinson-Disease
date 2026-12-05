"""Unit tests for dataset loading, subject ID extraction, and schema validation."""

import unittest

import pandas as pd

from src.config import FEATURE_COLUMNS
from src.data import (
    extract_subject_id,
    get_dataset_summary,
    load_parkinsons_dataset,
    validate_dataset_schema,
)


class TestDataModule(unittest.TestCase):
    """Tests covering dataset loading and validation invariants."""

    def test_load_parkinsons_dataset_shapes_and_subjects(self) -> None:
        X, y, groups, df = load_parkinsons_dataset()
        self.assertEqual(X.shape, (195, len(FEATURE_COLUMNS)))
        self.assertEqual(len(y), 195)
        self.assertEqual(groups.nunique(), 32)
        self.assertEqual(set(y.unique()), {0, 1})
        self.assertFalse(X.isna().any().any())
        self.assertIn("subject_id", df.columns)

    def test_extract_subject_id_parses_standard_names(self) -> None:
        names = pd.Series(["phon_R01_S01_1", "phon_R01_S01_6", "phon_R01_S50_2"])
        extracted = extract_subject_id(names)
        self.assertEqual(extracted.tolist(), ["phon_R01_S01", "phon_R01_S01", "phon_R01_S50"])

    def test_extract_subject_id_raises_on_invalid_format(self) -> None:
        names = pd.Series(["phon_R01_S01_1", "invalid_name"])
        with self.assertRaises(ValueError):
            extract_subject_id(names)

    def test_validate_dataset_schema_rejects_missing_column(self) -> None:
        X, _, _, _ = load_parkinsons_dataset()
        broken = X.drop(columns=[FEATURE_COLUMNS[0]])
        with self.assertRaises(ValueError):
            validate_dataset_schema(broken, require_target=False)

    def test_get_dataset_summary_counts(self) -> None:
        _, _, _, df = load_parkinsons_dataset()
        summary = get_dataset_summary(df)
        self.assertEqual(summary["n_recordings"], 195)
        self.assertEqual(summary["n_subjects"], 32)
        self.assertEqual(summary["n_parkinsons_subjects"], 24)
        self.assertEqual(summary["n_healthy_subjects"], 8)
        self.assertEqual(
            summary["n_parkinsons_subjects"] + summary["n_healthy_subjects"],
            summary["n_subjects"],
        )


if __name__ == "__main__":
    unittest.main()
