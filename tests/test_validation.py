"""Unit tests for subject-wise validation, leak-free features, and fold-safe SMOTE."""

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import FEATURE_COLUMNS
from src.data import load_parkinsons_dataset
from src.features import ENGINEERED_FEATURE_NAMES, VoiceFeatureEngineer
from src.sampling import apply_smote
from src.validation import (
    assert_no_subject_overlap,
    build_subject_splitter,
    evaluate_subject_cv,
)


class TestValidationAndPreprocessing(unittest.TestCase):
    """Tests ensuring zero subject leakage and deterministic preprocessing."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.X, cls.y, cls.groups, _ = load_parkinsons_dataset()

    def test_subject_splitters_have_zero_subject_overlap(self) -> None:
        for strategy in ("stratified_group", "group"):
            splitter = build_subject_splitter(strategy=strategy, n_splits=5)
            covered_test_indices = []
            for train_idx, test_idx in splitter.split(self.X, self.y, self.groups):
                assert_no_subject_overlap(self.groups, train_idx, test_idx)
                covered_test_indices.extend(test_idx.tolist())
            self.assertEqual(sorted(covered_test_indices), list(range(len(self.X))))

    def test_assert_no_subject_overlap_raises_on_leakage(self) -> None:
        groups = pd.Series(["S01", "S01", "S02", "S03"])
        with self.assertRaises(AssertionError):
            assert_no_subject_overlap(groups, np.array([0, 2]), np.array([1, 3]))

    def test_feature_engineer_row_wise_invariance(self) -> None:
        fe = VoiceFeatureEngineer()
        transformed_full = fe.fit_transform(self.X)
        transformed_subset = fe.transform(self.X.iloc[:10])

        expected_cols = len(FEATURE_COLUMNS) + len(ENGINEERED_FEATURE_NAMES)
        self.assertEqual(transformed_full.shape, (len(self.X), expected_cols))
        self.assertEqual(len(fe.get_feature_names_out()), expected_cols)
        pd.testing.assert_frame_equal(transformed_full.iloc[:10], transformed_subset)

    def test_apply_smote_balances_classes_deterministically(self) -> None:
        rng = np.random.default_rng(7)
        X_imb = rng.normal(size=(40, 4))
        y_imb = np.array([0] * 10 + [1] * 30)

        X_res_1, y_res_1 = apply_smote(X_imb, y_imb, random_state=42)
        X_res_2, y_res_2 = apply_smote(X_imb, y_imb, random_state=42)

        _, counts = np.unique(y_res_1, return_counts=True)
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(len(y_res_1), 60)
        np.testing.assert_allclose(X_res_1, X_res_2)
        np.testing.assert_array_equal(y_res_1, y_res_2)

    def test_evaluate_subject_cv_outputs_bounded_metrics(self) -> None:
        res = evaluate_subject_cv(
            LogisticRegression(max_iter=500, random_state=42),
            self.X,
            self.y,
            self.groups,
            model_name="Logistic Regression",
            use_feature_engineering=True,
            use_smote=True,
        )
        summary = res["summary"]
        self.assertEqual(len(res["fold_records"]), 5)
        self.assertEqual(len(res["oof_y_true"]), len(self.y))
        self.assertGreaterEqual(summary["f1_mean"], 0.0)
        self.assertLessEqual(summary["f1_mean"], 1.0)
        self.assertGreaterEqual(summary["roc_auc_mean"], 0.0)
        self.assertLessEqual(summary["roc_auc_mean"], 1.0)


if __name__ == "__main__":
    unittest.main()
