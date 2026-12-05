"""End-to-end tests for pipeline persistence, inference, and CLI validation."""

import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scripts.train import fit_final_inference_pipeline
from src.config import FEATURE_COLUMNS
from src.data import load_parkinsons_dataset
from src.predict import load_model_bundle, predict_from_dataframe, predict_single


class TestPipelineAndInference(unittest.TestCase):
    """Tests covering end-to-end training, serialization, and prediction."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.X, cls.y, _, _ = load_parkinsons_dataset()

    def test_fit_save_and_predict_single_and_batch(self) -> None:
        pipeline = fit_final_inference_pipeline(
            estimator=LogisticRegression(max_iter=500, random_state=42),
            X=self.X,
            y=self.y,
            use_feature_engineering=True,
            use_smote=True,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            joblib.dump(pipeline, tmp_path / "best_parkinsons_model.joblib")

            bundle = load_model_bundle(model_dir=tmp_path)
            self.assertIn("pipeline", bundle)

            sample = self.X.iloc[0].to_dict()
            single_pred = predict_single(sample, model_dir=tmp_path)
            self.assertIn(single_pred["prediction"], (0, 1))
            self.assertAlmostEqual(
                single_pred["parkinsons_probability"] + single_pred["healthy_probability"],
                1.0,
                places=6,
            )

            batch_preds = predict_from_dataframe(self.X.iloc[:5], model_dir=tmp_path)
            self.assertEqual(len(batch_preds), 5)
            self.assertListEqual(
                list(batch_preds.columns),
                ["prediction", "label", "parkinsons_probability", "healthy_probability"],
            )

    def test_predict_rejects_missing_features(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            pipeline = fit_final_inference_pipeline(
                estimator=LogisticRegression(max_iter=500, random_state=42),
                X=self.X,
                y=self.y,
                use_feature_engineering=False,
                use_smote=False,
            )
            joblib.dump(pipeline, tmp_path / "best_parkinsons_model.joblib")

            incomplete_df = pd.DataFrame([self.X.iloc[0].drop(FEATURE_COLUMNS[0]).to_dict()])
            with self.assertRaises(ValueError):
                predict_from_dataframe(incomplete_df, model_dir=tmp_path)


if __name__ == "__main__":
    unittest.main()
