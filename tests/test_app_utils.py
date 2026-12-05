"""Unit tests for Streamlit application helper utilities."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.app_utils import (
    list_generated_figures,
    load_cv_comparison,
    load_feature_importance,
    load_validation_metadata,
)


class TestAppUtils(unittest.TestCase):
    """Tests for artifact loading helpers used by the Streamlit interface."""

    def test_load_validation_metadata_prefers_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            models_dir = root / "models"
            results_dir = root / "results"
            models_dir.mkdir()
            results_dir.mkdir()

            with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
                json.dump({"best_model": "SVM (RBF)"}, f)

            meta = load_validation_metadata(models_dir=models_dir, results_dir=results_dir)
            self.assertIsNotNone(meta)
            self.assertEqual(meta["best_model"], "SVM (RBF)")

    def test_load_cv_comparison_and_feature_importance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            results_dir = Path(tmpdir)
            pd.DataFrame({"model": ["RF"], "f1_mean": [0.85]}).to_csv(
                results_dir / "tuned_model_comparison.csv", index=False
            )
            pd.DataFrame({"Feature": ["PPE"], "Importance": [0.12]}).to_csv(
                results_dir / "feature_importance.csv", index=False
            )

            comp = load_cv_comparison(results_dir=results_dir)
            imp = load_feature_importance(results_dir=results_dir)
            self.assertEqual(comp.iloc[0]["model"], "RF")
            self.assertEqual(imp.iloc[0]["Feature"], "PPE")

    def test_list_generated_figures_returns_png_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fig_dir = Path(tmpdir)
            (fig_dir / "model_comparison.png").write_bytes(b"fake_png")
            (fig_dir / "notes.txt").write_text("ignore", encoding="utf-8")

            figs = list_generated_figures(figures_dir=fig_dir)
            self.assertEqual(list(figs.keys()), ["model_comparison"])


if __name__ == "__main__":
    unittest.main()
