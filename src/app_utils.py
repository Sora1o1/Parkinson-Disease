"""Helper utilities for loading persisted artifacts and formatting metrics in app.py."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .config import FIGURES_DIR, MODELS_DIR, RESULTS_DIR


def load_validation_metadata(
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Optional[Dict[str, Any]]:
    """Load persisted validation and best-model metadata JSON if available."""
    for path in (models_dir / "model_metadata.json", results_dir / "validation_summary.json"):
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def load_cv_comparison(results_dir: Path = RESULTS_DIR) -> Optional[pd.DataFrame]:
    """Load the cross-validated model comparison CSV if available."""
    tuned_path = results_dir / "tuned_model_comparison.csv"
    base_path = results_dir / "cv_model_comparison.csv"
    if tuned_path.exists():
        return pd.read_csv(tuned_path)
    if base_path.exists():
        return pd.read_csv(base_path)
    return None


def load_feature_importance(results_dir: Path = RESULTS_DIR) -> Optional[pd.DataFrame]:
    """Load held-out CV permutation feature importance CSV if available."""
    path = results_dir / "feature_importance.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def list_generated_figures(figures_dir: Path = FIGURES_DIR) -> Dict[str, Path]:
    """Return existing evaluation figure paths keyed by stem name."""
    if not figures_dir.exists():
        return {}
    return {p.stem: p for p in sorted(figures_dir.glob("*.png"))}
