"""Inference utilities for single-recording and batch Parkinson's predictions."""

import json
from pathlib import Path
from typing import Any, Dict, Union

import joblib
import pandas as pd

from .config import FEATURE_COLUMNS, MODELS_DIR
from .data import validate_dataset_schema


def load_model_bundle(
    model_dir: Union[str, Path, None] = None,
) -> Dict[str, Any]:
    """Load the persisted sklearn Pipeline and its accompanying JSON metadata."""
    base_dir = Path(model_dir) if model_dir is not None else MODELS_DIR
    model_path = base_dir / "best_parkinsons_model.joblib"
    metadata_path = base_dir / "model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python scripts/train.py` first."
        )

    pipeline = joblib.load(model_path)
    metadata: Dict[str, Any] = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return {"pipeline": pipeline, "metadata": metadata}


def predict_from_dataframe(
    df: pd.DataFrame,
    model_dir: Union[str, Path, None] = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Run validated inference on a DataFrame containing the 22 voice biomarkers."""
    validate_dataset_schema(df, require_target=False)
    bundle = load_model_bundle(model_dir=model_dir)
    pipeline = bundle["pipeline"]

    features = df[FEATURE_COLUMNS].copy()
    probs = pipeline.predict_proba(features)[:, 1]
    preds = (probs >= threshold).astype(int)

    output = pd.DataFrame(
        {
            "prediction": preds,
            "label": ["Parkinson's" if p == 1 else "Healthy" for p in preds],
            "parkinsons_probability": probs,
            "healthy_probability": 1.0 - probs,
        },
        index=df.index,
    )
    return output


def predict_single(
    sample: Dict[str, float],
    model_dir: Union[str, Path, None] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Run inference on a single dictionary of 22 voice measurements."""
    df = pd.DataFrame([sample])
    result_df = predict_from_dataframe(df, model_dir=model_dir, threshold=threshold)
    row = result_df.iloc[0]
    return {
        "prediction": int(row["prediction"]),
        "label": str(row["label"]),
        "parkinsons_probability": float(row["parkinsons_probability"]),
        "healthy_probability": float(row["healthy_probability"]),
        "confidence": float(max(row["parkinsons_probability"], row["healthy_probability"])),
    }
