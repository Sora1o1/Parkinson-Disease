"""CLI inference script for single JSON sample or batch CSV voice recordings."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_model_bundle, predict_from_dataframe, predict_single


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Parkinson's voice biomarker predictions.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-csv", type=Path, help="Path to CSV containing 22 feature columns.")
    group.add_argument("--input-json", type=Path, help="Path to JSON file with 22 feature values.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional path to save batch predictions.")
    parser.add_argument("--threshold", type=float, default=None, help="Decision threshold (defaults to model metadata).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_model_bundle()
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(bundle["metadata"].get("default_threshold", 0.5))
    )

    if args.input_json is not None:
        with open(args.input_json, "r", encoding="utf-8") as f:
            sample = json.load(f)
        result = predict_single(sample, threshold=threshold)
        print(json.dumps(result, indent=2))
        return

    df_in = pd.read_csv(args.input_csv)
    preds_df = predict_from_dataframe(df_in, threshold=threshold)
    combined = pd.concat([df_in, preds_df], axis=1)

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(args.output_csv, index=False)
        print(f"Saved {len(combined)} predictions to {args.output_csv}")
    else:
        print(preds_df.head(10).to_string())


if __name__ == "__main__":
    main()
