"""Shared configuration, feature schema, and paths for the Parkinson's ML pipeline."""

from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "parkinsons.data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RANDOM_STATE = 42
N_SPLITS = 5

NAME_COLUMN = "name"
TARGET_COLUMN = "status"
SUBJECT_COLUMN = "subject_id"
SUBJECT_ID_REGEX = r"(phon_R\d+_S\d+)"

FEATURE_COLUMNS: List[str] = [
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE",
]

FEATURE_GROUPS: Dict[str, List[str]] = {
    "Frequency": ["MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)"],
    "Jitter": [
        "MDVP:Jitter(%)",
        "MDVP:Jitter(Abs)",
        "MDVP:RAP",
        "MDVP:PPQ",
        "Jitter:DDP",
    ],
    "Shimmer": [
        "MDVP:Shimmer",
        "MDVP:Shimmer(dB)",
        "Shimmer:APQ3",
        "Shimmer:APQ5",
        "MDVP:APQ",
        "Shimmer:DDA",
    ],
    "Noise": ["NHR", "HNR"],
    "Nonlinear": ["RPDE", "DFA", "spread1", "spread2", "D2", "PPE"],
}

# Approximate (min, max, default) bounds derived from the Oxford Parkinson's dataset
FEATURE_BOUNDS: Dict[str, Tuple[float, float, float]] = {
    "MDVP:Fo(Hz)": (88.0, 260.0, 154.0),
    "MDVP:Fhi(Hz)": (102.0, 592.0, 197.0),
    "MDVP:Flo(Hz)": (65.0, 239.0, 116.0),
    "MDVP:Jitter(%)": (0.0017, 0.033, 0.006),
    "MDVP:Jitter(Abs)": (0.000007, 0.00026, 0.00004),
    "MDVP:RAP": (0.00068, 0.021, 0.003),
    "MDVP:PPQ": (0.00092, 0.020, 0.003),
    "Jitter:DDP": (0.002, 0.064, 0.010),
    "MDVP:Shimmer": (0.0095, 0.119, 0.030),
    "MDVP:Shimmer(dB)": (0.085, 1.302, 0.282),
    "Shimmer:APQ3": (0.0045, 0.056, 0.016),
    "Shimmer:APQ5": (0.0057, 0.079, 0.020),
    "MDVP:APQ": (0.0074, 0.137, 0.032),
    "Shimmer:DDA": (0.014, 0.169, 0.047),
    "NHR": (0.00065, 0.315, 0.025),
    "HNR": (8.4, 33.0, 21.9),
    "RPDE": (0.257, 0.685, 0.499),
    "DFA": (0.574, 0.825, 0.718),
    "spread1": (-7.96, -2.43, -5.68),
    "spread2": (0.006, 0.450, 0.227),
    "D2": (1.42, 3.67, 2.38),
    "PPE": (0.045, 0.527, 0.207),
}
