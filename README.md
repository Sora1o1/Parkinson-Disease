# Parkinson's Disease Voice Biomarker Classification

A modular, reproducible machine learning pipeline and local Streamlit application for classifying Parkinson's Disease from sustained-vowel voice biomarkers using **leak-free subject-wise cross-validation**.

## Methodological Focus

Medical datasets with repeated recordings per patient require group-aware validation. In the Oxford Parkinson's Disease Detection Dataset (`parkinsons.data`), each individual contributes 6 to 7 sustained-vowel recordings:

- **Naive row-level splitting** places recordings from the same subject in both training and test sets, inflating F1-scores to ~95% due to speaker memorization.
- **This repository (`src/` & `scripts/train.py`)** extracts the `phon_R01_SXX` subject identifier from every recording, enforces **zero subject overlap** using 5-fold `StratifiedGroupKFold`, and fits feature scaling and SMOTE oversampling **strictly inside each training fold**.

*(Note: Notebooks `01`–`04` document initial exploratory experiments prior to subject-grouping; `02_CORRECTED_Proper_Validation.ipynb` and the `src/` package implement the corrected subject-wise validation pipeline.)*

## Dataset Summary

- **Source:** Oxford Parkinson's Disease Detection Dataset (Little et al., 2007; 2009)
- **Recordings:** 195 sustained vowel phonations (147 Parkinson's, 48 healthy)
- **Unique Subject IDs:** 32 `phon_R01_SXX` identifiers in `parkinsons.data` (24 Parkinson's subjects, 8 healthy controls; 6–7 recordings per subject, mean 6.09; *note: `ParkinsonNames.txt` describes 31 people, while the CSV contains 32 distinct subject IDs*)
- **Features:** 22 acoustic biomarkers (fundamental frequency, jitter, shimmer, noise-to-harmonics ratios, and nonlinear dynamical complexity) + 6 leak-free row-wise engineered features (`freq_range`, `freq_rel_range`, `jitter_shimmer_ratio`, `log_nhr`, `log_jitter_pct`, `nonlinear_energy`)

## Verified Subject-Wise Cross-Validation Results

All models below were evaluated using **5-fold `StratifiedGroupKFold`** grouped by `subject_id` with in-fold `StandardScaler` and fold-safe SMOTE (`python scripts/train.py`).

### Tuned Models Comparison

| Model | F1-Score | Accuracy | Balanced Acc | Precision | Recall (Sens.) | Specificity | ROC-AUC |
|-------|----------|----------|--------------|-----------|----------------|-------------|---------|
| **Extra Trees** | **0.869 ± 0.084** | **0.789 ± 0.136** | 0.697 ± 0.212 | 0.829 ± 0.138 | **0.928 ± 0.057** | 0.467 ± 0.414 | **0.865 ± 0.096** |
| **Gradient Boosting** | 0.864 ± 0.045 | 0.787 ± 0.072 | **0.722 ± 0.147** | **0.848 ± 0.115** | 0.894 ± 0.040 | **0.550 ± 0.323** | 0.824 ± 0.124 |
| **SVM (RBF)** | 0.834 ± 0.070 | 0.746 ± 0.101 | 0.664 ± 0.139 | 0.822 ± 0.110 | 0.862 ± 0.099 | 0.467 ± 0.287 | 0.750 ± 0.125 |
| **Random Forest** | 0.809 ± 0.054 | 0.711 ± 0.082 | 0.653 ± 0.164 | 0.825 ± 0.134 | 0.822 ± 0.107 | 0.483 ± 0.396 | 0.830 ± 0.077 |
| **Logistic Regression** | 0.803 ± 0.078 | 0.717 ± 0.094 | 0.687 ± 0.142 | 0.849 ± 0.114 | 0.791 ± 0.162 | 0.583 ± 0.342 | 0.783 ± 0.115 |

Additional baseline candidates evaluated in `results/cv_model_comparison.csv`:
- **Soft Voting Ensemble (RF + GB + SVM):** F1 `0.830 ± 0.040`, Balanced Accuracy `0.669 ± 0.166`, ROC-AUC `0.851 ± 0.092`
- **MLP Neural Network:** F1 `0.777 ± 0.085`, Balanced Accuracy `0.698 ± 0.100`, ROC-AUC `0.843 ± 0.106`

> **Clinical Interpretation:** Because only 8 healthy control subjects exist across 5 folds (1–2 healthy subjects per test fold), specificity exhibits high fold-to-fold variance. Reporting Balanced Accuracy, Specificity, and ROC-AUC alongside F1 gives a realistic view of generalization on small clinical cohorts.

### Top Voice Biomarkers (Held-Out CV Permutation Importance)

Ranked by mean F1 drop across held-out subject folds (`results/feature_importance.csv`):
1. `MDVP:Fo(Hz)` (Average vocal fundamental frequency)
2. `RPDE` (Recurrence period density entropy)
3. `PPE` (Pitch period entropy)
4. `MDVP:Fhi(Hz)` (Maximum vocal fundamental frequency)
5. `MDVP:Flo(Hz)` (Minimum vocal fundamental frequency)
6. `Shimmer:APQ3` (Three-point amplitude perturbation quotient)

## Evaluation Figures

| Model Comparison | ROC & PR Curves |
|---|---|
| ![Model Comparison](reports/figures/model_comparison.png) | ![ROC and PR Curves](reports/figures/roc_pr_curves.png) |

| Confusion Matrix | Permutation Feature Importance |
|---|---|
| ![Confusion Matrix](reports/figures/confusion_matrix.png) | ![Feature Importance](reports/figures/feature_importance.png) |

## Project Structure

```text
Parkinson Disease/
├── src/
│   ├── config.py              # Canonical paths, 22-feature schema, bounds
│   ├── data.py                # Dataset loader, subject ID parser, schema checks
│   ├── features.py            # Leak-free row-wise VoiceFeatureEngineer
│   ├── sampling.py            # Fold-safe SMOTE oversampler
│   ├── validation.py          # StratifiedGroupKFold evaluator & overlap assertions
│   ├── models.py              # Candidate classifier registry & pipeline builder
│   ├── tuning.py              # Subject-wise grid search & threshold calibration
│   ├── interpretability.py    # Held-out CV permutation importance
│   ├── visualization.py       # Matplotlib evaluation & EDA figure generators
│   ├── predict.py             # Single-sample and batch CSV inference API
│   └── app_utils.py           # Artifact loaders for the Streamlit demo
├── scripts/
│   ├── train.py               # End-to-end training, tuning, plots, and model export
│   └── predict.py             # CLI prediction tool (JSON or CSV)
├── tests/
│   ├── test_data.py           # Schema, subject extraction, and count tests
│   ├── test_validation.py     # Zero-overlap, invariance, and SMOTE tests
│   ├── test_pipeline.py       # End-to-end training, persistence, and inference tests
│   └── test_app_utils.py      # Streamlit artifact-loading tests
├── models/
│   ├── best_parkinsons_model.joblib
│   └── model_metadata.json
├── results/
│   ├── cv_model_comparison.csv
│   ├── tuned_model_comparison.csv
│   ├── fold_metrics.csv
│   ├── feature_importance.csv
│   └── validation_summary.json
├── reports/figures/           # Generated evaluation plots
├── app.py                     # Local Streamlit screening demo
├── parkinsons.data            # Oxford Parkinson's dataset
├── ParkinsonNames.txt         # Original UCI dataset description
├── pyproject.toml             # Project packaging metadata
├── requirements.txt           # Python dependencies
└── LICENSE                    # MIT License
```

## Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Subject-Wise Training & Evaluation

```bash
python scripts/train.py
```

This benchmarks all 7 candidate models, tunes hyperparameters with `StratifiedGroupKFold`, computes held-out permutation importance, saves figures to `reports/figures/`, exports CSV/JSON metrics to `results/`, and persists the trained pipeline to `models/best_parkinsons_model.joblib`.

### 3. Run Inference from CLI

```bash
python scripts/predict.py --input-csv parkinsons.data --output-csv results/sample_predictions.csv
```

### 4. Run Unit & Integration Tests

```bash
python -m unittest discover -s tests -v
```

### 5. Launch the Local Streamlit Demo

```bash
streamlit run app.py
```

## References

- Little, M.A., McSharry, P.E., Roberts, S.J., Costello, D.A.E., & Moroz, I.M. (2007). *Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection*. BioMedical Engineering OnLine, 6:23.
- Little, M.A., McSharry, P.E., Hunter, E.J., & Ramig, L.O. (2009). *Suitability of dysphonia measurements for telemonitoring of Parkinson's disease*. IEEE Transactions on Biomedical Engineering, 56(4):1015–1022.

## Disclaimer & License

This project is intended strictly for **educational and research purposes** and must not be used for clinical diagnosis or medical decision-making. Licensed under the [MIT License](LICENSE).
