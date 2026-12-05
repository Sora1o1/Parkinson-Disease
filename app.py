"""Parkinson's Disease Voice Biomarker Classification — Local Streamlit Demo App."""

import altair as alt
import pandas as pd
import streamlit as st

from src.app_utils import (
    list_generated_figures,
    load_cv_comparison,
    load_feature_importance,
    load_validation_metadata,
)
from src.config import FEATURE_BOUNDS, FEATURE_COLUMNS, FEATURE_GROUPS
from src.predict import load_model_bundle, predict_from_dataframe, predict_single

st.set_page_config(
    page_title="Parkinson's Disease Voice Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .prediction-box {
        padding: 18px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .healthy {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    .parkinsons {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_cached_model_bundle():
    """Load persisted sklearn inference pipeline and metadata once."""
    return load_model_bundle()


metadata = load_validation_metadata()
metrics_meta = metadata.get("metrics", {}) if metadata else {}
dataset_meta = metadata.get("dataset", {}) if metadata else {}
best_model_name = metadata.get("best_model", "Extra Trees") if metadata else "Not Trained"

st.title("🧠 Parkinson's Disease Voice Biomarker Predictor")
st.markdown("Subject-wise validated ML screening tool based on the Oxford Parkinson's dataset.")
st.markdown("---")

with st.sidebar:
    st.title("Navigation")
    page = st.radio(
        "Select Page:",
        ["🏠 Home", "🔮 Make Prediction", "📊 Model Evaluation", "ℹ️ Methodology & About"],
    )
    st.markdown("---")
    st.markdown("### Verified CV Summary")
    if metrics_meta:
        st.info(
            f"**Best Model:** {best_model_name}\n\n"
            f"**CV Strategy:** {metadata.get('cv_strategy', '5-fold StratifiedGroupKFold')}\n\n"
            f"**Subjects:** {dataset_meta.get('n_subjects', 32)} "
            f"({dataset_meta.get('n_recordings', 195)} recordings)\n\n"
            f"**F1-Score:** {metrics_meta['f1_mean']:.3f} ± {metrics_meta['f1_std']:.3f}\n\n"
            f"**ROC-AUC:** {metrics_meta['roc_auc_mean']:.3f} ± {metrics_meta['roc_auc_std']:.3f}"
        )
    else:
        st.warning("Run `python scripts/train.py` to generate trained models and metrics.")


if page == "🏠 Home":
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("## Overview")
        st.markdown(
            """
            This local demonstration application predicts Parkinson's Disease status from
            22 biomedical voice measurements (frequency, jitter, shimmer, noise ratios,
            and nonlinear dynamical complexity features).

            ### Why Subject-Wise Validation Matters
            The Oxford Parkinson's dataset contains **195 voice recordings from 32 unique subjects**
            (~6 recordings per individual). Naive row-level train/test splitting leaks the same
            patient's voice into both training and test sets, artificially inflating metrics (~95%).

            This pipeline enforces **zero subject overlap** using **5-fold StratifiedGroupKFold**
            and applies **SMOTE strictly inside each training fold**.
            """
        )

        st.markdown("### Key Capabilities")
        st.markdown(
            "- **Leak-Free Pipeline:** Domain feature engineering + StandardScaler + fold-safe SMOTE\n"
            "- **Honest Benchmarking:** 7 classifiers evaluated across held-out subjects\n"
            "- **Single & Batch Inference:** Manual entry, sample presets, or CSV upload\n"
            "- **Interpretability:** Cross-validated permutation importance rankings"
        )

    with col2:
        st.markdown("### Cross-Validated Metrics")
        if metrics_meta:
            chart_df = pd.DataFrame(
                {
                    "Metric": ["F1-Score", "Balanced Acc", "Precision", "Recall", "ROC-AUC"],
                    "Score": [
                        metrics_meta["f1_mean"],
                        metrics_meta["balanced_accuracy_mean"],
                        metrics_meta["precision_mean"],
                        metrics_meta["recall_mean"],
                        metrics_meta["roc_auc_mean"],
                    ],
                }
            )
            chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metric:N", sort=None),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Metric:N", legend=None),
                    tooltip=["Metric", alt.Tooltip("Score:Q", format=".3f")],
                )
                .properties(height=300, title=f"{best_model_name} (5-Fold Subject CV)")
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No validation metadata found. Run `python scripts/train.py`.")


elif page == "🔮 Make Prediction":
    st.markdown("## Voice Biomarker Prediction")

    try:
        bundle = get_cached_model_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    default_thresh = float(bundle["metadata"].get("default_threshold", 0.5))
    calibrated_thresh = float(bundle["metadata"].get("oof_calibrated_threshold", 0.5))

    threshold = st.slider(
        "Classification Threshold (Parkinson's probability)",
        min_value=0.10,
        max_value=0.90,
        value=default_thresh,
        step=0.02,
        help=f"Default is {default_thresh:.2f}; OOF F1-calibrated threshold is {calibrated_thresh:.2f}.",
    )

    input_method = st.radio(
        "Input Method:",
        ["Manual Input", "Example: Healthy Subject", "Example: Parkinson's Subject", "Upload CSV"],
        horizontal=True,
    )

    feature_values = {}
    uploaded_df = None

    if input_method == "Manual Input":
        tabs = st.tabs(list(FEATURE_GROUPS.keys()))
        for tab, (group_name, cols) in zip(tabs, FEATURE_GROUPS.items()):
            with tab:
                st.markdown(f"**{group_name} Measurements**")
                ui_cols = st.columns(min(3, len(cols)))
                for idx, feat in enumerate(cols):
                    low, high, default = FEATURE_BOUNDS[feat]
                    fmt = "%.6f" if high < 1.0 else "%.3f"
                    with ui_cols[idx % len(ui_cols)]:
                        feature_values[feat] = st.number_input(
                            feat,
                            min_value=float(low),
                            max_value=float(high),
                            value=float(default),
                            format=fmt,
                        )

    elif input_method == "Example: Healthy Subject":
        feature_values = {
            "MDVP:Fo(Hz)": 197.076, "MDVP:Fhi(Hz)": 206.896, "MDVP:Flo(Hz)": 192.055,
            "MDVP:Jitter(%)": 0.00289, "MDVP:Jitter(Abs)": 0.00001, "MDVP:RAP": 0.00166,
            "MDVP:PPQ": 0.00168, "Jitter:DDP": 0.00498, "MDVP:Shimmer": 0.01098,
            "MDVP:Shimmer(dB)": 0.097, "Shimmer:APQ3": 0.00563, "Shimmer:APQ5": 0.0068,
            "MDVP:APQ": 0.00802, "Shimmer:DDA": 0.01689, "NHR": 0.00339,
            "HNR": 26.775, "RPDE": 0.422229, "DFA": 0.741367,
            "spread1": -7.3483, "spread2": 0.177551, "D2": 1.743867, "PPE": 0.085569,
        }
        st.success("Loaded reference recording from a healthy subject.")

    elif input_method == "Example: Parkinson's Subject":
        feature_values = {
            "MDVP:Fo(Hz)": 119.992, "MDVP:Fhi(Hz)": 157.302, "MDVP:Flo(Hz)": 74.997,
            "MDVP:Jitter(%)": 0.00784, "MDVP:Jitter(Abs)": 0.00007, "MDVP:RAP": 0.00370,
            "MDVP:PPQ": 0.00554, "Jitter:DDP": 0.01109, "MDVP:Shimmer": 0.04374,
            "MDVP:Shimmer(dB)": 0.426, "Shimmer:APQ3": 0.02182, "Shimmer:APQ5": 0.0313,
            "MDVP:APQ": 0.02971, "Shimmer:DDA": 0.06545, "NHR": 0.02211,
            "HNR": 21.033, "RPDE": 0.414783, "DFA": 0.815285,
            "spread1": -4.813031, "spread2": 0.266482, "D2": 2.301442, "PPE": 0.284654,
        }
        st.warning("Loaded reference recording from a Parkinson's subject.")

    else:
        uploaded_file = st.file_uploader("Upload CSV with all 22 voice feature columns", type=["csv"])
        if uploaded_file is not None:
            uploaded_df = pd.read_csv(uploaded_file)
            st.dataframe(uploaded_df.head(), use_container_width=True)

    if st.button("🔮 Run Prediction", type="primary"):
        if uploaded_df is not None:
            try:
                batch_preds = predict_from_dataframe(uploaded_df, threshold=threshold)
                st.markdown("### Batch Prediction Results")
                st.dataframe(pd.concat([uploaded_df, batch_preds], axis=1), use_container_width=True)
            except ValueError as exc:
                st.error(f"Input validation error: {exc}")
        elif len(feature_values) == len(FEATURE_COLUMNS):
            result = predict_single(feature_values, threshold=threshold)
            col1, col2 = st.columns(2)
            with col1:
                if result["prediction"] == 1:
                    st.markdown(
                        "<div class='prediction-box parkinsons'>"
                        "<h3 style='color:#dc3545;margin:0;'>⚠️ Parkinson's Biomarker Pattern Detected</h3>"
                        "<p style='margin-top:8px;'>Model score exceeds threshold.</p></div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        "<div class='prediction-box healthy'>"
                        "<h3 style='color:#28a745;margin:0;'>✓ Healthy Biomarker Pattern</h3>"
                        "<p style='margin-top:8px;'>Model score below threshold.</p></div>",
                        unsafe_allow_html=True,
                    )
                st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
            with col2:
                prob_df = pd.DataFrame(
                    {
                        "Class": ["Healthy", "Parkinson's"],
                        "Probability": [
                            result["healthy_probability"],
                            result["parkinsons_probability"],
                        ],
                    }
                )
                prob_chart = (
                    alt.Chart(prob_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x="Class:N",
                        y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1])),
                        color="Class:N",
                        tooltip=["Class", alt.Tooltip("Probability:Q", format=".3f")],
                    )
                    .properties(height=240, title="Class Probabilities")
                )
                st.altair_chart(prob_chart, use_container_width=True)

            st.info(
                "Educational and research demonstration only — not a substitute for clinical diagnosis."
            )
        else:
            st.error("Please provide all 22 voice feature inputs or upload a valid CSV.")


elif page == "📊 Model Evaluation":
    st.markdown("## Subject-Wise Cross-Validation Results")

    comp_df = load_cv_comparison()
    if comp_df is not None:
        display_cols = [
            "model",
            "f1_mean",
            "f1_std",
            "balanced_accuracy_mean",
            "precision_mean",
            "recall_mean",
            "specificity_mean",
            "roc_auc_mean",
        ]
        available_cols = [c for c in display_cols if c in comp_df.columns]
        st.dataframe(comp_df[available_cols].round(4), use_container_width=True)
    else:
        st.info("No CV comparison CSV found. Run `python scripts/train.py`.")

    imp_df = load_feature_importance()
    if imp_df is not None:
        st.markdown("### Top Voice Biomarkers (Held-Out CV Permutation Importance)")
        top_imp = imp_df.head(12)
        imp_chart = (
            alt.Chart(top_imp)
            .mark_bar()
            .encode(
                x=alt.X("Importance:Q", title="Mean F1 Drop on Held-Out Subject Folds"),
                y=alt.Y("Feature:N", sort="-x"),
                tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")],
            )
            .properties(height=360)
        )
        st.altair_chart(imp_chart, use_container_width=True)

    figures = list_generated_figures()
    if figures:
        st.markdown("### Evaluation Plots")
        for title, fig_path in figures.items():
            st.image(str(fig_path), caption=title.replace("_", " ").title(), use_container_width=True)


elif page == "ℹ️ Methodology & About":
    st.markdown("## Methodology & Validation Design")
    st.markdown(
        """
        ### Dataset
        - **Source:** Oxford Parkinson's Disease Detection Dataset (Little et al., 2007/2008)
        - **Size:** 195 sustained-vowel voice recordings across **32 unique subject IDs**
          (24 Parkinson's subjects / 147 recordings, 8 healthy controls / 48 recordings)
        - **Features:** 22 acoustic measures + 6 leak-free row-wise engineered features

        ### Leakage Prevention
        1. **Subject Grouping:** Subject IDs (`phon_R01_SXX`) are extracted from `name` and passed
           as `groups` to `StratifiedGroupKFold(n_splits=5)` so no subject appears in both train and test.
        2. **In-Fold Preprocessing:** `StandardScaler` and SMOTE oversampling are fitted strictly
           inside each training fold.
        3. **Clinical Metrics:** Reports Balanced Accuracy, Sensitivity (Recall), Specificity,
           F1-Score, ROC-AUC, and PR-AUC rather than accuracy alone.

        ### Disclaimer
        This application is built strictly for educational and research purposes and must not
        be used for medical diagnosis.
        """
    )
