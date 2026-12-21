import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction | Cardiovascular Risk Assessment",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS — Dark Navy & Teal Healthcare Theme
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-primary: #07111f;
        --bg-secondary: #0c1b2e;
        --bg-card: rgba(13, 29, 49, 0.88);
        --bg-card-elevated: rgba(17, 38, 64, 0.95);
        --border-subtle: rgba(45, 212, 191, 0.18);
        --border-strong: rgba(45, 212, 191, 0.42);
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --teal-400: #2dd4bf;
        --teal-500: #14b8a6;
        --teal-600: #0d9488;
        --danger-bg: rgba(127, 29, 29, 0.35);
        --danger-border: rgba(248, 113, 113, 0.55);
        --danger-text: #fca5a5;
        --success-bg: rgba(13, 148, 136, 0.22);
        --success-border: rgba(45, 212, 191, 0.55);
        --success-text: #5eead4;
    }

    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        background: radial-gradient(circle at 12% 8%, #102a47 0%, #07111f 48%, #050c16 100%);
        color: var(--text-primary);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1160px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Hero Header Card */
    .hero-card {
        background: linear-gradient(135deg, rgba(15, 36, 61, 0.95) 0%, rgba(10, 25, 44, 0.92) 60%, rgba(13, 74, 78, 0.45) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 20px;
        padding: 2rem 2.25rem;
        margin-bottom: 1.75rem;
        box-shadow: 0 20px 45px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    }

    .ml-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: rgba(20, 184, 166, 0.14);
        border: 1px solid var(--border-strong);
        color: var(--teal-400);
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.38rem 0.85rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
    }

    .hero-title {
        font-size: clamp(1.85rem, 3.4vw, 2.65rem);
        font-weight: 800;
        line-height: 1.15;
        color: #ffffff;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        color: var(--text-secondary);
        margin: 0;
        font-weight: 400;
    }

    /* Section & Card Containers */
    .section-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 18px;
        padding: 1.6rem 1.75rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.3);
    }

    .section-heading {
        font-size: 1.18rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.25rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .section-caption {
        font-size: 0.88rem;
        color: var(--text-secondary);
        margin: 0 0 1.25rem 0;
    }

    .col-header {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--teal-400);
        padding-bottom: 0.45rem;
        border-bottom: 1px solid rgba(45, 212, 191, 0.16);
        margin-bottom: 1rem;
    }

    /* Input Labels & Widgets */
    label, .stNumberInput label, .stSelectbox label {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background-color: #091627 !important;
        border-color: rgba(148, 163, 184, 0.25) !important;
        border-radius: 10px !important;
        color: #f8fafc !important;
    }

    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        border-color: var(--teal-400) !important;
        box-shadow: 0 0 0 2px rgba(45, 212, 191, 0.2) !important;
    }

    /* Primary Teal Prediction Button */
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button {
        width: 100%;
        background: linear-gradient(135deg, #14b8a6 0%, #0d9488 100%) !important;
        color: #041019 !important;
        font-weight: 800 !important;
        font-size: 1.02rem !important;
        letter-spacing: 0.01em;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.82rem 1.4rem !important;
        box-shadow: 0 10px 24px rgba(20, 184, 166, 0.28) !important;
        transition: all 0.22s ease !important;
    }

    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, #2dd4bf 0%, #14b8a6 100%) !important;
        transform: translateY(-2px);
        box-shadow: 0 14px 30px rgba(45, 212, 191, 0.38) !important;
    }

    div.stButton > button[kind="primary"]:active,
    div.stFormSubmitButton > button:active {
        transform: translateY(0px);
    }

    /* Secondary Reset Button */
    div.stButton > button[kind="secondary"] {
        width: 100%;
        background: rgba(15, 34, 58, 0.85) !important;
        color: #cbd5e1 !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        border-radius: 12px !important;
        padding: 0.78rem 1.2rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }

    div.stButton > button[kind="secondary"]:hover {
        border-color: var(--teal-400) !important;
        color: #ffffff !important;
        background: rgba(20, 184, 166, 0.12) !important;
    }

    /* Prediction Result Cards */
    .result-card-high {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.42) 0%, rgba(30, 15, 26, 0.92) 100%);
        border: 1.5px solid var(--danger-border);
        border-radius: 18px;
        padding: 1.75rem 2rem;
        margin: 1.25rem 0 1.5rem 0;
        box-shadow: 0 16px 36px rgba(127, 29, 29, 0.28);
    }

    .result-card-low {
        background: linear-gradient(135deg, rgba(13, 148, 136, 0.26) 0%, rgba(10, 28, 45, 0.94) 100%);
        border: 1.5px solid var(--success-border);
        border-radius: 18px;
        padding: 1.75rem 2rem;
        margin: 1.25rem 0 1.5rem 0;
        box-shadow: 0 16px 36px rgba(13, 148, 136, 0.22);
    }

    .result-tag-high {
        display: inline-block;
        background: rgba(248, 113, 113, 0.16);
        color: var(--danger-text);
        border: 1px solid rgba(248, 113, 113, 0.4);
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.65rem;
    }

    .result-tag-low {
        display: inline-block;
        background: rgba(45, 212, 191, 0.16);
        color: var(--success-text);
        border: 1px solid rgba(45, 212, 191, 0.45);
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.65rem;
    }

    .result-headline-high {
        font-size: 1.9rem;
        font-weight: 800;
        color: #fecaca;
        margin: 0 0 0.4rem 0;
    }

    .result-headline-low {
        font-size: 1.9rem;
        font-weight: 800;
        color: #ccfbf1;
        margin: 0 0 0.4rem 0;
    }

    .result-meta {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin: 0;
    }

    /* Patient Summary Grid */
    .summary-pill {
        background: rgba(9, 22, 39, 0.9);
        border: 1px solid rgba(45, 212, 191, 0.16);
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.65rem;
    }

    .summary-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-secondary);
        display: block;
    }

    .summary-value {
        font-size: 0.96rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.15rem;
        display: block;
    }

    /* Medical Info Cards */
    .info-card {
        background: var(--bg-card-elevated);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 1.3rem 1.4rem;
        height: 100%;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.25);
    }

    .info-card-title {
        font-size: 1rem;
        font-weight: 700;
        color: var(--teal-400);
        margin: 0 0 0.45rem 0;
    }

    .info-card-text {
        font-size: 0.88rem;
        line-height: 1.55;
        color: var(--text-secondary);
        margin: 0;
    }

    /* Footer */
    .app-footer {
        margin-top: 2.25rem;
        padding: 1.25rem 1.5rem;
        border-top: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        background: rgba(8, 18, 32, 0.72);
        text-align: center;
        color: var(--text-secondary);
        font-size: 0.84rem;
        line-height: 1.6;
    }

    @media (max-width: 768px) {
        .hero-card {
            padding: 1.4rem 1.25rem;
        }
        .section-card {
            padding: 1.15rem 1.05rem;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Load Artifacts (Cached, Read-Only)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_artifacts():
    model_path = os.path.join(BASE_DIR, "KNN_heart.pkl")
    scaler_path = os.path.join(BASE_DIR, "scaler.pkl")
    columns_path = os.path.join(BASE_DIR, "columns.pkl")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    columns = joblib.load(columns_path)
    return model, scaler, columns


try:
    knn_model, scaler, model_columns = load_artifacts()
except Exception as exc:
    st.error(
        f"Unable to load model artifacts (`KNN_heart.pkl`, `scaler.pkl`, `columns.pkl`) "
        f"from `{BASE_DIR}`. Please verify all files are present in the project folder."
    )
    st.exception(exc)
    st.stop()


# ---------------------------------------------------------------------------
# Feature Encoding & Alignment Helper
# ---------------------------------------------------------------------------
def build_aligned_features(patient_data: dict, expected_columns: list) -> pd.DataFrame:
    """
    Constructs a single-row DataFrame from raw patient inputs and aligns it
    strictly with `columns.pkl` using one-hot encoding (`pd.get_dummies`).
    """
    raw_df = pd.DataFrame([patient_data])
    encoded_df = pd.get_dummies(raw_df)

    # Align strictly to columns.pkl (missing dummy columns become 0; extra drop)
    aligned_df = encoded_df.reindex(columns=expected_columns, fill_value=0)

    # Apply fitted scaler cleanly without modifying columns.pkl or the model
    if hasattr(scaler, "feature_names_in_"):
        scaler_cols = list(scaler.feature_names_in_)
        scaler_input = aligned_df.reindex(columns=scaler_cols, fill_value=0)
        scaled_values = scaler.transform(scaler_input)
        aligned_df[scaler_cols] = scaled_values
    else:
        n_features = getattr(scaler, "n_features_in_", None)
        if n_features == aligned_df.shape[1]:
            aligned_df = pd.DataFrame(
                scaler.transform(aligned_df),
                columns=expected_columns,
                index=aligned_df.index,
            )
        else:
            numeric_cols = [
                c for c in ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
                if c in aligned_df.columns
            ]
            if numeric_cols and (n_features is None or n_features == len(numeric_cols)):
                aligned_df[numeric_cols] = scaler.transform(aligned_df[numeric_cols])

    return aligned_df[expected_columns]


# ---------------------------------------------------------------------------
# Default Form Values & Session State Initialization
# ---------------------------------------------------------------------------
DEFAULTS = {
    "age": 48,
    "sex": "M",
    "chest_pain": "ATA",
    "resting_bp": 130,
    "cholesterol": 220,
    "fasting_bs": 0,
    "resting_ecg": "Normal",
    "max_hr": 145,
    "exercise_angina": "N",
    "oldpeak": 0.0,
    "st_slope": "Up",
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


def reset_form():
    for key, val in DEFAULTS.items():
        st.session_state[key] = val
    st.session_state.prediction_result = None


# ---------------------------------------------------------------------------
# Header Section
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="ml-badge">⚡ Machine Learning Powered</div>
        <h1 class="hero-title">🫀 Heart Disease Prediction</h1>
        <p class="hero-subtitle">AI-powered cardiovascular risk assessment.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Patient Information Form (Two Columns)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="section-card">
        <h2 class="section-heading">🩺 Patient Information Form</h2>
        <p class="section-caption">Enter clinical and diagnostic parameters across both columns to evaluate cardiovascular risk.</p>
    """,
    unsafe_allow_html=True,
)

with st.form(key="patient_assessment_form", clear_on_submit=False):
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown('<div class="col-header">👤 Demographics & Baseline Vitals</div>', unsafe_allow_html=True)

        age = st.number_input(
            "🎂 Age (years)",
            min_value=1,
            max_value=120,
            value=st.session_state.age,
            step=1,
            help="Patient age in completed years.",
        )

        sex_label = st.selectbox(
            "⚧ Sex",
            options=["Male (M)", "Female (F)"],
            index=0 if st.session_state.sex == "M" else 1,
            help="Biological sex recorded in the dataset (M / F).",
        )
        sex = "M" if sex_label.startswith("Male") else "F"

        chest_pain_options = ["ATA", "NAP", "ASY", "TA"]
        chest_pain_descriptions = {
            "ATA": "ATA — Atypical Angina",
            "NAP": "NAP — Non-Anginal Pain",
            "ASY": "ASY — Asymptomatic",
            "TA": "TA — Typical Angina",
        }
        chest_pain = st.selectbox(
            "💔 Chest Pain Type",
            options=chest_pain_options,
            index=chest_pain_options.index(st.session_state.chest_pain),
            format_func=lambda x: chest_pain_descriptions[x],
            help="Type of chest pain experienced by the patient.",
        )

        resting_bp = st.number_input(
            "🩸 Resting Blood Pressure (mm Hg)",
            min_value=0,
            max_value=260,
            value=st.session_state.resting_bp,
            step=1,
            help="Resting systolic blood pressure in mm Hg.",
        )

        cholesterol = st.number_input(
            "🧪 Cholesterol (mg/dL)",
            min_value=0,
            max_value=650,
            value=st.session_state.cholesterol,
            step=1,
            help="Serum cholesterol level in mg/dL.",
        )

        fasting_bs_label = st.selectbox(
            "🍬 Fasting Blood Sugar (> 120 mg/dL)",
            options=["Normal / ≤ 120 mg/dL (0)", "Elevated / > 120 mg/dL (1)"],
            index=0 if st.session_state.fasting_bs == 0 else 1,
            help="Whether fasting blood sugar exceeds 120 mg/dL (1 = True, 0 = False).",
        )
        fasting_bs = 0 if fasting_bs_label.endswith("(0)") else 1

    with col_right:
        st.markdown('<div class="col-header">📈 Cardiac & Exercise Diagnostics</div>', unsafe_allow_html=True)

        resting_ecg_options = ["Normal", "ST", "LVH"]
        resting_ecg_descriptions = {
            "Normal": "Normal — Normal Resting ECG",
            "ST": "ST — ST-T Wave Abnormality",
            "LVH": "LVH — Left Ventricular Hypertrophy",
        }
        resting_ecg = st.selectbox(
            "📉 Resting ECG",
            options=resting_ecg_options,
            index=resting_ecg_options.index(st.session_state.resting_ecg),
            format_func=lambda x: resting_ecg_descriptions[x],
            help="Resting electrocardiogram result.",
        )

        max_hr = st.number_input(
            "💓 Maximum Heart Rate (bpm)",
            min_value=50,
            max_value=250,
            value=st.session_state.max_hr,
            step=1,
            help="Maximum heart rate achieved during exercise testing.",
        )

        exercise_angina_label = st.selectbox(
            "🏃 Exercise-Induced Angina",
            options=["No (N)", "Yes (Y)"],
            index=0 if st.session_state.exercise_angina == "N" else 1,
            help="Angina induced by exercise (Y = Yes, N = No).",
        )
        exercise_angina = "N" if exercise_angina_label.startswith("No") else "Y"

        oldpeak = st.number_input(
            "📐 Oldpeak (ST Depression)",
            min_value=-5.0,
            max_value=10.0,
            value=float(st.session_state.oldpeak),
            step=0.1,
            format="%.1f",
            help="Numeric ST depression value induced by exercise relative to rest.",
        )

        st_slope_options = ["Up", "Flat", "Down"]
        st_slope_descriptions = {
            "Up": "Up — Upsloping",
            "Flat": "Flat — Flat",
            "Down": "Down — Downsloping",
        }
        st_slope = st.selectbox(
            "📊 ST Slope",
            options=st_slope_options,
            index=st_slope_options.index(st.session_state.st_slope),
            format_func=lambda x: st_slope_descriptions[x],
            help="Slope of the peak exercise ST segment.",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    btn_col_main, btn_col_clear = st.columns([3, 1], gap="medium")

    with btn_col_main:
        submitted = st.form_submit_button("🔍 Predict Cardiovascular Risk", type="primary")

    with btn_col_clear:
        cleared = st.form_submit_button("↺ Clear / Reset")

st.markdown("</div>", unsafe_allow_html=True)

if cleared:
    reset_form()
    st.rerun()


# ---------------------------------------------------------------------------
# Handle Prediction Execution
# ---------------------------------------------------------------------------
if submitted:
    # Sync latest widget values into session state
    st.session_state.age = age
    st.session_state.sex = sex
    st.session_state.chest_pain = chest_pain
    st.session_state.resting_bp = resting_bp
    st.session_state.cholesterol = cholesterol
    st.session_state.fasting_bs = fasting_bs
    st.session_state.resting_ecg = resting_ecg
    st.session_state.max_hr = max_hr
    st.session_state.exercise_angina = exercise_angina
    st.session_state.oldpeak = oldpeak
    st.session_state.st_slope = st_slope

    patient_record = {
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope,
    }

    try:
        with st.spinner("Analyzing cardiovascular parameters with KNN model..."):
            X_input = build_aligned_features(patient_record, list(model_columns))
            raw_pred = knn_model.predict(X_input)[0]
            pred_int = int(raw_pred)

        st.session_state.prediction_result = {
            "pred_int": pred_int,
            "is_high_risk": pred_int == 1,
            "summary": {
                "Age": f"{age} yrs",
                "Sex": sex,
                "Chest Pain Type": chest_pain,
                "Resting BP": f"{resting_bp} mm Hg",
                "Cholesterol": f"{cholesterol} mg/dL",
                "Fasting Blood Sugar": "> 120 mg/dL (Yes)" if fasting_bs == 1 else "≤ 120 mg/dL (No)",
                "Resting ECG": resting_ecg,
                "Max Heart Rate": f"{max_hr} bpm",
                "Exercise Angina": "Yes (Y)" if exercise_angina == "Y" else "No (N)",
                "Oldpeak": f"{oldpeak:.1f}",
                "ST Slope": st_slope,
            },
        }
    except Exception as exc:
        st.error("An error occurred while running the prediction. Please verify your inputs and model files.")
        st.exception(exc)


# ---------------------------------------------------------------------------
# Prediction Result & Patient Input Summary
# ---------------------------------------------------------------------------
if st.session_state.prediction_result is not None:
    res = st.session_state.prediction_result
    is_high = res["is_high_risk"]
    pred_code = res["pred_int"]

    if is_high:
        st.markdown(
            f"""
            <div class="result-card-high">
                <span class="result-tag-high">⚠️ Elevated Risk Indicator</span>
                <div class="result-headline-high">Higher Risk</div>
                <p class="result-meta">
                    <strong>Model Prediction:</strong> {pred_code} (Heart Disease Positive class)  | 
                    Classifier: K-Nearest Neighbors (<code>KNN_heart.pkl</code>)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-card-low">
                <span class="result-tag-low">✅ Favorable Risk Indicator</span>
                <div class="result-headline-low">Lower Risk</div>
                <p class="result-meta">
                    <strong>Model Prediction:</strong> {pred_code} (Normal / Non-Disease class)  | 
                    Classifier: K-Nearest Neighbors (<code>KNN_heart.pkl</code>)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Patient Input Summary Card
    st.markdown(
        """
        <div class="section-card">
            <h3 class="section-heading">📋 Patient Input Summary</h3>
            <p class="section-caption">Snapshot of the clinical values submitted for this assessment.</p>
        """,
        unsafe_allow_html=True,
    )

    summary_items = list(res["summary"].items())
    for row_start in range(0, len(summary_items), 4):
        row_cols = st.columns(4, gap="small")
        for idx, (label, val) in enumerate(summary_items[row_start : row_start + 4]):
            with row_cols[idx]:
                st.markdown(
                    f"""
                    <div class="summary-pill">
                        <span class="summary-label">{label}</span>
                        <span class="summary-value">{val}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Medical-Themed Information Cards
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="section-card">
        <h3 class="section-heading">🏥 Cardiovascular Clinical Context</h3>
        <p class="section-caption">Key cardiac indicators evaluated by the model and their clinical relevance.</p>
    """,
    unsafe_allow_html=True,
)

info_c1, info_c2, info_c3 = st.columns(3, gap="medium")

with info_c1:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">🩺 Chest Pain & Angina</div>
            <p class="info-card-text">
                Chest discomfort patterns (such as Typical Angina, Atypical Angina, Non-Anginal Pain,
                or Asymptomatic presentation) and exercise-induced angina help distinguish coronary
                ischemia from non-cardiac causes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with info_c2:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">💓 Blood Pressure, Lipids & Glucose</div>
            <p class="info-card-text">
                Resting blood pressure, serum cholesterol, and elevated fasting blood sugar
                (> 120 mg/dL) represent key systemic cardiometabolic factors associated with
                vascular strain and atherosclerosis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with info_c3:
    st.markdown(
        """
        <div class="info-card">
            <div class="info-card-title">📈 ECG, Peak HR & ST Segment</div>
            <p class="info-card-text">
                Resting ECG findings, maximum heart rate achieved during exertion, ST depression
                (Oldpeak), and ST slope capture electrical and hemodynamic responses under stress.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Educational Disclaimer Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-footer">
        <strong>Educational Disclaimer:</strong> This application is an educational Machine Learning project
        built with Streamlit and a K-Nearest Neighbors model for demonstration and learning purposes only.
        It is <strong>not</strong> a medical device and does not substitute for professional medical advice,
        diagnosis, or clinical evaluation. Always consult a qualified healthcare professional regarding health concerns.
    </div>
    """,
    unsafe_allow_html=True,
)