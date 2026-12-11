from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# -----------------------------------------------------------------------------
# App setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CardioSense | Heart Risk Screening",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent


def load_artifacts():
    """Load the model files from the same folder as this app."""
    required = ["model.pkl", "scaler.pkl", "columns.pkl"]
    missing = [name for name in required if not (BASE_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact(s): " + ", ".join(missing)
        )

    model = joblib.load(BASE_DIR / "model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    columns = joblib.load(BASE_DIR / "columns.pkl")
    return model, scaler, columns


@st.cache_resource(show_spinner=False)
def get_artifacts():
    return load_artifacts()


# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #eaf2ff;
        --muted: #9bacbf;
        --panel: rgba(16, 29, 50, 0.88);
        --line: rgba(148, 163, 184, 0.17);
        --accent: #ff526d;
        --accent-2: #ff8a5b;
        --blue: #65a9ff;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 4%, rgba(255, 82, 109, 0.16), transparent 29rem),
            radial-gradient(circle at 90% 12%, rgba(101, 169, 255, 0.14), transparent 26rem),
            #07111f;
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }

    .block-container { max-width: 1420px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #0a1728; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] .block-container { padding: 2rem 1.25rem; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -0.03em; }
    h1 { font-size: clamp(2.2rem, 4vw, 4.4rem) !important; line-height: 0.98 !important; }
    h2 { font-size: 1.55rem !important; }
    p, label, .stMarkdown { color: var(--ink); }

    .hero { padding: 1.3rem 0 1.4rem; }
    .eyebrow { color: #ff9ca9; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; font-size: .73rem; }
    .hero-copy { max-width: 760px; color: var(--muted); font-size: 1.04rem; line-height: 1.65; }
    .hero-rule { height: 3px; width: 68px; background: linear-gradient(90deg, var(--accent), var(--accent-2)); border-radius: 99px; margin: 1.2rem 0; }

    .panel, .metric-card, .info-card {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 1.2rem 1.25rem;
        box-shadow: 0 18px 60px rgba(0, 0, 0, .16);
    }
    .panel-title { font-family: 'Space Grotesk'; font-size: 1.08rem; font-weight: 700; margin-bottom: .85rem; }
    .panel-subtitle { color: var(--muted); font-size: .88rem; margin-top: -.55rem; margin-bottom: 1rem; }
    .metric-label { color: var(--muted); font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; }
    .metric-value { font-family: 'Space Grotesk'; font-size: 1.65rem; font-weight: 700; margin-top: .25rem; }
    .metric-note { color: var(--muted); font-size: .8rem; margin-top: .2rem; }

    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div,
    .stSlider [data-baseweb="slider"] { border-radius: 11px; }
    .stButton > button { border-radius: 12px; border: 1px solid rgba(255,255,255,.15); font-weight: 700; min-height: 3rem; }
    .predict-button > button { background: linear-gradient(135deg, var(--accent), var(--accent-2)); color: white; border: 0; font-size: 1.02rem; }
    .predict-button > button:hover { color: white; filter: brightness(1.08); }
    div[data-testid="stForm"] { border: 0; padding: 0; }

    .risk-high { background: linear-gradient(135deg, rgba(177, 34, 59, .45), rgba(80, 15, 34, .8)); border: 1px solid rgba(255, 117, 137, .45); }
    .risk-low { background: linear-gradient(135deg, rgba(9, 116, 102, .38), rgba(5, 55, 66, .8)); border: 1px solid rgba(83, 225, 198, .38); }
    .risk-title { font-family: 'Space Grotesk'; font-size: 1.8rem; font-weight: 700; }
    .risk-copy { color: #d7e2ef; line-height: 1.55; }
    .disclaimer { color: #9bacbf; font-size: .76rem; line-height: 1.5; border-top: 1px solid var(--line); padding-top: .9rem; margin-top: 1rem; }
    .footer { color: #72869d; font-size: .78rem; text-align: center; padding-top: 2.3rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


try:
    model, scaler, columns = get_artifacts()
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.info("Keep model.pkl, scaler.pkl, and columns.pkl beside app.py, then restart Streamlit.")
    st.stop()


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ❤️ CardioSense")
    st.caption("A machine-learning powered screening companion")
    st.divider()
    st.markdown("### How to use")
    st.markdown(
        "1. Enter the patient measurements.\n"
        "2. Select the symptom and ECG categories.\n"
        "3. Run the screening to see the model estimate."
    )
    st.divider()
    st.markdown("### Model snapshot")
    st.metric("Algorithm", "Logistic Regression")
    st.metric("Input features", len(columns))
    st.caption("The model output is a risk estimate, not a medical diagnosis.")


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">CARDIOVASCULAR SCREENING • ML DASHBOARD</div>
        <h1>Understand the signal<br>behind the heartbeat.</h1>
        <div class="hero-rule"></div>
        <p class="hero-copy">Enter a few clinical indicators to receive an instant, interpretable heart-disease risk estimate. Designed for learning and preliminary screening workflows.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Input form
# -----------------------------------------------------------------------------
st.markdown('<div class="panel-title">Patient assessment</div>', unsafe_allow_html=True)
st.markdown('<div class="panel-subtitle">Use the latest available clinical measurements for the most meaningful estimate.</div>', unsafe_allow_html=True)

with st.form("assessment_form"):
    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.markdown("#### Demographics")
        age = st.slider("Age", 18, 100, 50, help="Patient age in years.")
        sex = st.selectbox("Sex", ["Male", "Female"])
        fasting_bs = st.selectbox(
            "Fasting blood sugar",
            ["≤ 120 mg/dl", "> 120 mg/dl"],
            help="Whether fasting blood sugar is above 120 mg/dl.",
        )

    with c2:
        st.markdown("#### Measurements")
        resting_bp = st.slider(
            "Resting blood pressure",
            70,
            220,
            120,
            help="Resting systolic blood pressure in mm Hg.",
        )
        cholesterol = st.slider(
            "Serum cholesterol",
            80,
            650,
            200,
            help="Serum cholesterol in mg/dl.",
        )
        max_hr = st.slider(
            "Maximum heart rate",
            60,
            220,
            150,
            help="Maximum heart rate achieved during the test.",
        )
        oldpeak = st.number_input(
            "ST depression (Oldpeak)",
            min_value=0.0,
            max_value=8.0,
            value=1.0,
            step=0.1,
            help="ST depression induced by exercise relative to rest.",
        )

    with c3:
        st.markdown("#### Symptoms & ECG")
        chest_pain = st.selectbox(
            "Chest pain type",
            ["ATA", "NAP", "TA", "ASY"],
            format_func=lambda x: {
                "ATA": "Atypical angina (ATA)",
                "NAP": "Non-anginal pain (NAP)",
                "TA": "Typical angina (TA)",
                "ASY": "Asymptomatic (ASY)",
            }[x],
        )
        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"],
            format_func=lambda x: {
                "Normal": "Normal",
                "ST": "ST-T wave abnormality (ST)",
                "LVH": "Left ventricular hypertrophy (LVH)",
            }[x],
        )
        exercise_angina = st.selectbox("Exercise-induced angina", ["No", "Yes"])
        st_slope = st.selectbox(
            "ST slope",
            ["Up", "Flat", "Down"],
            format_func=lambda x: {"Up": "Upward", "Flat": "Flat", "Down": "Downward"}[x],
        )

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("🔍  Run heart-risk screening", use_container_width=True)


def make_features():
    """Build the exact one-hot encoded feature row expected by the saved model."""
    row = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": int(fasting_bs == "> 120 mg/dl"),
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_M": int(sex == "Male"),
        "ChestPainType_ASY": int(chest_pain == "ASY"),
        "ChestPainType_ATA": int(chest_pain == "ATA"),
        "ChestPainType_NAP": int(chest_pain == "NAP"),
        "ChestPainType_TA": int(chest_pain == "TA"),
        "RestingECG_LVH": int(resting_ecg == "LVH"),
        "RestingECG_Normal": int(resting_ecg == "Normal"),
        "RestingECG_ST": int(resting_ecg == "ST"),
        "ExerciseAngina_Y": int(exercise_angina == "Yes"),
        "ST_Slope_Down": int(st_slope == "Down"),
        "ST_Slope_Flat": int(st_slope == "Flat"),
        "ST_Slope_Up": int(st_slope == "Up"),
    }
    return pd.DataFrame([[row.get(name, 0) for name in columns]], columns=columns)


if submitted:
    input_df = make_features()
    try:
        scaled = pd.DataFrame(scaler.transform(input_df), columns=columns)
        prediction = int(model.predict(scaled)[0])
        probability = float(model.predict_proba(scaled)[0][1]) if hasattr(model, "predict_proba") else None
    except Exception as exc:
        st.error(f"Prediction error: {exc}")
        st.stop()

    st.markdown("### Screening result")
    if prediction == 1:
        risk_percent = probability * 100 if probability is not None else None
        result_text = "Elevated risk signal"
        result_copy = "The model detected a pattern associated with heart disease in the supplied measurements. Please seek evaluation from a qualified healthcare professional."
        result_class = "risk-high"
        icon = "⚠️"
    else:
        risk_percent = probability * 100 if probability is not None else None
        result_text = "Lower risk signal"
        result_copy = "The model did not detect a high-risk pattern in the supplied measurements. This does not rule out a health condition or replace clinical advice."
        result_class = "risk-low"
        icon = "✓"

    r1, r2 = st.columns([1.5, 1], gap="large")
    with r1:
        st.markdown(
            f'<div class="panel {result_class}"><div class="risk-title">{icon} {result_text}</div><p class="risk-copy">{result_copy}</p><div class="disclaimer">This screening result is generated by a statistical model for educational and preliminary screening use. It is not a diagnosis, treatment recommendation, or emergency service.</div></div>',
            unsafe_allow_html=True,
        )
    with r2:
        if risk_percent is not None:
            st.metric("Estimated probability", f"{risk_percent:.1f}%")
            st.progress(min(max(risk_percent / 100, 0.0), 1.0))
            st.caption("Probability of the model's positive class")
        else:
            st.metric("Prediction", "Positive" if prediction else "Negative")

    with st.expander("View encoded input sent to the model"):
        st.dataframe(input_df, use_container_width=True, hide_index=True)


st.markdown(
    '<div class="footer">CardioSense • Built with Python, scikit-learn and Streamlit • For educational use only</div>',
    unsafe_allow_html=True,
)
