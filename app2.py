import streamlit as st
import numpy as np
import joblib

# -----------------------
# PAGE CONFIG
# -----------------------
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered"
)

# -----------------------
# CUSTOM CSS
# -----------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to bottom, #111827, #000000);
    color: white;
}

.main-title {
    text-align: center;
    color: #00ff99;
    font-size: 40px;
    font-weight: bold;
    margin-bottom: 20px;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# -----------------------
# LOAD MODEL
# -----------------------
try:
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
except:
    st.error("model.pkl or scaler.pkl not found")
    st.stop()

# -----------------------
# TITLE
# -----------------------
st.markdown(
    '<div class="main-title">❤️ Heart Disease Predictor</div>',
    unsafe_allow_html=True
)

# -----------------------
# SLIDERS
# -----------------------
Age = st.slider("Age", 20, 80, 50)

RestingBP = st.slider(
    "Resting Blood Pressure",
    80,
    200,
    120
)

Cholesterol = st.slider(
    "Cholesterol",
    100,
    400,
    200
)

FastingBS = st.radio(
    "Fasting Blood Sugar > 120 mg/dl",
    [0, 1],
    horizontal=True
)

MaxHR = st.slider(
    "Maximum Heart Rate",
    60,
    220,
    150
)

Oldpeak = st.slider(
    "Oldpeak",
    0.0,
    6.0,
    1.0,
    step=0.1
)

# -----------------------
# OPTIONS
# -----------------------
Sex_M = st.radio(
    "Sex",
    ["Male", "Female"],
    horizontal=True
)

ChestPainType = st.radio(
    "Chest Pain Type",
    ["NAP", "TA", "ATA", "ASY"],
    horizontal=True
)

RestingECG = st.radio(
    "Resting ECG",
    ["Normal", "ST", "LVH"],
    horizontal=True
)

ExerciseAngina = st.radio(
    "Exercise Angina",
    ["Yes", "No"],
    horizontal=True
)

ST_Slope = st.radio(
    "ST Slope",
    ["Up", "Flat", "Down"],
    horizontal=True
)

# -----------------------
# CONVERT VALUES
# -----------------------
Sex_M = 1 if Sex_M == "Male" else 0
ExerciseAngina_Y = 1 if ExerciseAngina == "Yes" else 0

# -----------------------
# PREDICT BUTTON
# -----------------------
if st.button("🔍 Predict", use_container_width=True):

    features = [
        Age,
        RestingBP,
        Cholesterol,
        FastingBS,
        MaxHR,
        Oldpeak,

        Sex_M,

        ChestPainType == "ASY",
        ChestPainType == "ATA",
        ChestPainType == "NAP",
        ChestPainType == "TA",

        RestingECG == "LVH",
        RestingECG == "Normal",
        RestingECG == "ST",

        ExerciseAngina_Y,

        ST_Slope == "Down",
        ST_Slope == "Flat",
        ST_Slope == "Up"
    ]

    features = np.array(features, dtype=float).reshape(1, -1)

    try:
        features = scaler.transform(features)
        prediction = model.predict(features)[0]

        if prediction == 1:
            st.error("⚠ HIGH RISK OF HEART DISEASE")
        else:
            st.success("✅ LOW RISK OF HEART DISEASE")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
