import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Water Potability Predictor", layout="centered")

# ------------------------
# Load Saved Artifacts
# ------------------------

MODEL_DIR = Path("saved_model")
MODEL_PATH = MODEL_DIR / "best_model.joblib"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
IMPUTER_PATH = MODEL_DIR / "imputer.pkl"

if not MODEL_PATH.exists():
    st.error("❌ Model files not found! Make sure saved_model folder is uploaded.")
    st.stop()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
imputer = joblib.load(IMPUTER_PATH)

st.title("💧 Water Potability Prediction App")
st.write("Enter water quality parameters below and click **Predict**.")

# ------------------------
# Input Fields
# ------------------------

features = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]

user_data = []

col1, col2 = st.columns(2)

for i, f in enumerate(features):
    if i % 2 == 0:
        val = col1.number_input(f, value=0.0)
    else:
        val = col2.number_input(f, value=0.0)
    user_data.append(val)

# ------------------------
# Prediction
# ------------------------

if st.button("Predict Potability"):
    df = pd.DataFrame([user_data], columns=features)

    # impute and scale
    df_imp = pd.DataFrame(imputer.transform(df), columns=df.columns)
    df_scaled = scaler.transform(df_imp)

    pred = model.predict(df_scaled)[0]
    prob = model.predict_proba(df_scaled)[0][1]

    st.subheader("🔍 Prediction Result")
    st.write("**Potable (1)**" if pred == 1 else "**Not Potable (0)**")
    st.write(f"**Confidence:** {prob:.3f}")

# ------------------------
# Footer
# ------------------------
st.markdown("---")
st.caption("Developed with ❤️ using Streamlit")
