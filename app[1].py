import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow import keras
from pathlib import Path

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="centered")

BASE = Path(__file__).parent
MODEL_PATH = BASE / "student_performance_ann.keras"
PREPROCESSOR_PATH = BASE / "student_preprocessor.pkl"
XTEST_PATH = BASE / "X_test.csv"
YTEST_PATH = BASE / "y_test.csv"

st.title("🎓 Student Performance Prediction")
st.caption("Artificial Neural Network (ANN) | Student Performance Dataset")
st.write("Select a student from the held-out test dataset to compare the ANN prediction with the actual final grade (G3).")

required = [MODEL_PATH, PREPROCESSOR_PATH, XTEST_PATH, YTEST_PATH]
missing = [p.name for p in required if not p.exists()]
if missing:
    st.error("Required project files are missing: " + ", ".join(missing))
    st.info("Export these files from your trained Google Colab notebook using the export cell provided in EXPORT_FROM_COLAB.txt, then place them beside app.py.")
    st.stop()

@st.cache_resource
def load_assets():
    model = keras.models.load_model(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    X_test = pd.read_csv(XTEST_PATH)
    y_test = pd.read_csv(YTEST_PATH).iloc[:, 0]
    return model, preprocessor, X_test, y_test

model, preprocessor, X_test, y_test = load_assets()

st.metric("Test students available", len(X_test))
student_idx = st.slider("Choose test student number", 0, len(X_test)-1, 0)

if st.button("Predict student performance", type="primary", use_container_width=True):
    student = X_test.iloc[[student_idx]]
    transformed = preprocessor.transform(student)
    prediction = float(np.asarray(model.predict(transformed, verbose=0)).reshape(-1)[0])
    prediction = float(np.clip(prediction, 0, 20))
    actual = float(y_test.iloc[student_idx])
    error = abs(actual - prediction)

    c1, c2 = st.columns(2)
    c1.metric("Predicted G3", f"{prediction:.2f} / 20")
    c2.metric("Actual G3", f"{actual:.2f} / 20")
    st.metric("Absolute prediction error", f"{error:.2f} grade points")
    st.caption("This demonstration uses a record from the project's held-out test set. It is not a prediction for a newly entered student.")

with st.expander("About this model"):
    st.write("The application loads the trained ANN model and the fitted preprocessing pipeline from the project. The preprocessing is applied to the selected test record before prediction.")
    st.write("The output is the predicted final grade G3 on a 0–20 scale.")
