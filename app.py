
import streamlit as st
import numpy as np
import pandas as pd
import pickle

# Load Model
with open('knn_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load Scaler
with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


# Page Configuration
st.set_page_config(
    page_title="KNN Classification",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 KNN Classification")
st.subheader("Heart Disease Prediction System")

st.write("Enter patient information to get a prediction.")

st.divider()

# Input Fields
st.header("Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=45)

    sex_text = st.selectbox("Sex", ["Male", "Female"])
    sex = 1 if sex_text == "Male" else 0

    cp = st.selectbox(
        "Chest Pain Type",
        [0, 1, 2, 3],
        format_func=lambda x: {
            0: "Typical Angina",
            1: "Atypical Angina",
            2: "Non-anginal Pain",
            3: "Asymptomatic"
        }[x]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        min_value=0,
        value=120
    )

    chol = st.number_input(
        "Cholesterol",
        min_value=0,
        value=200
    )

with col2:
    fbs_text = st.selectbox(
        "Fasting Blood Sugar",
        ["False", "True"]
    )
    fbs = 1 if fbs_text == "True" else 0

    restecg = st.selectbox(
        "Resting ECG",
        [0, 1, 2]
    )

    thalach = st.number_input(
        "Maximum Heart Rate",
        min_value=0,
        value=150
    )

    exang_text = st.selectbox(
        "Exercise Induced Angina",
        ["No", "Yes"]
    )
    exang = 1 if exang_text == "Yes" else 0

with col3:
    oldpeak = st.number_input(
        "Oldpeak",
        min_value=0.0,
        value=1.0,
        step=0.1
    )

    slope = st.selectbox(
        "Slope",
        [0, 1, 2]
    )

    ca = st.selectbox(
        "Number of Major Vessels",
        [0, 1, 2, 3, 4]
    )

    thal = st.selectbox(
        "Thal",
        [0, 1, 2, 3]
    )

st.divider()

# Prediction
if st.button("Predict", use_container_width=True):

    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]], columns=[
        'age', 'sex', 'cp', 'trestbps', 'chol',
        'fbs', 'restecg', 'thalach', 'exang',
        'oldpeak', 'slope', 'ca', 'thal'
    ])

    # Standardization
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease Detected")

    st.write("Prediction:", 
             "Heart Disease" if prediction == 1 else "No Heart Disease")

    st.caption("This is a machine-learning prediction, not a medical diagnosis.")
