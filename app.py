import streamlit as st
import pandas as pd
import numpy as np
import joblib

heart_failure_model = joblib.load('heart_failure_model.pkl')
heart_failure_scaler = joblib.load('scaler.pkl')

st.title("Heart Failure Prediction App by DD")

age = st.slider("Age",20,100)
anaemia = st.selectbox("Anaemia", [0, 1])
creatinine = st.number_input("Creatinine Phosphokinase (cpk) Level", min_value=0, max_value=10000,value=100)
diabetes = st.radio("Diabetes (0: No, 1: Yes)", [0, 1])
ef = st.number_input("Ejection Fraction (percentage)", min_value=0, max_value=100, value=50)
high_blood_pressure = st.radio("High Blood Pressure (0: No, 1: Yes)", [0, 1])
platelets = st.number_input("Platelets Count", min_value=0, max_value=1000000, value=250000)
serum_creatinine = st.number_input("Serum Creatinine Level", min_value=0.0, max_value=10.0, value=1.0)
serum_sodium = st.number_input("Serum Sodium Level", min_value=0, max_value=200, value=135)
sex = st.radio("Sex (0: Female, 1: Male)", [0, 1])
smoking = st.radio("Smoking (0: No, 1: Yes)", [0, 1])
time = st.number_input("Follow Up Period (in days)", min_value=0, max_value=500, value=100)

if st.button("Heart Failure Prediction"):
    heart_input =  [age, anaemia, creatinine, diabetes, ef, high_blood_pressure, platelets, serum_creatinine, serum_sodium, sex, smoking, time]

    scaled = heart_failure_scaler.transform([heart_input])
    prediction = heart_failure_model.predict(scaled)

    if prediction[0] == 1:
        st.success("The patient is at high risk of heart failure.")
    else:
        st.success("The patient is at low risk of heart failure.")