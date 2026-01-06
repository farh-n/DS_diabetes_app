import streamlit as st
import numpy as np
import joblib 

model=joblib.load("model.pkl")
scaler=joblib.load("scaler.pkl")
THRESHOLD=0.35
st.title("Diabetes Prediction App")
st.write("Logistic Regression based Diabetes Risk Predictor")

pregnancies=st.number_input("Pregnancies",0,20)
glucose=st.number_input("Glucose",0,300)
bp=st.number_input("Blood Pressure",0,200)
skin=st.number_input("Skin Thickness",0,100)
insulin=st.number_input("Insulin",0,900)
bmi=st.number_input("BMI",0.0,70.0)
dpf=st.number_input("Diabetes Pedigree Function",0.0,3.0)
age=st.number_input("Age",0,120)

X=np.array([[pregnancies,glucose,bp,skin,insulin,bmi,dpf,age]])

X_scaled=scaler.transform(X)

prob = model.predict_proba(X_scaled)[0][1]
prediction = int(prob >= THRESHOLD)

if st.button("Predict"):
    st.write(f"Diabetes Probability: {prob:.2f}")

    if prediction == 1:
        st.error("High risk of Diabetes")
    else:
        st.success("Low risk of Diabetes")
