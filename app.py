import streamlit as st
import pandas as pd
import joblib

loaded_model = joblib.load("transformer_model.pkl")
st.title("Transformer Overload Prediction")

load = st.number_input("Enter load")
Temperature = st.number_input("Enter temperature")
Humidity = st.number_input("Enter Humidity")

if st.button("Predict"):
   
  new_data_1 =  pd.DataFrame({"Load": [load], "Temperature": [Temperature], "Humidity": [Humidity]})

  prediction = loaded_model.predict(new_data_1)[0]
  probability = loaded_model.predict_proba(new_data_1)[0][1]

  #st.write(f"Prediction: {prediction}") #This line can be removed as we dont need to show 1 or 0 instead we have added the if condition below
  if prediction == 1:
    st.error("⚠️ OVERLOAD RISK")
  else:
    st.success("✅ NORMAL")

  st.write(f"overload Probability: {probability*100: .2f}%")