import streamlit as st
import requests


st.title("EuroSAT Front")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file and st.button("Predict"):
    st.image(uploaded_file)
    response = requests.post("http://127.0.0.1:8000/predict", files={"image": uploaded_file})
    if response.ok:
        st.success(f"Ответ:  {response.json()['Answer'].title()}")
    else:
        response = response.json()
        st.error("Something went wrong")

