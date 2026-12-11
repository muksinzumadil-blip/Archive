import streamlit as st
import requests

st.title("EuroSAT Classifier")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file and st.button("Predict"):
    st.image(uploaded_file)
    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            files={"image": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
        )
        if response.ok:
            st.success(f"Ответ: {response.json()['Answer']}")
        else:
            st.error(f"Ошибка сервера: {response.status_code}")
    except requests.exceptions.ConnectionError:
        st.error("FastAPI сервер не запущен. Запусти main.py")