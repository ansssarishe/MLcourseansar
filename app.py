import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Titanic survival")
st.title("Would you survive the Titanic?")
st.write("Enter passenger info and press Predict. The prediction comes from the FastAPI backend, "
         "which uses the model registered in MLflow.")

with st.sidebar:
    st.header("Model")
    try:
        info = requests.get(f"{API_URL}/model-info", timeout=3).json()
        st.write("Source:", info["source"])
        st.write("Name:", info["model_name"])
        st.write("Version:", info["version"])
        if info.get("description"):
            st.caption(info["description"])
    except requests.exceptions.RequestException:
        st.error("API is not running")

    if st.button("Reload model"):
        try:
            requests.post(f"{API_URL}/reload", timeout=30)
            st.rerun()
        except requests.exceptions.RequestException:
            st.error("Could not reload")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["male", "female"], horizontal=True)
    age = st.slider("Age", 0, 80, 30)
with col2:
    sibsp = st.number_input("Siblings / spouses aboard", 0, 8, 0)
    parch = st.number_input("Parents / children aboard", 0, 6, 0)
    fare = st.number_input("Ticket price", 0.0, 520.0, 15.0)

if st.button("Predict", type="primary"):
    data = {"pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp, "parch": parch, "fare": fare}
    try:
        r = requests.post(f"{API_URL}/predict", json=data, timeout=5)
        res = r.json()
        prob = res["survival_probability"]
        if res["prediction"] == "survived":
            st.success(f"Survived (probability {prob:.0%})")
        else:
            st.error(f"Did not survive (survival probability {prob:.0%})")
        st.progress(prob)

        if "history" not in st.session_state:
            st.session_state.history = []
        st.session_state.history.append({**data, "prediction": res["prediction"], "probability": prob})
    except requests.exceptions.RequestException as e:
        st.error(f"Request failed: {e}")

if "history" in st.session_state:
    st.subheader("Previous predictions")
    st.dataframe(pd.DataFrame(st.session_state.history))
