import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Bank deposit prediction")
st.title("Will the client subscribe to a term deposit?")
st.write("Fill in the client info and press Predict. The prediction comes from the FastAPI backend "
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
    st.subheader("Personal")
    age = st.number_input("Age", 18, 95, 35)
    job = st.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                               "self-employed", "services", "student", "technician", "unemployed", "unknown"])
    marital = st.selectbox("Marital status", ["married", "single", "divorced"])
    education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])

with col2:
    st.subheader("Bank")
    balance = st.number_input("Balance (euro)", -10000, 100000, 1000)
    default = st.selectbox("Has credit in default?", ["no", "yes"])
    housing = st.selectbox("Has housing loan?", ["no", "yes"])
    loan = st.selectbox("Has personal loan?", ["no", "yes"])

st.subheader("Campaign")
col3, col4 = st.columns(2)
with col3:
    campaign = st.number_input("Contacts during this campaign", 1, 60, 1)
    pdays = st.number_input("Days since last contact (-1 = never contacted)", -1, 900, -1)
with col4:
    previous = st.number_input("Contacts before this campaign", 0, 300, 0)
    poutcome = st.selectbox("Outcome of previous campaign", ["unknown", "failure", "other", "success"])

if st.button("Predict", type="primary"):
    data = {
        "age": age, "job": job, "marital": marital, "education": education,
        "default": default, "balance": balance, "housing": housing, "loan": loan,
        "campaign": campaign, "pdays": pdays, "previous": previous, "poutcome": poutcome,
    }
    try:
        r = requests.post(f"{API_URL}/predict", json=data, timeout=5)
        res = r.json()
        prob = res["probability_yes"]
        if res["prediction"] == "yes":
            st.success(f"Client will probably subscribe (probability {prob:.0%})")
        else:
            st.warning(f"Client will probably NOT subscribe (probability of yes {prob:.0%})")
        st.progress(prob)

        if "history" not in st.session_state:
            st.session_state.history = []
        st.session_state.history.append({**data, "prediction": res["prediction"], "prob_yes": prob})
    except requests.exceptions.RequestException as e:
        st.error(f"Request failed: {e}")

if "history" in st.session_state:
    st.subheader("Previous predictions")
    st.dataframe(pd.DataFrame(st.session_state.history))
