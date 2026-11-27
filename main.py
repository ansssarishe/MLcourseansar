import os

# so the api doesnt wait for minutes if mlflow server is off
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")

import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from fastapi import FastAPI
from pydantic import BaseModel

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
MODEL_NAME = "titanic-survival-model"
MODEL_ALIAS = "production"


def load_model():
    mlflow.set_tracking_uri(MLFLOW_URI)
    try:
        client = mlflow.MlflowClient()
        version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        m = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
        info = {
            "source": "mlflow registry",
            "model_name": MODEL_NAME,
            "version": version.version,
            "description": version.description,
        }
        print("loaded model from mlflow, version", version.version)
    except Exception as e:
        print("could not load from mlflow, using model.joblib:", e)
        m = joblib.load("model.joblib")
        info = {"source": "model.joblib (local file)", "model_name": MODEL_NAME, "version": None}
    return m, info


app = FastAPI()
model, model_info = load_model()


class Passenger(BaseModel):
    pclass: int
    sex: str
    age: float
    sibsp: int
    parch: int
    fare: float


@app.get("/")
def root():
    return {"message": "ML API is running"}


@app.get("/model-info")
def get_model_info():
    return model_info


@app.post("/predict")
def predict(p: Passenger):
    # same columns and same sex encoding as in train.py
    x = pd.DataFrame([{
        "Pclass": p.pclass,
        "Sex": 1 if p.sex == "female" else 0,
        "Age": p.age,
        "SibSp": p.sibsp,
        "Parch": p.parch,
        "Fare": p.fare,
    }])
    pred = int(model.predict(x)[0])
    prob = float(model.predict_proba(x)[0][1])
    return {
        "prediction": "survived" if pred == 1 else "died",
        "survival_probability": round(prob, 3),
        "model_version": model_info["version"],
    }


@app.post("/reload")
def reload_model():
    # use after running train.py again
    global model, model_info
    model, model_info = load_model()
    return model_info
