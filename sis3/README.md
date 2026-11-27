# SIS 3
This is continuation of Practical Task 6 (model + FastAPI + Docker). In task 6 I used iris, but for this SIS I have chosen the `Bank Marketing` dataset from SIS 2, because it is more interesting and I already know it. The model predicts if a client will subscribe to a term deposit (`yes` or `no`).

New things compared to task 6:
- MLflow for experiment tracking and model registry
- Streamlit frontend, so user doesnt need to write json in swagger

---
## How it works

    user -> Streamlit (port 8501) -> FastAPI (port 8000) -> MLflow (port 5050)

The user fills a form in Streamlit, Streamlit sends it to `/predict` in FastAPI, and FastAPI uses the model that is registered in MLflow. If MLflow is not running, the API just loads `model.joblib` like in task 6.

Files:
- `train.py` - preprocessing, training, logging to mlflow, registering the model
- `main.py` - FastAPI app
- `app.py` - Streamlit app
- `columns.json` - column names after one hot encoding, the API needs them to build the same table
- `model.joblib` - saved best model
- `Dockerfile`, `Dockerfile.streamlit`, `docker-compose.yml` - for docker

---
## Preprocessing
I removed `duration`, because it is only known after the call ends, so using it for prediction is not fair. I also removed `day`, `month` and `contact` so the form in the app is not too long. Target `y` is mapped to 0 and 1, and categories are one hot encoded with `get_dummies(drop_first=True)`, same as in SIS 2. Only about 12% of clients said `yes`, so i used `class_weight="balanced"`.

---
## MLflow
`train.py` creates the experiment `bank-marketing-rf` and trains Random Forest with 4 different hyperparameter sets. Every set is a separate run, so they can be compared in the MLflow UI.

For each run it logs:
- params: n_estimators, max_depth, min_samples_leaf, class_weight, test_size, random_state
- metrics: accuracy, f1, precision, recall, roc_auc
- artifacts: model.joblib, columns.json, confusion matrix picture and the model in mlflow format

After that, the run with the best F1 is registered in the Model Registry as `bank-subscription-model`. Every time train.py runs, a new version is created (1, 2, 3...). The newest one gets the alias `production`, and the API loads the model by this alias.

My results:

| run | accuracy | f1 | recall | roc_auc |
|---|---|---|---|---|
| rf_50_depth5_leaf1 | 0.803 | 0.381 | 0.518 | 0.743 |
| rf_100_depth10_leaf5 | 0.789 | 0.377 | 0.546 | 0.749 |
| rf_150_depth14_leaf5 | 0.797 | 0.392 | 0.560 | 0.750 |
| rf_200_depthNone_leaf1 | 0.851 | 0.340 | 0.328 | 0.702 |

The last model has the highest accuracy but the lowest F1 and recall. It predicts `no` most of the time, and because most clients are `no` the accuracy looks good. Same thing as in SIS 2, accuracy alone is not enough here, so i choose the model by F1. F1 is lower than in SIS 2 because there I used `duration`.

---
## Setup

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Run locally
Need 4 terminals (with venv activated in each).

1. MLflow server (I use port 5050 because 5000 is taken by AirPlay on mac)

        mlflow server --host 127.0.0.1 --port 5050 --backend-store-uri sqlite:///mlflow_data/mlflow.db --artifacts-destination mlflow_data/artifacts

    MLflow UI: http://127.0.0.1:5050

2. Train and register the model

        python train.py

3. API

        uvicorn main:app --reload

    Swagger: http://127.0.0.1:8000/docs

4. Streamlit

        streamlit run app.py

    Then open http://localhost:8501

## Run with Docker
Only the API, same as in task 6 (inside the container there is no mlflow, so it uses model.joblib):

    docker build -t ml-fastapi .
    docker run -p 8000:8000 ml-fastapi

Everything together:

    docker compose up -d mlflow
    python train.py
    docker compose up --build api frontend

If the API started before the model was registered, press "Reload model" in Streamlit.

---
## Endpoints
- GET / - returns a message that API is running
- GET /model-info - shows which model version is loaded
- POST /predict - takes client info, returns `yes`/`no` and probability of yes
- POST /reload - loads the newest production model after running train.py again

Example for /predict in swagger:

    {
      "age": 65,
      "job": "retired",
      "marital": "married",
      "education": "tertiary",
      "default": "no",
      "balance": 8000,
      "housing": "no",
      "loan": "no",
      "campaign": 1,
      "pdays": 90,
      "previous": 3,
      "poutcome": "success"
    }

Response: `{"prediction": "yes", "probability_yes": 0.95, "model_version": "1"}`
