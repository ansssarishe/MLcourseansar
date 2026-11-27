# SIS 3
This is continuation of Practical Task 6 (model + FastAPI + Docker). In task 6 I used iris, but for this SIS I have chosen the `Titanic` dataset. It is a classic classification dataset, the model predicts if a passenger survived or not.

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
- `model.joblib` - saved best model
- `data/titanic.csv` - dataset (891 passengers)
- `Dockerfile`, `Dockerfile.streamlit`, `docker-compose.yml` - for docker

---
## Dataset and preprocessing
The dataset has 891 passengers, 342 of them survived (about 38%). I use only 6 features: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`. Columns like `Name`, `Ticket` and `Cabin` are dropped, they are text and Cabin is mostly empty anyway.

`Sex` is changed to numbers (male = 0, female = 1). `Age` has 177 missing values, I fill them with the median age. The median is taken from the train part only, so test data is not used for it.

---
## MLflow
`train.py` creates the experiment `titanic-rf` and trains Random Forest with 4 different hyperparameter sets. Every set is a separate run, so they can be compared in the MLflow UI.

For each run it logs:
- params: n_estimators, max_depth, random_state, features
- metrics: accuracy, f1, precision, recall
- artifacts: model.joblib, confusion matrix picture and the model in mlflow format

After that, the run with the best F1 is registered in the Model Registry as `titanic-survival-model`. Every time train.py runs, a new version is created (1, 2, 3...). The newest one gets the alias `production`, and the API loads the model by this alias.

My results:

| run | accuracy | f1 |
|---|---|---|
| rf_10_depth2 | 0.754 | 0.577 |
| rf_50_depth4 | 0.793 | 0.684 |
| rf_100_depth6 | 0.788 | 0.689 |
| rf_200_depthNone | 0.816 | 0.752 |

The first model is too simple (only depth 2), so it misses a lot of survivors. Deeper trees work better here. The best one is rf_200_depthNone, so it is the registered one.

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
- POST /predict - takes passenger info, returns `survived`/`died` and survival probability
- POST /reload - loads the newest production model after running train.py again

Example for /predict in swagger:

    {
      "pclass": 1,
      "sex": "female",
      "age": 29,
      "sibsp": 0,
      "parch": 0,
      "fare": 100
    }

Response: `{"prediction": "survived", "survival_probability": 0.99, "model_version": "1"}`
