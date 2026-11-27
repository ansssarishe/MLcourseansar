# ML Practice done with FastAPI, Docker, MLflow and Streamlit

Predicts if a Titanic passenger survived or not.

train.py trains 4 random forests, logs params, metrics and models to MLflow and registers the best one as `titanic-survival-model`.

| run | accuracy | f1 |
|---|---|---|
| rf_10_depth2 | 0.754 | 0.577 |
| rf_50_depth4 | 0.793 | 0.684 |
| rf_100_depth6 | 0.788 | 0.689 |
| rf_200_depthNone | 0.816 | 0.752 |

## Setup
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Run everything at once
    python run.py

Ctrl+C stops everything.

## Run locally
Or each in its own terminal:

    mlflow server --host 127.0.0.1 --port 5050 --backend-store-uri sqlite:///mlflow_data/mlflow.db --artifacts-destination mlflow_data/artifacts
    python train.py
    uvicorn main:app --reload
    streamlit run app.py

- MLflow: http://127.0.0.1:5050
- API: http://localhost:8000/docs
- Streamlit: http://localhost:8501

## Run with Docker
    docker build -t ml-fastapi .
    docker run -p 8000:8000 ml-fastapi

Or everything together: `docker compose up --build`

## Endpoints
- GET / returns a message confirming the API is running
- GET /model-info shows which model version is loaded
- POST /predict takes passenger info and returns survived or died
- POST /reload loads the newest model from MLflow
