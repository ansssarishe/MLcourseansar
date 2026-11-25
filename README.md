# ML Practice done with FastAPI and Docker

## Train
    python train.py

## Run locally
    uvicorn main:app --reload

## Run with Docker
    docker build -t ml-fastapi .
    docker run -p 8000:8000 ml-fastapi

Then open http://localhost:8000/docs

## Endpoints
- GET / returns a message confirming the API is running
- POST /predict takes the 4 iris measurements and returns the predicted species