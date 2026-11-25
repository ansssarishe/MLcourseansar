from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model.joblib")          
CLASSES = ["setosa", "versicolor", "virginica"]

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def root():
    return {"message": "ML API is running"}

@app.post("/predict")
def predict(f: IrisFeatures):
    x = [[f.sepal_length, f.sepal_width, f.petal_length, f.petal_width]]
    pred = model.predict(x)[0]
    return {"prediction": CLASSES[int(pred)]}