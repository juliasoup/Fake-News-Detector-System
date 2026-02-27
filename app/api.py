from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load("models/model.pkl")

class news(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"message": "Fake news detector API loading"}

@app.post("/predict")
def predict(news:news):
    prediction = model.predict([news.text])[0]
    probabilities = model.predict_proba([news.text])[0]

    return {
        "prediction": "Real" if prediction == 1 else "Fake",
        "prob_fake": round(float(probabilities[0]), 3),
        "prob_real": round(float(probabilities[1]), 3)
    }