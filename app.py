from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("models/model.pkl")

NAME = "K. Jayanth"
ROLL_NO = "2022BCS0020"

@app.get("/")
def health():
    return {
        "message": "API is running",
        "name": NAME,
        "roll_no": ROLL_NO
    }

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    return {
        "prediction": int(prediction),
        "name": NAME,
        "roll_no": ROLL_NO
    }