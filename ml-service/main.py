from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "model" / "task1_rbf_svm.joblib"

app = FastAPI(title="Digit Recognizer ML Service")
model = joblib.load(MODEL_PATH)


class PredictRequest(BaseModel):
    pixels: list[float] = Field(min_length=784, max_length=784, examples=[[0] * 784])


class PredictResponse(BaseModel):
    digit: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    x = np.array(request.pixels, dtype=np.float32).reshape(1, -1) / 255.0
    digit = model.predict(x)[0]
    return PredictResponse(digit=int(digit))