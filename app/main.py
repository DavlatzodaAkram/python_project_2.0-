import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# --- загрузка модели один раз при старте сервиса ---
MODEL_PATH = "model.joblib"

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None

app = FastAPI(title="Bank Deposit Prediction API", version="1.0")


# ==========================================================================
# СХЕМА ВХОДНЫХ ДАННЫХ (Pydantic)
# ==========================================================================
class Features(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    balance: float
    housing: str
    loan: str
    contact: str
    day: int
    month: str
    duration: int
    campaign: int
    pdays: int
    previous: int
    poutcome: str

    # пример значений для страницы /docs (кнопка "Try it out" подставит их)
    model_config = {
        "json_schema_extra": {
            "examples": [{
                "age": 35,
                "job": "management",
                "marital": "married",
                "education": "tertiary",
                "default": "no",
                "balance": 1500.0,
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "day": 15,
                "month": "may",
                "duration": 250,
                "campaign": 2,
                "pdays": -1,
                "previous": 0,
                "poutcome": "unknown"
            }]
        }
    }


# ==========================================================================
# ЭНДПОИНТЫ
# ==========================================================================
@app.get("/health")
def health():
    """Проверка, что сервис жив (полезно для мониторинга)."""
    if model is None:
        return {"status": "warning", "message": "Модель model.joblib не найдена. Запустите python src/train.py"}
    return {"status": "ok"}


@app.post("/predict")
def predict(features: Features):
    """Принимает признаки одного клиента, возвращает предсказание."""
    if model is None:
        raise HTTPException(status_code=500, detail="Модель не загружена. Запустите python src/train.py")

    # Pydantic -> dict -> DataFrame (одна строка). Пайплайн сам всё обработает.
    X = pd.DataFrame([features.model_dump()])

    proba = float(model.predict_proba(X)[0, 1])
    prediction = int(proba >= 0.5)

    return {
        "prediction": prediction,
        "prediction_label": "yes" if prediction == 1 else "no",
        "probability": round(proba, 3),
    }
