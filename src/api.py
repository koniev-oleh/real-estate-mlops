"""REST API для оцінки вартості квартири (FastAPI).

Запуск локально:
    uvicorn src.api:app --reload
Документація (Swagger): http://127.0.0.1:8000/docs

Змінні середовища (необов'язково):
    MODEL_PATH   шлях до моделі   (за замовчуванням models/latest_model.joblib)
    METRICS_PATH шлях до метрик   (за замовчуванням reports/metrics.json)
    PREDICTION_LOG журнал прогнозів (за замовчуванням logs/predictions.jsonl)
"""
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

CITY_DISTRICTS = {
    "Kyiv": ["Pechersk", "Podil", "Obolon", "Darnytsia", "Troieshchyna"],
    "Lviv": ["Halytskyi", "Lychakivskyi", "Shevchenkivskyi", "Frankivskyi", "Sykhivskyi"],
}
FEATURES = ["area_m2", "rooms", "floor", "total_floors", "year_built",
            "distance_to_center_km", "city", "district", "condition", "building_type"]


class ApartmentRequest(BaseModel):
    """Вхідний контракт: характеристики квартири."""
    city: Literal["Kyiv", "Lviv"]
    district: str
    area_m2: float = Field(ge=10, le=300, description="площа, м2")
    rooms: int = Field(ge=1, le=8)
    floor: int = Field(ge=1, le=40)
    total_floors: int = Field(ge=1, le=40)
    year_built: int = Field(ge=1900, le=2026)
    distance_to_center_km: float = Field(ge=0, le=50)
    condition: Literal["none", "cosmetic", "euro"]
    building_type: Literal["panel", "brick", "monolith"]

    @model_validator(mode="after")
    def check_consistency(self):
        if self.floor > self.total_floors:
            raise ValueError("floor не може бути більшим за total_floors")
        if self.district not in CITY_DISTRICTS[self.city]:
            raise ValueError(
                f"район '{self.district}' не належить місту {self.city}; "
                f"допустимі: {CITY_DISTRICTS[self.city]}")
        return self


class PredictionResponse(BaseModel):
    """Вихідний контракт: прогноз ціни та метадані моделі."""
    predicted_price_usd: float
    price_per_m2_usd: float
    estimated_range_usd: list[float]
    model_name: str
    model_version: str


def _load_state() -> dict:
    model_path = Path(os.getenv("MODEL_PATH", "models/latest_model.joblib"))
    metrics_path = Path(os.getenv("METRICS_PATH", "reports/metrics.json"))
    state = {"model": None, "metrics": {}}
    if model_path.exists():
        state["model"] = joblib.load(model_path)
    if metrics_path.exists():
        state["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
    return state


def _log_prediction(record: dict) -> None:
    """Дописує прогноз у JSONL-журнал для моніторингу. Помилка запису не ламає API."""
    path = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ctx = _load_state()
    yield


app = FastAPI(title="Real Estate Price Estimation API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    ctx = app.state.ctx
    return {"status": "ok", "model_loaded": ctx["model"] is not None}


@app.get("/model-info")
def model_info():
    m = app.state.ctx["metrics"]
    if not m:
        raise HTTPException(status_code=503, detail="Метадані моделі недоступні")
    return {k: m.get(k) for k in ("registered_model", "model_version", "model_type",
                                  "run_name", "data_version", "rmse", "mae", "r2", "mape")}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: ApartmentRequest):
    ctx = app.state.ctx
    if ctx["model"] is None:
        raise HTTPException(status_code=503, detail="Модель не завантажено")
    X = pd.DataFrame([req.model_dump()])[FEATURES]
    price = float(ctx["model"].predict(X)[0])
    price = max(price, 0.0)
    mape = float(ctx["metrics"].get("mape", 0.1))
    m = ctx["metrics"]
    _log_prediction({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": str(m.get("model_version", "unknown")),
        "input": req.model_dump(),
        "predicted_price_usd": round(price, 0),
    })
    return PredictionResponse(
        predicted_price_usd=round(price, 0),
        price_per_m2_usd=round(price / req.area_m2, 0),
        estimated_range_usd=[round(price * (1 - mape), 0), round(price * (1 + mape), 0)],
        model_name=str(m.get("registered_model", "unknown")),
        model_version=str(m.get("model_version", "unknown")),
    )
