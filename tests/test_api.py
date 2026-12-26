import json

import joblib
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.features import load_config
from src.generate_data import generate
from src.train import train_model

VALID = {
    "city": "Kyiv", "district": "Podil", "area_m2": 55, "rooms": 2, "floor": 5,
    "total_floors": 9, "year_built": 2005, "distance_to_center_km": 3.5,
    "condition": "euro", "building_type": "brick",
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """API з маленькою моделлю, навченою на згенерованих даних (не залежить від артефактів репозиторію)."""
    tmp = tmp_path_factory.mktemp("api")
    cfg = load_config()
    df = generate(800, seed=5, scenario="baseline")
    pipe, metrics = train_model(cfg, "ridge", {"alpha": 1.0}, df=df)
    joblib.dump(pipe, tmp / "model.joblib")
    (tmp / "metrics.json").write_text(json.dumps(
        {"registered_model": "TestModel", "model_version": 1, **metrics}), encoding="utf-8")
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_PATH", str(tmp / "model.joblib"))
    mp.setenv("METRICS_PATH", str(tmp / "metrics.json"))
    mp.setenv("PREDICTION_LOG", str(tmp / "predictions.jsonl"))
    with TestClient(app) as c:
        c.log_path = tmp / "predictions.jsonl"
        yield c
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200 and r.json()["registered_model"] == "TestModel"


def test_predict_valid(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_price_usd"] > 0
    low, high = body["estimated_range_usd"]
    assert low < body["predicted_price_usd"] < high


def test_bigger_apartment_costs_more(client):
    small = client.post("/predict", json=VALID).json()["predicted_price_usd"]
    big = client.post("/predict", json={**VALID, "area_m2": 110}).json()["predicted_price_usd"]
    assert big > small


@pytest.mark.parametrize("patch", [
    {"city": "Paris"},
    {"area_m2": -5},
    {"area_m2": 5000},
    {"floor": 12},                       # вище за total_floors (9)
    {"district": "Halytskyi"},           # район Львова для Києва
    {"condition": "luxury"},
    {"rooms": "many"},
])
def test_invalid_input_returns_422(client, patch):
    assert client.post("/predict", json={**VALID, **patch}).status_code == 422


def test_missing_field_returns_422(client):
    body = {k: v for k, v in VALID.items() if k != "area_m2"}
    assert client.post("/predict", json=body).status_code == 422


def test_no_model_returns_503(client, monkeypatch, tmp_path):
    saved = app.state.ctx          # стан застосунку глобальний: відновлюємо після тесту
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    monkeypatch.setenv("METRICS_PATH", str(tmp_path / "missing.json"))
    try:
        with TestClient(app) as c:
            assert c.get("/health").json()["model_loaded"] is False
            assert c.post("/predict", json=VALID).status_code == 503
    finally:
        app.state.ctx = saved


def test_prediction_is_logged(client):
    before = len(client.log_path.read_text(encoding="utf-8").splitlines()) if client.log_path.exists() else 0
    assert client.post("/predict", json=VALID).status_code == 200
    lines = client.log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    assert rec["input"]["city"] == "Kyiv" and rec["predicted_price_usd"] > 0
    assert "timestamp" in rec and "model_version" in rec
