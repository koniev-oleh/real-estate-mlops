"""Імітація запитів до API: заповнює журнал прогнозів для моніторингу.

За замовчуванням запити йдуть у API "в пам'яті" (сервер запускати не треба), але з тим самим
кодом валідації, моделі та логування. Журнал перезаписується.

Запуск:
    python -m src.simulate_traffic --scenario normal --n 200 --out logs/predictions_normal.jsonl
    python -m src.simulate_traffic --scenario drift  --n 300 --out logs/predictions_drift.jsonl
    python -m src.simulate_traffic --scenario normal --n 50 --url http://127.0.0.1:8000   (живий сервер)
"""
import argparse
import json
import os
from pathlib import Path

from src.generate_data import generate

FEATURES = ["city", "district", "area_m2", "rooms", "floor", "total_floors", "year_built",
            "distance_to_center_km", "condition", "building_type"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=["normal", "drift"], default="normal")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default="logs/predictions.jsonl")
    p.add_argument("--url", default=None, help="адреса живого API; тоді журнал пише сервер")
    a = p.parse_args()

    scenario = "baseline" if a.scenario == "normal" else "drift"
    seed = a.seed if a.seed is not None else (123 if a.scenario == "normal" else 7)
    df = generate(a.n, seed=seed, scenario=scenario)
    rows = json.loads(df[FEATURES].to_json(orient="records"))

    ok = failed = 0
    if a.url:
        import httpx
        with httpx.Client(base_url=a.url, timeout=10) as client:
            for row in rows:
                r = client.post("/predict", json=row)
                ok, failed = (ok + 1, failed) if r.status_code == 200 else (ok, failed + 1)
        print(f"Надіслано на {a.url}: успішно {ok}, помилок {failed}. Журнал веде сервер.")
        return

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("", encoding="utf-8")
    os.environ["PREDICTION_LOG"] = a.out
    from fastapi.testclient import TestClient
    from src.api import app
    with TestClient(app) as client:
        for row in rows:
            r = client.post("/predict", json=row)
            ok, failed = (ok + 1, failed) if r.status_code == 200 else (ok, failed + 1)
    print(f"Сценарій {a.scenario}: надіслано {len(rows)} запитів, успішно {ok}, помилок {failed}")
    print(f"Журнал прогнозів: {a.out}")


if __name__ == "__main__":
    main()
