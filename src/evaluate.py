"""Оцінювання моделі на тестовій вибірці.

Запуск:
    python -m src.evaluate
    python -m src.evaluate --model models/baseline_model.joblib --out reports/baseline_metrics.json
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import load_config, load_xy, split_data


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true))),
    }


def evaluate_model(model, cfg: dict, df=None) -> dict:
    X, y = load_xy(cfg, df)
    _, X_test, _, y_test = split_data(X, y, cfg)
    metrics = compute_metrics(y_test, model.predict(X_test))
    metrics["n_test"] = int(len(y_test))
    return metrics


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=cfg["paths"]["model"])
    p.add_argument("--out", default=cfg["paths"]["metrics"])
    a = p.parse_args()

    model = joblib.load(a.model)
    metrics = evaluate_model(model, cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Модель: {a.model}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Метрики збережено: {a.out}")


if __name__ == "__main__":
    main()
