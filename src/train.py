"""Навчання моделі регресії для оцінки вартості нерухомості.

Запуск:
    python -m src.train --model-type ridge --baseline
    python -m src.train --model-type random_forest
Доступні --model-type: ridge, random_forest, gradient_boosting.
"""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate_model
from src.features import build_preprocessor, load_config, load_xy, split_data

MODELS = {
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


def build_pipeline(cfg: dict, model_type: str, params: dict | None = None) -> Pipeline:
    if model_type not in MODELS:
        raise ValueError(f"Невідомий тип моделі: {model_type}. Доступні: {list(MODELS)}")
    params = dict(cfg["models"][model_type] if params is None else params)
    if model_type != "ridge":
        params.setdefault("random_state", cfg["random_state"])
    return Pipeline(
        [("preprocess", build_preprocessor(cfg)), ("model", MODELS[model_type](**params))]
    )


def train_model(cfg: dict, model_type: str, params: dict | None = None, df=None):
    """Навчає pipeline і повертає (pipeline, metrics)."""
    X, y = load_xy(cfg, df)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    pipe = build_pipeline(cfg, model_type, params)
    pipe.fit(X_train, y_train)
    return pipe, evaluate_model(pipe, cfg, df)


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="ridge", choices=list(MODELS))
    p.add_argument("--baseline", action="store_true",
                   help="зберегти як baseline (baseline_model.joblib + baseline_metrics.json)")
    a = p.parse_args()

    pipe, metrics = train_model(cfg, a.model_type)
    model_path = cfg["paths"]["baseline_model" if a.baseline else "model"]
    metrics_path = cfg["paths"]["baseline_metrics" if a.baseline else "metrics"]
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    result = {"model_type": a.model_type, "data_version": cfg["data_version"], **metrics}
    Path(metrics_path).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Навчено модель: {a.model_type} (дані {cfg['data_version']})")
    for k in ("rmse", "mae", "r2", "mape"):
        print(f"  {k}: {metrics[k]:.4f}")
    print(f"Модель: {model_path}\nМетрики: {metrics_path}")


if __name__ == "__main__":
    main()
