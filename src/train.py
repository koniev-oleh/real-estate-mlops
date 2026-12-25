"""Навчання моделі регресії для оцінки вартості нерухомості + логування в MLflow.

Приклади:
    python -m src.train --model-type ridge --run-name ridge_baseline
    python -m src.train --model-type random_forest --params n_estimators=300 max_depth=20 --run-name rf_deep
    python -m src.train --model-type ridge --baseline --no-mlflow     (лише локальний baseline)
    python -m src.train --model-type gradient_boosting --no-mlflow --save-latest   (лише в CI)
Доступні --model-type: ridge, random_forest, gradient_boosting.
"""
import argparse
import json
import os
import time
from pathlib import Path

import joblib
import yaml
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


def parse_params(items: list[str] | None) -> dict:
    """['n_estimators=300', 'max_depth=20'] -> {'n_estimators': 300, 'max_depth': 20}"""
    params = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Параметр має вигляд ключ=значення, отримано: {item}")
        key, value = item.split("=", 1)
        value = value.strip()
        params[key.strip()] = None if value.lower() in ("none", "null") else yaml.safe_load(value)
    return params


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


def log_to_mlflow(cfg: dict, pipe, model_type: str, params: dict, metrics: dict,
                  run_name: str, train_seconds: float) -> str:
    """Логує параметри, метрики, звіт і модель; реєструє модель у Model Registry."""
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    ml = cfg["mlflow"]
    mlflow.set_tracking_uri(ml["tracking_uri"])
    mlflow.set_experiment(ml["experiment_name"])

    X, y = load_xy(cfg)
    X_train, _, _, _ = split_data(X, y, cfg)
    signature = infer_signature(X_train, pipe.predict(X_train))

    meta_path = Path(cfg["data_path"]).with_suffix(".meta.json")
    data_sha = (json.loads(meta_path.read_text(encoding="utf-8"))["sha256"]
                if meta_path.exists() else "unknown")

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "model_type": model_type,
            "data_version": cfg["data_version"],
            "test_size": cfg["test_size"],
            "random_state": cfg["random_state"],
            **{f"hp_{k}": v for k, v in params.items()},
        })
        mlflow.set_tag("data_sha256", data_sha)
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "n_test"})
        mlflow.log_metric("train_seconds", round(train_seconds, 3))

        report = {"run_name": run_name, "model_type": model_type, "params": params, **metrics}
        report_path = Path("reports") / f"metrics_{run_name}.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(report_path))

        mlflow.sklearn.log_model(
            pipe, name="model", signature=signature,
            registered_model_name=ml["registered_model"],
            serialization_format="cloudpickle",  # модель наша, довіряємо; skops відхиляє дерева
        )
        return run.info.run_id


def save_local(pipe, result: dict, model_path: str, metrics_path: str) -> None:
    """Зберігає модель (joblib) і метрики (json) локально, без MLflow."""
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    Path(metrics_path).write_text(json.dumps(result, indent=2), encoding="utf-8")


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default="ridge", choices=list(MODELS))
    p.add_argument("--params", nargs="*", default=[], metavar="KEY=VALUE",
                   help="перевизначення гіперпараметрів, наприклад max_depth=20")
    p.add_argument("--run-name", default=None)
    p.add_argument("--baseline", action="store_true",
                   help="зберегти локально baseline_model.joblib + baseline_metrics.json")
    p.add_argument("--no-mlflow", action="store_true", help="не логувати в MLflow")
    p.add_argument("--save-latest", action="store_true",
                   help="ТІЛЬКИ ДЛЯ CI: зберегти як models/latest_model.joblib + reports/metrics.json")
    a = p.parse_args()

    params = {**cfg["models"][a.model_type], **parse_params(a.params)}
    run_name = a.run_name or f"{a.model_type}_{cfg['data_version']}"

    t0 = time.perf_counter()
    pipe, metrics = train_model(cfg, a.model_type, params)
    train_seconds = time.perf_counter() - t0

    print(f"Навчено модель: {a.model_type} (дані {cfg['data_version']}), run: {run_name}")
    print(f"  параметри: {params}")
    for k in ("rmse", "mae", "r2", "mape"):
        print(f"  {k}: {metrics[k]:.4f}")

    if a.baseline:
        save_local(pipe, {"model_type": a.model_type, "data_version": cfg["data_version"], **metrics},
                   cfg["paths"]["baseline_model"], cfg["paths"]["baseline_metrics"])
        print(f"Baseline збережено: {cfg['paths']['baseline_model']}")

    if a.save_latest:
        if not os.getenv("CI"):
            raise SystemExit("--save-latest дозволено лише в CI (змінна CI). Локально модель "
                             "обирає `python -m src.select_model`, щоб не перезаписати champion.")
        save_local(pipe, {"registered_model": cfg["mlflow"]["registered_model"],
                          "model_version": "ci-smoke", "model_type": a.model_type,
                          "run_name": run_name, "data_version": cfg["data_version"], **metrics},
                   cfg["paths"]["model"], cfg["paths"]["metrics"])
        print(f"CI-модель збережено: {cfg['paths']['model']}")

    if not a.no_mlflow:
        run_id = log_to_mlflow(cfg, pipe, a.model_type, params, metrics, run_name, train_seconds)
        print(f"MLflow run_id: {run_id}")


if __name__ == "__main__":
    main()
