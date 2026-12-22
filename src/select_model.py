"""Вибір найкращої моделі за запусками MLflow.

Запуск:
    python -m src.select_model
Що робить:
  1. бере всі запуски експерименту, сортує за primary_metric (rmse, менше - краще);
  2. ставить alias 'champion' на версію найкращої моделі в Model Registry;
  3. зберігає її як models/latest_model.joblib та reports/metrics.json;
  4. пише reports/experiments.csv і reports/model_selection.md.
"""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.features import load_config


def main() -> None:
    cfg = load_config()
    ml = cfg["mlflow"]
    metric = ml["primary_metric"]
    mlflow.set_tracking_uri(ml["tracking_uri"])
    client = MlflowClient()

    exp = client.get_experiment_by_name(ml["experiment_name"])
    if exp is None:
        raise SystemExit("Експеримент не знайдено. Спочатку запустіть src.train.")

    runs = mlflow.search_runs([exp.experiment_id], order_by=[f"metrics.{metric} ASC"])
    if runs.empty:
        raise SystemExit("Немає запусків для вибору.")

    # таблиця експериментів
    cols = {
        "tags.mlflow.runName": "run_name", "params.model_type": "model_type",
        "metrics.rmse": "rmse", "metrics.mae": "mae", "metrics.r2": "r2",
        "metrics.mape": "mape", "metrics.train_seconds": "train_seconds",
    }
    table = runs[list(cols)].rename(columns=cols).round(4)
    Path("reports").mkdir(exist_ok=True)
    table.to_csv("reports/experiments.csv", index=False)

    best = runs.iloc[0]
    run_id = best["run_id"]
    versions = [v for v in client.search_model_versions(f"name='{ml['registered_model']}'")
                if v.run_id == run_id]
    if not versions:
        raise SystemExit("Для найкращого запуску немає версії в Model Registry.")
    version = max(int(v.version) for v in versions)
    client.set_registered_model_alias(ml["registered_model"], "champion", str(version))

    model = mlflow.sklearn.load_model(f"models:/{ml['registered_model']}@champion")
    Path(cfg["paths"]["model"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cfg["paths"]["model"])

    metrics = {
        "run_name": best["tags.mlflow.runName"], "run_id": run_id,
        "model_type": best["params.model_type"],
        "registered_model": ml["registered_model"], "model_version": version,
        "data_version": best["params.data_version"],
        **{k: float(best[f"metrics.{k}"]) for k in ("rmse", "mae", "r2", "mape")},
    }
    Path(cfg["paths"]["metrics"]).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md = [
        "# Вибір моделі", "",
        f"Основна метрика: **{metric}** (менше - краще). "
        "Додатково враховано mae, mape та r2.", "",
        "| run | модель | RMSE | MAE | R2 | MAPE | час, c |", "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in table.iterrows():
        md.append(f"| {r['run_name']} | {r['model_type']} | {r['rmse']:.0f} | {r['mae']:.0f} | "
                  f"{r['r2']:.4f} | {r['mape']:.4f} | {r['train_seconds']:.1f} |")
    md += ["", f"**Обрано:** `{metrics['run_name']}` ({metrics['model_type']}), "
           f"{ml['registered_model']} версія {version}, alias `champion`.",
           f"Дані: {metrics['data_version']}. Модель збережено: {cfg['paths']['model']}."]
    Path("reports/model_selection.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(table.to_string(index=False))
    print(f"\nОбрано: {metrics['run_name']} -> {ml['registered_model']} v{version} (alias champion)")
    print(f"Збережено: {cfg['paths']['model']}, {cfg['paths']['metrics']}, "
          "reports/experiments.csv, reports/model_selection.md")


if __name__ == "__main__":
    main()
