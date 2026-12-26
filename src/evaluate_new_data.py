"""Перевірка якості моделі на НОВИХ даних з відомими цінами (коли з'являються мітки).

Drift вхідних ознак не бачить зміни самих цін (concept drift): це видно лише коли відомі реальні ціни.

Запуск:
    python -m src.evaluate_new_data --data data/raw/apartments_drift.csv
Код виходу 1, якщо quality gate не пройдено (потрібне перенавчання).
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.evaluate import compute_metrics
from src.features import feature_columns, load_config
from src.quality_gate import check_gate


def main() -> int:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default=cfg["paths"]["model"])
    p.add_argument("--out", default="reports/performance_check.json")
    a = p.parse_args()

    df = pd.read_csv(a.data)
    model = joblib.load(a.model)
    pred = model.predict(df[feature_columns(cfg)])
    metrics = compute_metrics(df[cfg["target"]], pred)
    bias = float((pd.Series(pred) / df[cfg["target"]].reset_index(drop=True)).mean() - 1)
    passed, results = check_gate(metrics, cfg["quality_gate"])

    print(f"Якість моделі на нових даних: {a.data} ({len(df)} рядків)")
    for r in results:
        print(f"  [{'OK  ' if r['ok'] else 'FAIL'}] {r['metric']}: {r['value']:.4f} (вимога {r['rule']})")
    print(f"  Середнє зміщення прогнозу: {bias * 100:+.1f}% (від'ємне - модель занижує ціни)")
    print("РЕЗУЛЬТАТ: якість у нормі" if passed else "РЕЗУЛЬТАТ: ЯКІСТЬ ВПАЛА -> потрібне перенавчання")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"data": a.data, "n": len(df), "metrics": metrics, "bias": bias, "gate_passed": passed,
         "checks": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
