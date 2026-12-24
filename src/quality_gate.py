"""Quality gate: перевірка метрик моделі проти порогів з configs/training.yaml.

Запуск:
    python -m src.quality_gate                                   (reports/metrics.json)
    python -m src.quality_gate --metrics reports/baseline_metrics.json
Код виходу 0 - gate пройдено, 1 - не пройдено (використовується в CI).
"""
import argparse
import json
import sys
from pathlib import Path

from src.features import load_config


def check_gate(metrics: dict, gate: dict) -> tuple[bool, list[dict]]:
    """Повертає (passed, results). Кожен результат: name, value, threshold, ok."""
    rules = [
        ("r2", ">=", gate["r2_min"], metrics["r2"] >= gate["r2_min"]),
        ("mape", "<=", gate["mape_max"], metrics["mape"] <= gate["mape_max"]),
        ("rmse", "<=", gate["rmse_max"], metrics["rmse"] <= gate["rmse_max"]),
    ]
    results = [
        {"metric": n, "value": metrics[n], "rule": f"{op} {thr}", "ok": bool(ok)}
        for n, op, thr, ok in rules
    ]
    return all(r["ok"] for r in results), results


def main() -> int:
    cfg = load_config()
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", default=cfg["paths"]["metrics"])
    p.add_argument("--out", default="reports/quality_gate.json")
    a = p.parse_args()

    metrics = json.loads(Path(a.metrics).read_text(encoding="utf-8"))
    passed, results = check_gate(metrics, cfg["quality_gate"])

    print(f"Quality gate для {a.metrics}")
    for r in results:
        mark = "OK  " if r["ok"] else "FAIL"
        print(f"  [{mark}] {r['metric']}: {r['value']:.4f} (вимога {r['rule']})")
    print("РЕЗУЛЬТАТ: GATE ПРОЙДЕНО" if passed else "РЕЗУЛЬТАТ: GATE НЕ ПРОЙДЕНО")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"metrics_file": a.metrics, "passed": passed, "checks": results},
        indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
