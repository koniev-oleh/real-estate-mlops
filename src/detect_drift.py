"""Виявлення drift вхідних даних: порівняння журналу прогнозів з навчальними даними.

Запуск:
    python -m src.detect_drift --log logs/predictions_normal.jsonl
    python -m src.detect_drift --log logs/predictions_drift.jsonl --out-prefix reports/drift_report
Показники для кожної ознаки:
  * числові: відносна зміна середнього та PSI;
  * категоріальні: PSI за частками категорій.
PSI (Population Stability Index): < 0.1 - стабільно, 0.1-0.2 - помірний зсув, > 0.2 - суттєвий.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import load_config

EPS = 1e-4


def _psi_from_props(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(ref, EPS, None)
    cur = np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0] / len(ref)
    c = np.histogram(cur, bins=edges)[0] / len(cur)
    return _psi_from_props(r, c)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.astype(str)) | set(cur.astype(str)))
    r = ref.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi_from_props(r, c)


def read_log(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Повертає (ознаки, прогнозована ціна) з JSONL-журналу API."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    inputs = pd.DataFrame([r["input"] for r in rows])
    preds = pd.Series([r["predicted_price_usd"] for r in rows], name="predicted_price_usd")
    return inputs, preds


def compare(ref: pd.DataFrame, cur: pd.DataFrame, cfg: dict) -> dict:
    mon = cfg["monitoring"]
    features = []
    for col in cfg["features"]["numeric"]:
        ref_mean, cur_mean = float(ref[col].mean()), float(cur[col].mean())
        rel = abs(cur_mean - ref_mean) / abs(ref_mean) if ref_mean else 0.0
        psi = psi_numeric(ref[col], cur[col])
        features.append({"feature": col, "type": "numeric", "ref_mean": ref_mean, "cur_mean": cur_mean,
                         "mean_rel_change": rel, "psi": psi,
                         "drift": bool(rel > mon["mean_rel_change_max"] or psi > mon["psi_max"])})
    for col in cfg["features"]["categorical"]:
        psi = psi_categorical(ref[col], cur[col])
        features.append({"feature": col, "type": "categorical", "psi": psi,
                         "drift": bool(psi > mon["psi_max"])})
    drifted = [f["feature"] for f in features if f["drift"]]
    return {
        "n_reference": int(len(ref)), "n_current": int(len(cur)),
        "features": features, "drifted_features": drifted,
        "retraining_recommended": len(drifted) >= mon["min_drifted_features"],
    }


def write_reports(result: dict, log_path: str, prefix: str) -> None:
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    Path(prefix + ".json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Drift-звіт", "",
        f"Журнал: `{log_path}`. Записів: {result['n_current']}, еталон: {result['n_reference']} рядків (дані навчання).", "",
        "| Ознака | Тип | Середнє (еталон) | Середнє (зараз) | Зміна середнього | PSI | Drift |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for f in result["features"]:
        if f["type"] == "numeric":
            lines.append(f"| {f['feature']} | числова | {f['ref_mean']:.2f} | {f['cur_mean']:.2f} | "
                         f"{f['mean_rel_change'] * 100:.1f}% | {f['psi']:.3f} | {'ТАК' if f['drift'] else 'ні'} |")
        else:
            lines.append(f"| {f['feature']} | категоріальна | - | - | - | {f['psi']:.3f} | {'ТАК' if f['drift'] else 'ні'} |")
    lines += ["", f"**Ознаки з drift:** {', '.join(result['drifted_features']) or 'немає'}", "",
              f"**Перенавчання рекомендовано:** {'так' if result['retraining_recommended'] else 'ні'}"]
    Path(prefix + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cfg = load_config()
    mon = cfg["monitoring"]
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=mon["prediction_log"])
    p.add_argument("--reference", default=mon["reference_data"])
    p.add_argument("--out-prefix", default="reports/drift_report")
    p.add_argument("--fail-on-drift", action="store_true", help="код виходу 1, якщо рекомендовано перенавчання")
    a = p.parse_args()

    ref = pd.read_csv(a.reference)
    cur, preds = read_log(a.log)
    if len(cur) < mon["min_samples"]:
        print(f"Замало даних для висновку: {len(cur)} записів (потрібно >= {mon['min_samples']}).")
        return 0

    result = compare(ref, cur, cfg)
    result["prediction_mean"] = float(preds.mean())
    write_reports(result, a.log, a.out_prefix)

    print(f"Drift-аналіз: журнал {a.log}, записів {len(cur)}")
    for f in result["features"]:
        extra = f" зміна середнього {f['mean_rel_change'] * 100:5.1f}%" if f["type"] == "numeric" else ""
        print(f"  {'DRIFT' if f['drift'] else 'ok   '} {f['feature']:<24} PSI {f['psi']:.3f}{extra}")
    if result["retraining_recommended"]:
        print(f"РЕЗУЛЬТАТ: DRIFT ВИЯВЛЕНО ({len(result['drifted_features'])} ознак) -> рекомендовано перенавчання")
    else:
        print("РЕЗУЛЬТАТ: суттєвого drift немає")
    print(f"Звіт: {a.out_prefix}.md, {a.out_prefix}.json")
    return 1 if (a.fail_on_drift and result["retraining_recommended"]) else 0


if __name__ == "__main__":
    sys.exit(main())
