"""Валідація датасету за схемою configs/data_schema.yaml.

Запуск:
    python src/data_validation.py --data data/raw/apartments.csv
Код виходу 0 - дані валідні, 1 - є помилки (використовується в CI).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml


def load_schema(path: str = "configs/data_schema.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate(df: pd.DataFrame, schema: dict) -> list[str]:
    errors: list[str] = []
    cols = schema["columns"]

    missing = [c for c in cols if c not in df.columns]
    if missing:
        return [f"Відсутні колонки: {missing}"]

    for name, rule in cols.items():
        s = df[name]
        nulls = int(s.isna().sum())
        if nulls:
            errors.append(f"{name}: {nulls} пропущених значень")
            continue
        t = rule["type"]
        if t in ("int", "float"):
            if not pd.api.types.is_numeric_dtype(s):
                errors.append(f"{name}: очікується числовий тип, є {s.dtype}")
                continue
            if t == "int" and not (s == s.round()).all():
                errors.append(f"{name}: очікуються цілі числа")
            if "min" in rule and (s < rule["min"]).any():
                errors.append(f"{name}: {int((s < rule['min']).sum())} значень < {rule['min']}")
            if "max" in rule and (s > rule["max"]).any():
                errors.append(f"{name}: {int((s > rule['max']).sum())} значень > {rule['max']}")
        elif t == "category":
            bad = sorted(set(s.astype(str)) - set(rule["allowed"]))
            if bad:
                errors.append(f"{name}: недопустимі значення {bad}")

    # міжколонкові перевірки
    if (df["floor"] > df["total_floors"]).any():
        errors.append(f"floor > total_floors у {int((df['floor'] > df['total_floors']).sum())} рядках")
    if df.duplicated().sum() > 0:
        errors.append(f"знайдено {int(df.duplicated().sum())} повних дублікатів")
    return errors


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/raw/apartments.csv")
    p.add_argument("--schema", default="configs/data_schema.yaml")
    p.add_argument("--report", default="reports/data_validation_report.json")
    a = p.parse_args()

    df = pd.read_csv(a.data)
    errors = validate(df, load_schema(a.schema))
    report = {"file": a.data, "rows": len(df), "columns": len(df.columns),
              "status": "failed" if errors else "passed", "errors": errors}
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if errors:
        print(f"ВАЛІДАЦІЯ НЕ ПРОЙДЕНА ({len(errors)} помилок):")
        for e in errors:
            print(" -", e)
        return 1
    print(f"Валідація пройдена: {len(df)} рядків, {len(df.columns)} колонок")
    return 0


if __name__ == "__main__":
    sys.exit(main())
