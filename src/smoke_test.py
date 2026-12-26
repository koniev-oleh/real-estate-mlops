"""End-to-end smoke test: один запуск перевіряє весь цикл проєкту в ізольованій тимчасовій папці.

Запуск:
    python -m src.smoke_test
    python -m src.smoke_test --keep      (не видаляти тимчасову папку, щоб переглянути результати)

Ваші дані, моделі, MLflow та журнали НЕ змінюються: усе виконується в копії проєкту.
Кроки: генерація даних -> валідація -> версія даних -> навчання -> quality gate ->
inference через API з логуванням -> drift-аналіз (drift немає) -> контроль: на зміненому ринку drift виявляється.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (назва кроку, аргументи після `python`, очікуваний код виходу)
STEPS = [
    ("Генерація даних", ["src/generate_data.py", "--scenario", "baseline", "--out", "data/raw/apartments.csv"], 0),
    ("Валідація даних", ["src/data_validation.py", "--data", "data/raw/apartments.csv"], 0),
    ("Версія даних v1", ["src/version_data.py", "--src", "data/raw/apartments.csv", "--version", "v1"], 0),
    ("Навчання моделі", ["-m", "src.train", "--model-type", "gradient_boosting", "--no-mlflow", "--save-latest"], 0),
    ("Quality gate", ["-m", "src.quality_gate"], 0),
    ("Inference через API + логування", ["-m", "src.simulate_traffic", "--scenario", "normal", "--n", "120",
                                         "--out", "logs/predictions_normal.jsonl"], 0),
    ("Drift-аналіз: drift немає", ["-m", "src.detect_drift", "--log", "logs/predictions_normal.jsonl",
                                   "--out-prefix", "reports/drift_report_normal", "--fail-on-drift"], 0),
    ("Контроль: змінений ринок", ["-m", "src.simulate_traffic", "--scenario", "drift", "--n", "150",
                                  "--out", "logs/predictions_drift.jsonl"], 0),
    ("Drift-аналіз: drift виявлено", ["-m", "src.detect_drift", "--log", "logs/predictions_drift.jsonl",
                                      "--fail-on-drift"], 1),
]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--keep", action="store_true", help="не видаляти тимчасову папку")
    a = p.parse_args()

    work = Path(tempfile.mkdtemp(prefix="re_mlops_smoke_"))
    for folder in ("src", "configs", "examples"):
        shutil.copytree(ROOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__"))
    env = {**os.environ, "CI": "1", "MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONIOENCODING": "utf-8"}

    print(f"Smoke test: робоча папка {work}\n")
    failed = []
    t0 = time.perf_counter()
    for i, (name, args, expected) in enumerate(STEPS, 1):
        t = time.perf_counter()
        res = subprocess.run([sys.executable, *args], cwd=work, env=env, capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
        ok = res.returncode == expected
        print(f"[{'OK  ' if ok else 'FAIL'}] {i}. {name} ({time.perf_counter() - t:.1f} c)")
        if not ok:
            failed.append(name)
            print(f"       очікувався код {expected}, отримано {res.returncode}")
            print("       " + "\n       ".join((res.stdout + res.stderr).strip().splitlines()[-8:]))
            break

    total = time.perf_counter() - t0
    if a.keep:
        print(f"Тимчасову папку збережено: {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    if failed:
        print(f"\nSMOKE TEST НЕ ПРОЙДЕНО на кроці: {failed[0]}")
        return 1
    print(f"\nSMOKE TEST ПРОЙДЕНО ({len(STEPS)} кроків, {total:.0f} c)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
