# Real Estate Price Estimation: MLOps-система оцінки вартості нерухомості

![MLOps CI](https://github.com/koniev-oleh/real-estate-mlops/actions/workflows/mlops-ci.yml/badge.svg)

Курсова робота з дисципліни «Проєктування інформаційних ресурсів» (варіант 11, тип задачі: регресія).
Система прогнозує ціну квартири (USD) за її характеристиками й охоплює життєвий цикл моделі:
дані, валідація, навчання, відстеження експериментів, вибір моделі, quality gate, model card.

## Структура репозиторію
```
configs/    data_schema.yaml (схема даних), training.yaml (параметри навчання, quality gate)
data/       raw/ (згенеровані дані), processed/ (версії даних), README.md (опис датасету)
src/        generate_data, data_validation, version_data, features, train, evaluate,
            select_model, quality_gate, make_model_card, api, export_requirements,
            simulate_traffic, detect_drift, evaluate_new_data, smoke_test
tests/      тести валідації, навчання, quality gate, API, drift
reports/    метрики, experiments.csv, model_selection.md, model_card.md, drift-звіти,
            retraining_policy.md, cicd_notes.md
models/     latest_model.joblib (не зберігається в Git)
examples/   приклади запитів до API
Dockerfile  образ inference-сервісу
.github/    workflow CI (mlops-ci.yml)
```

## Швидкий старт (Windows, PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Перевірка проєкту одним запуском (smoke test)
```powershell
python -m src.smoke_test
```
За ~15 секунд в ізольованій тимчасовій папці виконує весь цикл: генерація й валідація даних, версія даних,
навчання, quality gate, inference через API з логуванням, drift-аналіз (на звичайному трафіку drift немає,
на зміненому ринку виявляється). Ваші дані, моделі та журнали не змінюються. Результат: `SMOKE TEST ПРОЙДЕНО`.

## 1. Дані
```powershell
python src/generate_data.py --scenario baseline --out data/raw/apartments.csv
python src/data_validation.py --data data/raw/apartments.csv
python src/version_data.py --src data/raw/apartments.csv --version v1
```
Опис датасету, target та сценарію drift: `data/README.md`. Схема: `configs/data_schema.yaml`.
Звіт валідації: `reports/data_validation_report.json`.

## 2. Навчання та експерименти (MLflow)
Параметри за замовчуванням: `configs/training.yaml`. Кожен запуск логується в MLflow (`mlflow.db`, `mlruns/`)
і реєструє модель `RealEstatePriceRegressor`.
```powershell
python -m src.train --model-type ridge --run-name ridge_baseline
python -m src.train --model-type ridge --params alpha=10 --run-name ridge_alpha10
python -m src.train --model-type random_forest --run-name rf_200_depth12
python -m src.train --model-type random_forest --params n_estimators=300 max_depth=20 min_samples_leaf=3 --run-name rf_300_depth20
python -m src.train --model-type gradient_boosting --run-name gb_300_lr005
python -m src.train --model-type gradient_boosting --params n_estimators=500 learning_rate=0.05 max_depth=4 --run-name gb_500_depth4
```
Перегляд результатів (окремий термінал):
```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```
Адреса: http://127.0.0.1:5000

## 3. Вибір моделі
```powershell
python -m src.select_model
```
Обирає запуск з найменшим RMSE, ставить alias `champion` у Model Registry,
зберігає `models/latest_model.joblib`, `reports/metrics.json`, `reports/experiments.csv`, `reports/model_selection.md`.

## 4. Quality gate і model card
```powershell
python -m src.quality_gate                       # перевірка reports/metrics.json
python -m src.quality_gate --metrics reports/baseline_metrics.json   # baseline не проходить gate
python -m src.make_model_card                    # reports/model_card.md
```
Пороги gate (`configs/training.yaml`): R2 >= 0.93, MAPE <= 0.10, RMSE <= 15000 USD.
Код виходу 1 означає, що модель не можна просувати далі.

## 5. API (FastAPI)
```powershell
uvicorn src.api:app --reload
```
Swagger: http://127.0.0.1:8000/docs. Ендпоінти: `GET /health`, `GET /model-info`, `POST /predict`.

Приклад запиту (`examples/predict_request.json`) і відповіді:
```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@examples/predict_request.json"
```
```json
{"predicted_price_usd":173687.0,"price_per_m2_usd":3158.0,"estimated_range_usd":[160173.0,187201.0],
 "model_name":"RealEstatePriceRegressor","model_version":"6"}
```
Некоректні дані (невідоме місто, від'ємна площа, поверх більший за поверховість, район не з того міста)
повертають код 422 з описом помилки; без завантаженої моделі `/predict` повертає 503.

## 6. Docker
```powershell
python -m src.export_requirements     # requirements-api.txt з версіями середовища навчання
docker build -t real-estate-api .
docker run --rm -p 8000:8000 real-estate-api
```
Перед збіркою мають існувати `models/latest_model.joblib` та `reports/metrics.json` (крок 3).

## 7. CI/CD (GitHub Actions)
Workflow `.github/workflows/mlops-ci.yml` запускається при push і pull request у `main` та вручну (вкладка Actions).
Кроки: встановлення залежностей, перевірка синтаксису, `pytest`, генерація й валідація даних, версія даних,
smoke-навчання, **quality gate** (R2 >= 0.93, MAPE <= 0.10, RMSE <= 15000), збірка Docker-образу,
smoke-тест контейнера (`/health`, `/predict`), збереження звітів як artifacts.
Опис і ідеї розвитку до CD: `reports/cicd_notes.md`.

## 8. Моніторинг, drift і перенавчання
API дописує кожен прогноз (вхідні ознаки, прогноз, версія моделі, час) у `logs/predictions.jsonl`
(змінна `PREDICTION_LOG`). Персональних даних журнал не містить.
```powershell
python -m src.simulate_traffic --scenario normal --n 200 --out logs/predictions_normal.jsonl
python -m src.simulate_traffic --scenario drift --n 300 --out logs/predictions_drift.jsonl
python -m src.detect_drift --log logs/predictions_normal.jsonl --out-prefix reports/drift_report_normal
python -m src.detect_drift --log logs/predictions_drift.jsonl
python src/generate_data.py --scenario drift --n 300 --seed 7 --out data/raw/apartments_drift.csv
python -m src.evaluate_new_data --data data/raw/apartments_drift.csv
```
- `detect_drift`: порівнює журнал із навчальними даними (зміна середнього та PSI), пише `reports/drift_report.md/json`.
  Пороги: `configs/training.yaml`, секція `monitoring`.
- `evaluate_new_data`: якість моделі на нових даних із відомими цінами; якщо quality gate не пройдено, потрібне перенавчання.
- Правила перенавчання та відкату: `reports/retraining_policy.md`.

## 9. Тести
```powershell
python -m pytest -v
```

## Результати (дані v1, тестова вибірка 600 рядків)
| Модель | RMSE, USD | MAE, USD | R2 | MAPE |
|---|---:|---:|---:|---:|
| ridge (baseline) | 16805 | 12365 | 0.9087 | 13.9% |
| random forest | 15230 | 10873 | 0.9250 | 10.4% |
| gradient boosting (обрана) | 12500 | 8422 | 0.9495 | 7.8% |

## Відповідність вимогам методички
| Вимога | Де в проєкті |
|---|---|
| Git-репозиторій, README з командами запуску | цей репозиторій, `README.md` |
| End-to-end smoke test | `python -m src.smoke_test` |
| Датасет або інструкція | `src/generate_data.py`, `data/README.md` |
| Валідація й версіонування даних | `configs/data_schema.yaml`, `src/data_validation.py`, `src/version_data.py` |
| Training/evaluation pipeline | `src/train.py`, `src/evaluate.py`, `configs/training.yaml` |
| Не менше 3 експериментів | 6 запусків у MLflow, `reports/experiments.csv`, `reports/model_selection.md` |
| Model artifact і його використання | `models/latest_model.joblib`, `src/api.py` |
| Model card, quality gate | `reports/model_card.md`, `src/quality_gate.py` |
| API і Docker | `src/api.py`, `Dockerfile`, `examples/` |
| CI/CD | `.github/workflows/mlops-ci.yml`, `reports/cicd_notes.md` |
| Моніторинг, drift, retraining policy | `src/detect_drift.py`, `src/evaluate_new_data.py`, `reports/retraining_policy.md` |
