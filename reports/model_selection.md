# Вибір моделі

Основна метрика: **rmse** (менше - краще). Додатково враховано mae, mape та r2.

| run | модель | RMSE | MAE | R2 | MAPE | час, c |
|---|---|---:|---:|---:|---:|---:|
| gb_500_depth4 | gradient_boosting | 12500 | 8422 | 0.9495 | 0.0778 | 1.9 |
| gb_300_lr005 | gradient_boosting | 12697 | 8822 | 0.9479 | 0.0821 | 1.0 |
| rf_300_depth20 | random_forest | 15230 | 10873 | 0.9250 | 0.1042 | 0.7 |
| rf_200_depth12 | random_forest | 15263 | 11038 | 0.9246 | 0.1070 | 0.5 |
| ridge_alpha10 | ridge | 16794 | 12301 | 0.9088 | 0.1360 | 0.1 |
| ridge_baseline | ridge | 16805 | 12365 | 0.9087 | 0.1394 | 0.1 |

**Обрано:** `gb_500_depth4` (gradient_boosting), RealEstatePriceRegressor версія 6, alias `champion`.
Дані: v1. Модель збережено: models/latest_model.joblib.
