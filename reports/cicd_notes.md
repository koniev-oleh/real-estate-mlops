# CI/CD: що перевіряється і як розвивати до CD

## Поточний CI (`.github/workflows/mlops-ci.yml`)
Запускається при push і pull request у `main`, а також вручну (`workflow_dispatch`).

| Крок | Що перевіряє |
|---|---|
| Syntax check | синтаксис Python (`compileall`) |
| Unit tests | `pytest`: валідація даних, навчання, quality gate, API |
| Generate / Validate / Version data | дані відтворюються скриптом і відповідають схемі |
| Smoke training | пайплайн навчання працює від початку до кінця |
| Model quality gate | R2 >= 0.93, MAPE <= 0.10, RMSE <= 15000; інакше pipeline падає |
| Monitoring check | імітація запитів до API, журнал прогнозів, drift-аналіз (на звичайному трафіку drift не очікується) |
| End-to-end smoke test | `python -m src.smoke_test`: весь цикл проєкту в ізольованій папці |
| Pin API dependencies | версії бібліотек у Docker-образі = версії, у яких навчалась модель |
| Build Docker image | образ inference-сервісу збирається |
| Smoke test container | контейнер стартує, `/health` і `/predict` відповідають |
| Upload reports | звіти запуску зберігаються як artifacts |

CI не залежить від артефактів, які не зберігаються в Git: дані генеруються скриптом,
модель навчається заново в самому pipeline.

## Мінімальний CD-концепт (не реалізовано)
1. Публікація образу в реєстр (наприклад, GitHub Container Registry) із тегом версії моделі.
2. Автоматичне оновлення staging-сервісу після успішного CI на `main`.
3. Ручне підтвердження (approval) перед production.
4. Перед promotion: перевірка метрик нової моделі проти champion і quality gate.
5. Rollback: повернення попереднього образу/версії моделі (alias `champion` у Model Registry).

Реального production deployment у цій роботі не виконується.
