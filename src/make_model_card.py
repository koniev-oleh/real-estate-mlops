"""Генерація reports/model_card.md з фактичних артефактів (метрики, дані, конфіг).

Запуск:
    python -m src.make_model_card
"""
import json
from pathlib import Path

import joblib
import pandas as pd

from src.evaluate import compute_metrics
from src.features import load_config, load_xy, split_data
from src.quality_gate import check_gate


def metrics_by_city(model, cfg: dict) -> pd.DataFrame:
    X, y = load_xy(cfg)
    _, X_test, _, y_test = split_data(X, y, cfg)
    pred = pd.Series(model.predict(X_test), index=X_test.index)
    rows = []
    for city, idx in X_test.groupby("city").groups.items():
        m = compute_metrics(y_test.loc[idx], pred.loc[idx])
        rows.append({"city": city, "n": len(idx), "mae": m["mae"], "mape": m["mape"]})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    m = json.loads(Path(cfg["paths"]["metrics"]).read_text(encoding="utf-8"))
    meta = json.loads(Path(cfg["data_path"]).with_suffix(".meta.json").read_text(encoding="utf-8"))
    passed, checks = check_gate(m, cfg["quality_gate"])
    model = joblib.load(cfg["paths"]["model"])
    city = metrics_by_city(model, cfg)

    lines = [
        "# Model card: оцінка вартості нерухомості", "",
        "## Модель",
        f"- Назва в реєстрі: `{m['registered_model']}`, версія **{m['model_version']}** (alias `champion`)",
        f"- Алгоритм: {m['model_type']} (run `{m['run_name']}`, MLflow run_id `{m['run_id']}`)",
        "- Задача: регресія, target `price_usd` (ціна квартири, USD)",
        f"- Ознаки: {', '.join(cfg['features']['numeric'] + cfg['features']['categorical'])}", "",
        "## Дані",
        f"- Версія: {meta['version']}, рядків: {meta['rows']}, sha256: `{meta['sha256'][:16]}...`",
        "- Джерело: синтетичний датасет квартир (Київ, Львів), `src/generate_data.py`, seed 42",
        f"- Розбиття: train/test = {int((1 - cfg['test_size']) * 100)}/{int(cfg['test_size'] * 100)}, "
        f"random_state={cfg['random_state']}", "",
        "## Метрики на тестовій вибірці",
        "| Метрика | Значення |", "|---|---:|",
        f"| RMSE, USD | {m['rmse']:.0f} |", f"| MAE, USD | {m['mae']:.0f} |",
        f"| R2 | {m['r2']:.4f} |", f"| MAPE | {m['mape'] * 100:.2f}% |", "",
        "### Похибка за містами",
        "| Місто | Рядків у тесті | MAE, USD | MAPE |", "|---|---:|---:|---:|",
        *[f"| {r.city} | {r.n} | {r.mae:.0f} | {r.mape * 100:.2f}% |" for r in city.itertuples()],
        "", "## Quality gate",
        *[f"- {'OK' if c['ok'] else 'FAIL'}: {c['metric']} = {c['value']:.4f} (вимога {c['rule']})" for c in checks],
        f"- Підсумок: **{'пройдено' if passed else 'НЕ пройдено'}**", "",
        "## Призначення",
        "Допоміжна оцінка ринкової вартості квартир у Києві та Львові для навчального проєкту. "
        "Результат - орієнтовна ціна, яку перевіряє людина (оцінювач, ріелтор).", "",
        "## Обмеження",
        "- Модель навчена на **синтетичних** даних: реальний ринок має більше факторів "
        "(вид з вікна, інфраструктура, юридичний стан, торг).",
        "- Охоплено лише два міста та 10 районів; для інших міст, районів і типів житла прогноз недійсний.",
        "- Дані не мають часового виміру: зміна цін на ринку (drift) потребує перенавчання.",
        "- Поза діапазоном навчальних даних (площа 18-124 м2, рік побудови 1960-2024) якість не гарантується.", "",
        "## Етичні та організаційні аспекти",
        "- Модель не приймає рішень сама: прогноз використовується як підказка, остаточну оцінку підтверджує людина.",
        "- Прогноз не можна використовувати як єдину підставу для відмови в кредиті чи іншого рішення щодо особи.",
        "- Персональні дані (адреси, власники) у навчальних даних відсутні.", "",
        "## Супровід",
        "Перенавчання за політикою `reports/retraining_policy.md` (drift ознак, падіння якості, нові дані).",
    ]
    Path("reports").mkdir(exist_ok=True)
    Path("reports/model_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Model card збережено: reports/model_card.md")
    print(city.to_string(index=False))


if __name__ == "__main__":
    main()
