# Дані

Синтетичний датасет квартир (Київ, Львів). Створюється скриптом `src/generate_data.py`.

## Target
`price_usd` - ціна квартири в доларах США (регресія).

## Ознаки
| Колонка | Опис |
|---|---|
| city | місто: Kyiv, Lviv |
| district | район (5 районів на місто) |
| area_m2 | площа, м2 |
| rooms | кількість кімнат |
| floor / total_floors | поверх / поверховість будинку |
| year_built | рік побудови |
| distance_to_center_km | відстань до центру, км |
| condition | стан: none, cosmetic, euro |
| building_type | тип будинку: panel, brick, monolith |

Категорії записані латиницею, щоб уникнути проблем з кодуванням.

## Відтворення
```
python src/generate_data.py --scenario baseline --out data/raw/apartments.csv
python src/generate_data.py --scenario drift --n 300 --seed 7 --out data/raw/apartments_drift.csv
```
- `baseline` (seed 42, 3000 рядків) - навчальні дані.
- `drift` - сценарій зміни розподілу: квартири менші й новіші, ціни +25%.

## Валідація
`python src/data_validation.py --data data/raw/apartments.csv` -> `reports/data_validation_report.json`
