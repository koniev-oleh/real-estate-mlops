"""Генерація синтетичного датасету квартир (Київ / Львів).

Запуск:
    python src/generate_data.py --scenario baseline --out data/raw/apartments.csv
    python src/generate_data.py --scenario drift --n 300 --seed 7 --out data/raw/apartments_drift.csv

Target: price_usd - ціна квартири в доларах США.
Сценарій drift імітує зміну ринку: ціни зростають, квартири менші й новіші.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# базова ціна за м2 (USD) по районах
DISTRICTS = {
    "Kyiv": {"Pechersk": 3200, "Podil": 2700, "Obolon": 1900,
             "Darnytsia": 1600, "Troieshchyna": 1300},
    "Lviv": {"Halytskyi": 2400, "Lychakivskyi": 1900, "Shevchenkivskyi": 1700,
             "Frankivskyi": 1600, "Sykhivskyi": 1300},
}
CITY_SHARE = {"Kyiv": 0.6, "Lviv": 0.4}
CONDITION_FACTOR = {"none": 0.88, "cosmetic": 1.0, "euro": 1.15}
BUILDING_FACTOR = {"panel": 0.92, "brick": 1.0, "monolith": 1.08}


def generate(n: int, seed: int, scenario: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = scenario == "drift"

    city = rng.choice(list(CITY_SHARE), size=n, p=list(CITY_SHARE.values()))
    district = np.array([rng.choice(list(DISTRICTS[c])) for c in city])
    base_m2 = np.array([DISTRICTS[c][d] for c, d in zip(city, district)], dtype=float)

    # drift: менші квартири та новіші будинки
    area_mean, area_std = (38, 12) if drift else (58, 20)
    area = np.clip(rng.normal(area_mean, area_std, n), 18, 220).round(1)
    rooms = np.clip(np.round(area / 25 + rng.normal(0, 0.5, n)), 1, 6).astype(int)
    total_floors = rng.integers(5, 26, n)
    floor = np.array([rng.integers(1, t + 1) for t in total_floors])
    low, high = (2005, 2026) if drift else (1960, 2024)
    year_built = rng.integers(low, high + 1, n)
    distance = np.clip(rng.gamma(2.0, 2.2, n), 0.3, 20).round(2)
    condition = rng.choice(list(CONDITION_FACTOR), size=n, p=[0.2, 0.5, 0.3])
    building = rng.choice(list(BUILDING_FACTOR), size=n, p=[0.4, 0.3, 0.3])

    price_m2 = base_m2
    price_m2 = price_m2 * np.array([CONDITION_FACTOR[c] for c in condition])
    price_m2 = price_m2 * np.array([BUILDING_FACTOR[b] for b in building])
    price_m2 = price_m2 * (1 + 0.004 * np.clip(year_built - 1990, -30, 40))  # новіший - дорожчий
    price_m2 = price_m2 * (1 - 0.015 * np.minimum(distance, 12))              # далі від центру - дешевше
    price_m2 = price_m2 * np.where((floor == 1) | (floor == total_floors), 0.94, 1.0)
    noise = rng.lognormal(0, 0.08, n)
    price = area * price_m2 * noise
    if drift:
        price = price * 1.25  # інфляція ринку

    return pd.DataFrame({
        "city": city, "district": district, "area_m2": area, "rooms": rooms,
        "floor": floor, "total_floors": total_floors, "year_built": year_built,
        "distance_to_center_km": distance, "condition": condition,
        "building_type": building, "price_usd": price.round(0).astype(int),
    })


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenario", choices=["baseline", "drift"], default="baseline")
    p.add_argument("--out", default="data/raw/apartments.csv")
    a = p.parse_args()
    df = generate(a.n, a.seed, a.scenario)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Збережено {len(df)} рядків у {a.out} (scenario={a.scenario}, seed={a.seed})")
    print(df.describe(include="all").T[["count", "mean", "min", "max"]])


if __name__ == "__main__":
    main()
