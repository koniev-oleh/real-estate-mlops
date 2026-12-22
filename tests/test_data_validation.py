from src.data_validation import load_schema, validate
from src.generate_data import generate


def test_generated_data_is_valid():
    df = generate(500, seed=1, scenario="baseline")
    assert validate(df, load_schema()) == []


def test_drift_data_is_valid_but_pricier_per_m2():
    base = generate(500, seed=1, scenario="baseline")
    drift = generate(500, seed=1, scenario="drift")
    assert validate(drift, load_schema()) == []
    assert (drift["price_usd"] / drift["area_m2"]).mean() > (base["price_usd"] / base["area_m2"]).mean()


def test_missing_column_detected():
    df = generate(50, seed=1, scenario="baseline").drop(columns=["area_m2"])
    assert any("Відсутні колонки" in e for e in validate(df, load_schema()))


def test_negative_area_detected():
    df = generate(50, seed=1, scenario="baseline")
    df.loc[0, "area_m2"] = -5
    assert any("area_m2" in e for e in validate(df, load_schema()))


def test_unknown_city_detected():
    df = generate(50, seed=1, scenario="baseline")
    df.loc[0, "city"] = "Paris"
    assert any("city" in e for e in validate(df, load_schema()))
