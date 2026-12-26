import json

import numpy as np
import pandas as pd

from src.detect_drift import compare, psi_categorical, psi_numeric, read_log
from src.features import load_config
from src.generate_data import generate


def test_psi_identical_is_near_zero():
    s = pd.Series(np.random.default_rng(0).normal(size=2000))
    assert psi_numeric(s, s) < 0.01


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    assert psi_numeric(pd.Series(rng.normal(0, 1, 2000)), pd.Series(rng.normal(2, 1, 2000))) > 0.2


def test_psi_categorical_detects_change():
    ref = pd.Series(["a"] * 500 + ["b"] * 500)
    cur = pd.Series(["a"] * 950 + ["b"] * 50)
    assert psi_categorical(ref, cur) > 0.2


def test_no_drift_on_same_distribution():
    cfg = load_config()
    ref = generate(3000, seed=42, scenario="baseline")
    cur = generate(300, seed=123, scenario="baseline")
    res = compare(ref, cur, cfg)
    assert res["drifted_features"] == [] and not res["retraining_recommended"]


def test_drift_detected_on_shifted_market():
    cfg = load_config()
    ref = generate(3000, seed=42, scenario="baseline")
    cur = generate(300, seed=7, scenario="drift")
    res = compare(ref, cur, cfg)
    assert "area_m2" in res["drifted_features"]
    assert res["retraining_recommended"]


def test_read_log(tmp_path):
    rec = {"input": {"city": "Kyiv", "area_m2": 50}, "predicted_price_usd": 100000.0}
    f = tmp_path / "log.jsonl"
    f.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    inputs, preds = read_log(str(f))
    assert len(inputs) == 2 and preds.iloc[0] == 100000.0
