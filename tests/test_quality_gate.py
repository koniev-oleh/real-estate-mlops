from src.quality_gate import check_gate

GATE = {"r2_min": 0.93, "mape_max": 0.10, "rmse_max": 15000}


def test_gate_passes_for_good_model():
    ok, _ = check_gate({"r2": 0.95, "mape": 0.08, "rmse": 12500}, GATE)
    assert ok


def test_gate_fails_when_one_metric_bad():
    ok, results = check_gate({"r2": 0.95, "mape": 0.12, "rmse": 12500}, GATE)
    assert not ok
    assert [r["metric"] for r in results if not r["ok"]] == ["mape"]


def test_gate_fails_for_baseline_like_model():
    ok, results = check_gate({"r2": 0.9087, "mape": 0.1394, "rmse": 16804}, GATE)
    assert not ok and all(not r["ok"] for r in results)
