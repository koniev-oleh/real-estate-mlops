import pytest

from src.features import build_preprocessor, load_config
from src.generate_data import generate
from src.train import build_pipeline, train_model


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def df():
    return generate(600, seed=3, scenario="baseline")


def test_preprocessor_output_rows(cfg, df):
    from src.features import feature_columns
    out = build_preprocessor(cfg).fit_transform(df[feature_columns(cfg)])
    assert out.shape[0] == len(df)


def test_unknown_model_type_raises(cfg):
    with pytest.raises(ValueError):
        build_pipeline(cfg, "magic_model")


@pytest.mark.parametrize("model_type", ["ridge", "random_forest", "gradient_boosting"])
def test_smoke_training_gives_reasonable_r2(cfg, df, model_type):
    params = {"alpha": 1.0} if model_type == "ridge" else {"n_estimators": 20}
    pipe, metrics = train_model(cfg, model_type, params, df=df)
    assert metrics["r2"] > 0.6
    assert metrics["rmse"] > 0
    assert pipe.predict(df[[*cfg["features"]["numeric"], *cfg["features"]["categorical"]]].head(3)).shape == (3,)


def test_parse_params_types():
    from src.train import parse_params
    p = parse_params(["n_estimators=300", "learning_rate=0.05", "max_depth=None"])
    assert p == {"n_estimators": 300, "learning_rate": 0.05, "max_depth": None}


def test_parse_params_bad_format():
    from src.train import parse_params
    with pytest.raises(ValueError):
        parse_params(["oops"])


def test_save_local_writes_model_and_metrics(tmp_path, cfg, df):
    import json

    import joblib

    from src.train import save_local
    pipe, metrics = train_model(cfg, "ridge", {"alpha": 1.0}, df=df)
    mp, jp = tmp_path / "m" / "model.joblib", tmp_path / "r" / "metrics.json"
    save_local(pipe, {"model_type": "ridge", **metrics}, str(mp), str(jp))
    assert mp.exists() and joblib.load(mp) is not None
    assert json.loads(jp.read_text(encoding="utf-8"))["model_type"] == "ridge"
