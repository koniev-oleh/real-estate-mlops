"""Підготовка ознак: завантаження даних, розбиття, препроцесор."""
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path: str = "configs/training.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def feature_columns(cfg: dict) -> list[str]:
    return cfg["features"]["numeric"] + cfg["features"]["categorical"]


def load_xy(cfg: dict, df: pd.DataFrame | None = None):
    """Повертає X (ознаки) і y (target)."""
    if df is None:
        df = pd.read_csv(cfg["data_path"])
    return df[feature_columns(cfg)], df[cfg["target"]]


def split_data(X, y, cfg: dict):
    """Однакове розбиття train/test для train.py та evaluate.py."""
    return train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"]
    )


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    """Числові - масштабування, категоріальні - one-hot (невідомі категорії ігноруються)."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), cfg["features"]["numeric"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cfg["features"]["categorical"]),
        ]
    )
