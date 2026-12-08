import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "hour.csv"
WEIGHTS_DIR = ROOT_DIR / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "bike_dnn.pt"
PREPROCESS_PATH = WEIGHTS_DIR / "preprocess.json"
OUTPUTS_DIR = ROOT_DIR / "outputs"

TARGET_COLUMN = "cnt"
BASE_FEATURES = ["yr", "holiday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
CYCLICAL_PERIODS = {"season": 4, "mnth": 12, "hr": 24, "weekday": 7}
CYCLICAL_OFFSETS = {"season": 1, "mnth": 1, "hr": 0, "weekday": 0}
LOGICAL_FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]


class BikeRentalDNN(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def encode_cyclical_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, list[str]]]:
    encoded = pd.DataFrame(index=df.index)
    groups: dict[str, list[str]] = {}

    for col in LOGICAL_FEATURES:
        if col in CYCLICAL_PERIODS:
            period = CYCLICAL_PERIODS[col]
            offset = CYCLICAL_OFFSETS[col]
            angle = 2.0 * np.pi * (df[col].to_numpy(dtype="float32") - offset) / period
            sin_col = f"{col}_sin"
            cos_col = f"{col}_cos"
            encoded[sin_col] = np.sin(angle).astype("float32")
            encoded[cos_col] = np.cos(angle).astype("float32")
            groups[col] = [sin_col, cos_col]
        else:
            encoded[col] = df[col].astype("float32")
            groups[col] = [col]

    return encoded, list(encoded.columns), groups


def group_shap_values(
    shap_values: np.ndarray,
    encoded_names: list[str],
    feature_groups: dict[str, list[str]],
) -> tuple[np.ndarray, list[str]]:
    """
        SHAP values satisfy additivity.
        Example: phi_hr = phi_hr_sin + phi_hr_cos
        So we can aggeregate enocoded features' SHAP values to get back origial feature's SHAP values.
    """
    col_to_idx = {name: i for i, name in enumerate(encoded_names)}
    logical_names = list(feature_groups.keys())
    grouped = np.zeros((shap_values.shape[0], len(logical_names)), dtype="float32")
    for j, name in enumerate(logical_names):
        indices = [col_to_idx[c] for c in feature_groups[name]]
        grouped[:, j] = shap_values[:, indices].sum(axis=1)
    return grouped, logical_names


def load_bike_splits(
    data_path: Path = DATA_PATH,
    val_size: float = 0.15,
    test_size: float = 0.15,
):
    df = pd.read_csv(data_path)
    X_enc, encoded_names, feature_groups = encode_cyclical_features(df)
    X_raw = df[LOGICAL_FEATURES]
    y = df[TARGET_COLUMN].to_numpy(dtype="float32")

    n = len(df)
    train_end = int((1.0 - val_size - test_size) * n)
    val_end = int((1.0 - test_size) * n)
    X_train, X_val, X_test = X_enc.iloc[:train_end], X_enc.iloc[train_end:val_end], X_enc.iloc[val_end:]
    raw_train, raw_val, raw_test = X_raw.iloc[:train_end], X_raw.iloc[train_end:val_end], X_raw.iloc[val_end:]
    y_train, y_val, y_test = y[:train_end], y[train_end:val_end], y[val_end:]

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "raw_train": raw_train,
        "raw_val": raw_val,
        "raw_test": raw_test,
        "encoded_names": encoded_names,
        "feature_groups": feature_groups,
    }


def fit_and_save_scaler(
    X_train: pd.DataFrame,
    encoded_names: list[str],
    feature_groups: dict[str, list[str]],
) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train[encoded_names].to_numpy(dtype="float32"))
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    with PREPROCESS_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "encoded_names": encoded_names,
                "feature_groups": feature_groups,
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
            },
            f,
            indent=2,
        )
    return scaler


def load_preprocess_stats() -> dict:
    with PREPROCESS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def transform_features(X: pd.DataFrame, mean: list[float], scale: list[float]) -> np.ndarray:
    values = X.to_numpy(dtype="float32")
    mean_arr = np.asarray(mean, dtype="float32")
    scale_arr = np.asarray(scale, dtype="float32")
    return (values - mean_arr) / scale_arr


def load_trained_model(input_dim: int, weights_path: Path = WEIGHTS_PATH) -> BikeRentalDNN:
    model = BikeRentalDNN(input_dim=input_dim)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
