import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
import torch

from bike_rental.utils import (
    WEIGHTS_PATH,
    load_bike_splits,
    load_preprocess_stats,
    load_trained_model,
    transform_features,
)


def _compute_metrics(model, X_df, y_true, encoded_names, mean, scale) -> dict[str, float]:
    X_scaled = transform_features(X_df[encoded_names], mean, scale)
    with torch.no_grad():
        preds = model(torch.tensor(X_scaled, dtype=torch.float32)).squeeze(1).numpy()
    return {
        "mae": float(mean_absolute_error(y_true, preds)),
        "rmse": float(root_mean_squared_error(y_true, preds)),
        "mape": float(mean_absolute_percentage_error(y_true, preds) * 100.0),
        "r2": float(r2_score(y_true, preds)),
    }


def evaluate(weights_path: Path = WEIGHTS_PATH) -> dict[str, dict[str, float]]:
    stats = load_preprocess_stats()
    encoded_names = stats["encoded_names"]
    splits = load_bike_splits()
    model = load_trained_model(input_dim=len(encoded_names), weights_path=weights_path)

    val_metrics = _compute_metrics(model, splits["X_val"], splits["y_val"], encoded_names, stats["mean"], stats["scale"])
    test_metrics = _compute_metrics(model, splits["X_test"], splits["y_test"], encoded_names, stats["mean"], stats["scale"])

    print("Evaluation:")
    print(
        f"  Val  -> MAE: {val_metrics['mae']:.2f} | RMSE: {val_metrics['rmse']:.2f} | "
        f"MAPE: {val_metrics['mape']:.2f}% | R^2: {val_metrics['r2']:.4f}"
    )
    print(
        f"  Test -> MAE: {test_metrics['mae']:.2f} | RMSE: {test_metrics['rmse']:.2f} | "
        f"MAPE: {test_metrics['mape']:.2f}% | R^2: {test_metrics['r2']:.4f}"
    )
    return {"val": val_metrics, "test": test_metrics}


if __name__ == "__main__":
    evaluate()
