import copy
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bike_rental.model import (
    OUTPUTS_DIR,
    WEIGHTS_DIR,
    WEIGHTS_PATH,
    BikeRentalDNN,
    fit_and_save_scaler,
    load_bike_splits,
    transform_features,
)

HISTORY_PATH = OUTPUTS_DIR / "normal_training_history.csv"


def train(
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
) -> BikeRentalDNN:
    torch.manual_seed(seed)

    splits = load_bike_splits()
    encoded_names = splits["encoded_names"]
    feature_groups = splits["feature_groups"]

    scaler = fit_and_save_scaler(splits["X_train"], encoded_names, feature_groups)
    X_train_scaled = scaler.transform(splits["X_train"][encoded_names].to_numpy(dtype="float32")).astype("float32")
    X_val_scaled = transform_features(splits["X_val"][encoded_names], scaler.mean_.tolist(), scaler.scale_.tolist())

    X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
    y_val_np = splits["y_val"]
    y_val_t = torch.tensor(y_val_np, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(splits["y_train"], dtype=torch.float32).unsqueeze(1),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = BikeRentalDNN(input_dim=len(encoded_names))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history_rows = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds_t = model(X_val_t)
            val_loss = criterion(val_preds_t, y_val_t).item()
            val_preds_np = val_preds_t.squeeze(1).numpy()

        val_mae = float(mean_absolute_error(y_val_np, val_preds_np))
        val_r2 = float(r2_score(y_val_np, val_preds_np))
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        avg_loss = total_loss / len(dataset)
        history_rows.append({
            "model_name": "bike_dnn_normal",
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "seed": seed,
            "optimizer": "Adam",
            "scheduler": "CosineAnnealingLR",
            "epoch": epoch,
            "current_lr": round(current_lr, 8),
            "train_mse": round(avg_loss, 4),
            "train_rmse": round(math.sqrt(avg_loss), 4),
            "val_mse": round(val_loss, 4),
            "val_rmse": round(math.sqrt(val_loss), 4),
            "val_mae": round(val_mae, 4),
            "val_r2": round(val_r2, 4),
            "is_best_val": is_best,
        })

        if epoch == 1 or epoch % 20 == 0:
            print(f"Epoch {epoch:3d}/{epochs} | Train MSE: {avg_loss:.2f} | Val MSE: {val_loss:.2f} | Val R^2: {val_r2:.4f}")

    model.load_state_dict(best_state)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    torch.save(model.state_dict(), WEIGHTS_DIR / "bike_dnn_baseline.pt")
    print(f"Saved best validation weights (Val MSE={best_val_loss:.2f}) to {WEIGHTS_PATH}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history_rows).to_csv(HISTORY_PATH, index=False)
    print(f"Saved training metrics to {HISTORY_PATH}")
    return model


if __name__ == "__main__":
    train()
