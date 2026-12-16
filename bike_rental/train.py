import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
import torch
from torch.utils.data import DataLoader, TensorDataset

from bike_rental.model import BikeRentalDNN
from bike_rental.utils import (
    OUTPUTS_DIR,
    WEIGHTS_DIR,
    WEIGHTS_PATH,
    fit_and_save_scaler,
    load_bike_splits,
    relative_hybrid_loss,
    transform_features,
)

HISTORY_PATH = OUTPUTS_DIR / "normal_training_history.csv"


def train(
    epochs: int = 180,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_score = float("inf")
    best_val_mse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history_rows = []
    epoch_times = []

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = relative_hybrid_loss(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds_t = model(X_val_t)
            val_loss = relative_hybrid_loss(val_preds_t, y_val_t).item()
            val_preds_np = val_preds_t.squeeze(1).numpy()

        val_mse = float(((val_preds_np - y_val_np) ** 2).mean())
        val_rmse = float(root_mean_squared_error(y_val_np, val_preds_np))
        val_mae = float(mean_absolute_error(y_val_np, val_preds_np))
        val_mape = float(mean_absolute_percentage_error(y_val_np, val_preds_np) * 100.0)
        val_r2 = float(r2_score(y_val_np, val_preds_np))
        val_score = (val_mape / 100.0) + (val_rmse / 500.0)
        is_best = val_score < best_val_score
        if is_best:
            best_val_score = val_score
            best_val_mse = val_mse
            best_state = copy.deepcopy(model.state_dict())

        avg_loss = total_loss / len(dataset)
        epoch_time = time.perf_counter() - epoch_start
        epoch_times.append(epoch_time)
        history_rows.append({
            "model_name": "bike_dnn_normal",
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "epoch": epoch,
            "epoch_time_sec": round(epoch_time, 6),
            "current_lr": round(current_lr, 8),
            "train_loss": round(avg_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_mse": round(val_mse, 4),
            "val_rmse": round(val_rmse, 4),
            "val_mae": round(val_mae, 4),
            "val_mape": round(val_mape, 4),
            "val_r2": round(val_r2, 4),
            "is_best_val": is_best,
        })

        if epoch == 1 or epoch % 30 == 0:
            print(
                f"Epoch {epoch:3d}/{epochs} | Train Loss: {avg_loss:.4f} | "
                f"Val MAPE: {val_mape:.2f}% | Val RMSE: {val_rmse:.2f} | Val R^2: {val_r2:.4f} | Time: {epoch_time:.4f}s"
            )

    model.load_state_dict(best_state)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    torch.save(model.state_dict(), WEIGHTS_DIR / "bike_dnn_baseline.pt")
    print(f"Saved best validation weights (Val MSE={best_val_mse:.2f}) to {WEIGHTS_PATH}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history_rows).to_csv(HISTORY_PATH, index=False)
    print(f"Saved training metrics to {HISTORY_PATH}")
    mean_epoch_time = sum(epoch_times) / len(epoch_times)
    print(f"Mean epoch time: {mean_epoch_time:.4f}s ({mean_epoch_time * 1000.0:.2f} ms)")
    return model


if __name__ == "__main__":
    train()
