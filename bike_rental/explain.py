import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

from bike_rental.model import (
    OUTPUTS_DIR,
    group_shap_values,
    load_bike_splits,
    load_preprocess_stats,
    load_trained_model,
    transform_features,
)


def _save_and_show(filename: str) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / filename, dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close()


def explain(background_size: int = 200, explain_size: int = 300) -> np.ndarray:
    stats = load_preprocess_stats()
    encoded_names = stats["encoded_names"]
    feature_groups = stats["feature_groups"]
    splits = load_bike_splits()

    X_bg_enc = splits["X_train"][encoded_names].iloc[:background_size]
    X_exp_enc = splits["X_test"][encoded_names].iloc[:explain_size]

    bg_tensor = torch.tensor(transform_features(X_bg_enc, stats["mean"], stats["scale"]), dtype=torch.float32)
    exp_tensor = torch.tensor(transform_features(X_exp_enc, stats["mean"], stats["scale"]), dtype=torch.float32)

    model = load_trained_model(input_dim=len(encoded_names))
    explainer = shap.DeepExplainer(model, bg_tensor)
    raw_shap = np.asarray(explainer.shap_values(exp_tensor))
    if raw_shap.ndim == 3:
        raw_shap = raw_shap[:, :, 0]

    # Group cyclical sin/cos attributions back to original domain features
    shap_values, logical_names = group_shap_values(raw_shap, encoded_names, feature_groups)
    X_exp_df = splits["raw_test"][logical_names].iloc[:explain_size].reset_index(drop=True)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    # 1. Global feature importance
    plt.figure()
    shap.summary_plot(shap_values, X_exp_df, plot_type="bar", show=False)
    plt.title("SHAP Global Feature Importance")
    _save_and_show("shap_importance_bar.png")

    # 2. Global impact distribution
    plt.figure()
    shap.summary_plot(shap_values, X_exp_df, show=False)
    plt.title("SHAP Summary Plot (Feature Impact)")
    _save_and_show("shap_summary.png")

    print(f"Saved SHAP plots to {OUTPUTS_DIR}")
    return shap_values


if __name__ == "__main__":
    explain()
