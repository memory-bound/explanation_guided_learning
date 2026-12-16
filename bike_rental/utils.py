import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
import torch.nn.functional as F

from bike_rental.model import BikeRentalDNN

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


def encode_cyclical_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, list[str]]]:
    """Encode cyclical calendar features into sin/cos pairs alongside continuous/binary features."""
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
) -> dict:
    """Load the bike rental dataset and return chronological train/validation/test splits."""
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
    """Fit a StandardScaler on training features and persist preprocessing metadata."""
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
    """Load saved feature ordering, grouping metadata, and scaler parameters."""
    with PREPROCESS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def transform_features(X: pd.DataFrame, mean: list[float], scale: list[float]) -> np.ndarray:
    """Standardize feature columns using previously saved training mean and scale vectors."""
    values = X.to_numpy(dtype="float32")
    mean_arr = np.asarray(mean, dtype="float32")
    scale_arr = np.asarray(scale, dtype="float32")
    return (values - mean_arr) / scale_arr


def load_trained_model(input_dim: int, weights_path: Path = WEIGHTS_PATH) -> BikeRentalDNN:
    """Instantiate BikeRentalDNN and load saved weights in evaluation mode."""
    model = BikeRentalDNN(input_dim=input_dim)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _extract_shap_array(raw) -> np.ndarray:
    arr = np.asarray(raw, dtype="float32")
    return arr[:, :, 0] if arr.ndim == 3 else arr


def compute_shap_attributions(
    model: BikeRentalDNN,
    X_np: np.ndarray,
    bg_np: np.ndarray,
    batch_size: int = 1024,
) -> np.ndarray:
    """Compute DeepSHAP attributions using shap.DeepExplainer in batches."""
    model.eval()
    bg_t = torch.tensor(bg_np, dtype=torch.float32)
    explainer = shap.DeepExplainer(model, bg_t)
    chunks = []
    for start in range(0, len(X_np), batch_size):
        batch_t = torch.tensor(X_np[start : start + batch_size], dtype=torch.float32)
        chunks.append(_extract_shap_array(explainer.shap_values(batch_t)))
    return np.vstack(chunks)


def compute_lime_attributions(
    model: BikeRentalDNN,
    X_np: np.ndarray,
    train_np: np.ndarray,
    n_samples: int = 256,
    batch_size: int = 256,
    alpha: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Compute local tabular LIME Ridge attributions around each instance."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    n_features = X_np.shape[1]
    kernel_width = 0.75 * np.sqrt(n_features)
    train_t = torch.tensor(train_np, dtype=torch.float32)
    reg = torch.zeros(n_features + 1, dtype=torch.float32)
    reg[1:] = alpha
    reg_mat = torch.diag(reg).unsqueeze(0)

    chunks = []
    n_train = len(train_t)
    for start in range(0, len(X_np), batch_size):
        bx = torch.tensor(X_np[start : start + batch_size], dtype=torch.float32)
        bs = bx.shape[0]

        z_rand = torch.randint(0, 2, (bs, n_samples - 1, n_features), generator=gen, dtype=torch.float32)
        z_mask = torch.cat([torch.ones((bs, 1, n_features), dtype=torch.float32), z_rand], dim=1)

        col_draws = torch.stack(
            [train_t[torch.randint(0, n_train, (bs, n_samples), generator=gen), j] for j in range(n_features)],
            dim=-1,
        )
        x_pert = z_mask * bx.unsqueeze(1) + (1.0 - z_mask) * col_draws

        with torch.no_grad():
            y_pert = model(x_pert.reshape(-1, n_features)).reshape(bs, n_samples)

        dist_sq = ((1.0 - z_mask) ** 2).sum(dim=-1)
        weights = torch.exp(-dist_sq / (kernel_width ** 2))

        z_aug = torch.cat([torch.ones((bs, n_samples, 1), dtype=torch.float32), z_mask], dim=-1)
        zw = z_aug * weights.unsqueeze(-1)
        lhs = torch.bmm(zw.transpose(1, 2), z_aug) + reg_mat
        rhs = torch.bmm(zw.transpose(1, 2), y_pert.unsqueeze(-1))
        coef = torch.linalg.solve(lhs, rhs).squeeze(-1)[:, 1:]
        chunks.append(coef.numpy().astype("float32"))

    return np.vstack(chunks)


def compute_gradient_x_input(
    model: BikeRentalDNN,
    X_np: np.ndarray,
    batch_size: int = 2048,
) -> np.ndarray:
    """Compute Gradient x Input attributions."""
    model.eval()
    chunks = []
    for start in range(0, len(X_np), batch_size):
        bx = torch.tensor(X_np[start : start + batch_size], dtype=torch.float32, requires_grad=True)
        out = model(bx).sum()
        grad = torch.autograd.grad(out, bx)[0]
        chunks.append((grad * bx).detach().numpy().astype("float32"))
    return np.vstack(chunks)


def compute_input_gradients(
    model: BikeRentalDNN,
    X_np: np.ndarray,
    batch_size: int = 2048,
) -> np.ndarray:
    """Compute raw partial derivatives d(pred)/dx_i in batches."""
    model.eval()
    chunks = []
    for start in range(0, len(X_np), batch_size):
        bx = torch.tensor(X_np[start : start + batch_size], dtype=torch.float32, requires_grad=True)
        out = model(bx).sum()
        grad = torch.autograd.grad(out, bx)[0]
        chunks.append(grad.detach().numpy().astype("float32"))
    return np.vstack(chunks)


def group_input_gradients(
    raw_grads: np.ndarray,
    encoded_names: list[str],
    feature_groups: dict[str, list[str]],
) -> tuple[np.ndarray, list[str]]:
    """Aggregate raw gradients: signed df/dx for scalars, L2 norm for cyclical (sin, cos) pairs."""
    col_to_idx = {name: i for i, name in enumerate(encoded_names)}
    logical_names = list(feature_groups.keys())
    grouped = np.zeros((raw_grads.shape[0], len(logical_names)), dtype="float32")
    for j, name in enumerate(logical_names):
        indices = [col_to_idx[c] for c in feature_groups[name]]
        if len(indices) == 1:
            grouped[:, j] = raw_grads[:, indices[0]]
        else:
            grouped[:, j] = np.sqrt((raw_grads[:, indices] ** 2).sum(axis=1))
    return grouped, logical_names


def compute_smoothgrad_x_input_mc(
    model: BikeRentalDNN,
    bx: torch.Tensor,
    n_samples: int = 4,
    sigma: float = 0.15,
    generator: torch.Generator | None = None,
    create_graph: bool = True,
) -> torch.Tensor:
    """SmoothGrad x Input: x * E_{eps ~ N(0, sigma^2 I)}[grad_x f(x + eps)]."""
    bs, n_features = bx.shape
    noise = torch.randn((bs, n_samples, n_features), generator=generator, dtype=bx.dtype) * sigma
    noisy = (bx.unsqueeze(1) + noise).detach().requires_grad_(True)
    out = model(noisy.reshape(-1, n_features)).sum()
    grads = torch.autograd.grad(out, noisy, create_graph=create_graph)[0]
    return grads.mean(dim=1) * bx


def compute_smoothgrad_x_input(
    model: BikeRentalDNN,
    X_np: np.ndarray,
    n_samples: int = 32,
    sigma: float = 0.15,
    batch_size: int = 512,
    seed: int = 42,
) -> np.ndarray:
    """Compute SmoothGrad x Input attributions in batches."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    chunks = []
    for start in range(0, len(X_np), batch_size):
        bx = torch.tensor(X_np[start : start + batch_size], dtype=torch.float32)
        sgxi = compute_smoothgrad_x_input_mc(
            model, bx, n_samples=n_samples, sigma=sigma, generator=gen, create_graph=False
        )
        chunks.append(sgxi.detach().numpy().astype("float32"))
    return np.vstack(chunks)


def compute_integrated_gradients(
    model: BikeRentalDNN,
    X_np: np.ndarray,
    baseline_np: np.ndarray,
    n_steps: int = 50,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute Integrated Gradients attributions using the midpoint rule."""
    model.eval()
    base = torch.tensor(baseline_np.reshape(1, -1), dtype=torch.float32)
    alphas = torch.linspace(0.5 / n_steps, 1.0 - 0.5 / n_steps, n_steps, dtype=torch.float32).view(n_steps, 1, 1)

    chunks = []
    for start in range(0, len(X_np), batch_size):
        bx = torch.tensor(X_np[start : start + batch_size], dtype=torch.float32)
        diff = bx - base
        interp = (base.unsqueeze(0) + alphas * diff.unsqueeze(0)).detach().requires_grad_(True)
        out = model(interp.reshape(-1, bx.shape[1])).sum()
        grads = torch.autograd.grad(out, interp)[0]
        avg_grad = grads.mean(dim=0)
        chunks.append((diff * avg_grad).detach().numpy().astype("float32"))
    return np.vstack(chunks)


def compute_expected_gradients_mc(
    model: BikeRentalDNN,
    bx: torch.Tensor,
    train_t: torch.Tensor,
    n_samples: int = 4,
    generator: torch.Generator | None = None,
    create_graph: bool = True,
) -> torch.Tensor:
    """Monte Carlo Expected Gradients E_{x'~train, alpha~U(0,1)}[(x - x') * grad f(x' + alpha*(x - x'))]."""
    bs, n_features = bx.shape
    idx = torch.randint(0, len(train_t), (bs, n_samples), generator=generator)
    ref = train_t[idx]
    alpha = torch.rand((bs, n_samples, 1), generator=generator, dtype=bx.dtype)
    diff = bx.unsqueeze(1) - ref
    interp = (ref + alpha * diff).detach().requires_grad_(True)
    out = model(interp.reshape(-1, n_features)).sum()
    grads = torch.autograd.grad(out, interp, create_graph=create_graph)[0]
    return (diff * grads).mean(dim=1)


def compute_expected_gradients(
    model: BikeRentalDNN,
    X_np: np.ndarray,
    train_np: np.ndarray,
    n_samples: int = 64,
    batch_size: int = 512,
    seed: int = 42,
) -> np.ndarray:
    """Compute Expected Gradients attributions against random training references in batches."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    train_t = torch.tensor(train_np, dtype=torch.float32)

    chunks = []
    for start in range(0, len(X_np), batch_size):
        bx = torch.tensor(X_np[start : start + batch_size], dtype=torch.float32)
        eg = compute_expected_gradients_mc(
            model, bx, train_t, n_samples=n_samples, generator=gen, create_graph=False
        )
        chunks.append(eg.detach().numpy().astype("float32"))
    return np.vstack(chunks)


def relative_hybrid_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    beta: float = 0.10,
    mse_weight: float = 1.5e-4,
) -> torch.Tensor:
    """Combine Smooth-L1 relative error (MAPE-aligned) with small MSE stabilization."""
    rel_err = (preds - targets) / torch.clamp(targets, min=1.0)
    return F.smooth_l1_loss(rel_err, torch.zeros_like(rel_err), beta=beta) + mse_weight * F.mse_loss(preds, targets)


def _activation_local_derivative(act_mod: nn.Module, z: torch.Tensor) -> torch.Tensor:
    if isinstance(act_mod, nn.ReLU):
        return (z > 0).to(z.dtype)
    if isinstance(act_mod, nn.ELU):
        alpha = getattr(act_mod, "alpha", 1.0)
        return torch.where(z > 0, torch.ones_like(z), alpha * torch.exp(torch.clamp(z, max=20.0)))
    if isinstance(act_mod, nn.Tanh):
        return 1.0 - torch.tanh(z) ** 2
    raise ValueError(f"Unsupported activation module for DeepLIFT: {type(act_mod).__name__}")


def compute_deeplift_rescale(model: BikeRentalDNN, x: torch.Tensor, bg: torch.Tensor) -> torch.Tensor:
    """Differentiable DeepLIFT Rescale attributions matching shap.DeepExplainer for sequential MLPs."""
    modules = [m for m in model.net if not isinstance(m, nn.Dropout)]
    pairs = []
    hx, hb = x, bg
    for mod in modules:
        if isinstance(mod, nn.Linear):
            hx, hb = mod(hx), mod(hb)
            pairs.append(("linear", mod, None, None, None, None))
        else:
            ax, ab = mod(hx), mod(hb)
            pairs.append(("act", mod, hx, ax, hb, ab))
            hx, hb = ax, ab

    if not pairs or pairs[-1][0] != "linear":
        raise ValueError("Expected model.net to end with an nn.Linear output layer.")

    out_linear = pairs[-1][1]
    batch_size, bg_size = x.shape[0], bg.shape[0]
    mult = out_linear.weight.view(1, 1, -1).expand(batch_size, bg_size, -1)

    for kind, mod, zx, ax, zb, ab in reversed(pairs[:-1]):
        if kind == "act":
            zx_u, ax_u = zx.unsqueeze(1), ax.unsqueeze(1)
            zb_u, ab_u = zb.unsqueeze(0), ab.unsqueeze(0)
            dz = zx_u - zb_u
            da = ax_u - ab_u
            mask = dz.abs() > 1e-6
            dz_safe = torch.where(mask, dz, torch.ones_like(dz))
            act_mult = torch.where(mask, da / dz_safe, _activation_local_derivative(mod, zx_u))
            mult = mult * act_mult
        else:
            mult = mult @ mod.weight

    return ((x.unsqueeze(1) - bg.unsqueeze(0)) * mult).mean(dim=1)


def compute_deeplift_attributions(
    model: BikeRentalDNN,
    X_np: np.ndarray,
    baseline_np: np.ndarray,
    batch_size: int = 1024,
) -> np.ndarray:
    """Compute exact DeepLIFT Rescale attributions against a reference baseline."""
    model.eval()
    base = torch.tensor(baseline_np.reshape(1, -1), dtype=torch.float32)

    chunks = []
    with torch.no_grad():
        for start in range(0, len(X_np), batch_size):
            bx = torch.tensor(X_np[start : start + batch_size], dtype=torch.float32)
            chunks.append(compute_deeplift_rescale(model, bx, base).numpy().astype("float32"))

    return np.vstack(chunks)


def save_and_plot_attribution_histograms(
    raw_attr: np.ndarray,
    encoded_names: list[str],
    feature_groups: dict[str, list[str]],
    method_label: str,
    csv_filename: str,
    plot_filename: str,
    color: str = "steelblue",
    output_dir: Path = OUTPUTS_DIR,
    bounds: dict[str, tuple[float, float]] | None = None,
    group_mode: str = "sum",
) -> pd.DataFrame:
    """Group cyclical attributions, save full dataset CSV, and plot per-feature histograms."""
    import matplotlib.pyplot as plt

    if group_mode == "l2_cyclical":
        grouped_attr, logical_names = group_input_gradients(raw_attr, encoded_names, feature_groups)
    else:
        grouped_attr, logical_names = group_shap_values(raw_attr, encoded_names, feature_groups)
    attr_df = pd.DataFrame(grouped_attr, columns=logical_names)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / csv_filename
    attr_df.to_csv(csv_path, index=False)
    print(f"Saved {method_label} attributions ({attr_df.shape[0]} rows x {attr_df.shape[1]} features) -> {csv_path}")

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, feat in zip(axes.ravel(), logical_names):
        vals = attr_df[feat].to_numpy()
        ax.hist(vals, bins=40, color=color, alpha=0.82, edgecolor="white", linewidth=0.4)
        ax.axvline(0.0, color="crimson", linestyle="--", linewidth=1.0)
        if bounds is not None and feat in bounds:
            lo, hi = bounds[feat]
            ax.axvline(lo, color="black", linestyle=":", linewidth=1.1)
            ax.axvline(hi, color="black", linestyle=":", linewidth=1.1)
        ax.set_title(feat, fontsize=11)
        ax.set_xlabel("Attribution")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.25)

    fig.suptitle(f"{method_label} Feature Attribution Histograms (All {len(attr_df)} Samples)", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / plot_filename, dpi=150, bbox_inches="tight")
    plt.show()
    return attr_df
