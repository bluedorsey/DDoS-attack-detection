# Robustness analysis: perturb the (already-scaled) test set in five
# realistic ways and measure how far the metrics fall. Features are standard-
# scaled, so noise levels are in units of feature standard deviations.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.metrics import full_metrics


def _perturbations(rng, X):
    """name -> perturbed copy of X (B, F, 1)."""
    n, f = X.shape[0], X.shape[1]
    out = {"clean": X}

    for sigma in (0.1, 0.25, 0.5):
        out[f"gaussian_noise_{sigma}"] = X + rng.normal(0, sigma, X.shape).astype(X.dtype)

    # random 20% of features per sample get heavy noise
    mask = rng.random((n, f, 1)) < 0.2
    out["random_feature_perturbation"] = np.where(
        mask, X + rng.normal(0, 1.0, X.shape).astype(X.dtype), X)

    # missing features: 10% of values imputed to the (scaled) mean, i.e. 0
    mask = rng.random((n, f, 1)) < 0.1
    out["missing_features_10pct"] = np.where(mask, 0.0, X).astype(X.dtype)

    # corruption: 5% of values replaced by extreme outliers
    mask = rng.random((n, f, 1)) < 0.05
    out["input_corruption_5pct"] = np.where(
        mask, rng.choice([-5.0, 5.0], size=X.shape), X).astype(X.dtype)

    # feature masking: the same 3 randomly chosen features zeroed for ALL
    # samples — simulates a collector that stopped exporting some fields
    masked = X.copy()
    masked[:, rng.choice(f, size=min(3, f), replace=False), :] = 0.0
    out["feature_masking_3features"] = masked
    return out


def robustness_report(model, X_test, y_test, seed=42):
    """Returns a DataFrame: one row per perturbation, metric columns plus
    degradation (accuracy drop vs clean, percentage points)."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, Xp in _perturbations(rng, X_test).items():
        m = full_metrics(y_test, model.predict(Xp, verbose=0).ravel())
        m.pop("confusion_matrix")
        rows.append({"perturbation": name, **m})
    df = pd.DataFrame(rows).set_index("perturbation")
    df["accuracy_drop_pp"] = (df.loc["clean", "accuracy"] - df["accuracy"]) * 100
    df["f1_drop_pp"] = (df.loc["clean", "f1"] - df["f1"]) * 100
    return df
