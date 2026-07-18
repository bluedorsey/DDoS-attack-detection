# Data pipeline: raw SDN traffic CSV -> clean, balanced, scaled 3D tensors.
#
# One deliberate deviation from the 2020 paper: we split BEFORE applying SMOTE
# and BEFORE fitting the scaler. Doing either on the full dataset leaks test
# information into training (SMOTE interpolates new points from test-set
# neighbours, the scaler learns test-set statistics), which quietly inflates
# the final metrics. Our test set stays 100% real, untouched traffic.

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; the notebook re-enables inline display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# These columns identify a flow rather than describe its behaviour. Keeping
# them would just teach the model "attacks come from 10.0.0.x on switch 1",
# which won't survive contact with any other network.
ID_COLUMNS = ["dt", "switch", "src", "dst"]


def load_and_clean(csv_path):
    """Load the SDN dataset (csv or zip), drop IDs/duplicates/NaNs, encode Protocol.

    Returns the cleaned dataframe plus a stats dict we persist later so every
    run documents exactly what got thrown away.
    """
    # pandas reads .zip transparently, so the raw file never needs unpacking
    df = pd.read_csv(csv_path)

    stats = {
        "raw_rows": len(df),
        "raw_columns": len(df.columns),
        "missing_per_column": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
        "duplicate_rows": int(df.duplicated().sum()),
    }

    # Drop true duplicate records first (while IDs are still present), THEN
    # drop the ID columns — otherwise distinct flows that merely share feature
    # values would get collapsed too.
    df = df.drop_duplicates()
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])
    df = df.dropna()

    # Protocol (TCP/UDP/ICMP) is the one categorical feature — one-hot it so
    # the network doesn't read an arbitrary integer encoding as an ordering.
    if "Protocol" in df.columns:
        df = pd.get_dummies(df, columns=["Protocol"], dtype=np.float32)

    stats["clean_rows"] = len(df)
    stats["dropped_rows"] = stats["raw_rows"] - len(df)
    stats["class_counts_clean"] = {str(k): int(v) for k, v in df["label"].value_counts().items()}
    return df, stats


def run_eda(df, figures_dir, logs_dir):
    """Dataset-level analysis, saved before any model ever sees the data."""
    figures_dir, logs_dir = Path(figures_dir), Path(logs_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Class distribution — this is the plot that justifies SMOTE's existence
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["label"].value_counts().sort_index()
    ax.bar(["Benign (0)", "Attack (1)"], counts.values, color=["#4c72b0", "#c44e52"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set_ylabel("Flows")
    ax.set_title("Class distribution (after cleaning)")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # Correlation heatmap — highly correlated feature clusters (byte counts vs
    # packet counts etc.) explain why the Conv1D layer has local patterns to find
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0,
                annot=False, ax=ax)
    ax.set_title("Feature correlation")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_feature_correlation.png", dpi=150)
    plt.close(fig)

    # Per-feature summary table for the report
    df.describe().T.to_csv(logs_dir / "eda_feature_stats.csv")


def prepare_data(df, logs_dir, stats=None, test_size=0.2, seed=42,
                 return_raw=False):
    """Split -> feature-quality checks (train only) -> SMOTE(train only) ->
    scale -> reshape to 3D.

    Returns everything the notebook needs downstream, including feature names
    so the attention analysis can label what the model looked at. With
    return_raw=True, also returns {"X_train_raw", "y_train_raw"} — the
    pre-SMOTE, pre-scaling training split that K-fold CV needs so each fold
    can re-fit SMOTE/scaler without cross-fold leakage.
    """
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    y = df["label"].astype(np.float32).values
    X_df = df.drop(columns=["label"])
    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # Feature-quality checks, decided on the TRAINING split only so the test
    # set never influences feature selection.
    tr = pd.DataFrame(X_train, columns=feature_names)
    constant = [c for c in tr.columns if tr[c].nunique() <= 1]
    corr = tr.drop(columns=constant).corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    redundant = [c for c in upper.columns if (upper[c] > 0.995).any()]
    # IQR outlier tally is reported, not acted on — extreme rates/counts ARE
    # the attack signature here, deleting them would delete the signal.
    q1, q3 = tr.quantile(0.25), tr.quantile(0.75)
    iqr_mask = (tr < q1 - 1.5 * (q3 - q1)) | (tr > q3 + 1.5 * (q3 - q1))
    outlier_counts = {c: int(n) for c, n in iqr_mask.sum().items() if n > 0}

    dropped = constant + redundant
    if dropped:
        keep = [c for c in feature_names if c not in dropped]
        keep_idx = [feature_names.index(c) for c in keep]
        X_train, X_test = X_train[:, keep_idx], X_test[:, keep_idx]
        feature_names = keep

    X_train_raw, y_train_raw = X_train.copy(), y_train.copy()

    balance_before = {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}

    # SMOTE only touches the training set — it interpolates synthetic minority
    # samples between real neighbours until both classes are equal in size.
    X_train, y_train = SMOTE(random_state=seed).fit_resample(X_train, y_train)
    balance_after = {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}

    # Network traffic values span wildly different ranges (bytes in the
    # millions, rates near zero). Scale to zero mean / unit variance so no
    # single feature dominates the gradients. Fit on train only.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    # Conv1D/GRU want 3D input. We treat the FEATURES as the sequence axis:
    # (samples, n_features, 1). The spec's alternative — (samples, 1, features)
    # — gives the CNN a sequence of length 1, which MaxPooling would collapse
    # to nothing. With features-as-sequence, Conv1D scans across neighbouring
    # features and the GRU/Attention get a real axis to work over.
    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    all_stats = dict(stats or {})
    all_stats.update({
        "seed": seed,
        "test_size": test_size,
        "constant_features_dropped": constant,
        "redundant_features_dropped": redundant,
        "iqr_outlier_counts_train": outlier_counts,
        "train_class_balance_before_smote": balance_before,
        "train_class_balance_after_smote": balance_after,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "n_features": len(feature_names),
        "feature_names": feature_names,
    })
    with open(logs_dir / "preprocessing_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2)

    # Persist the fitted scaler so a deployed model can reproduce the exact
    # same transform (part of the reproducibility artifact set).
    try:
        import joblib
        joblib.dump(scaler, logs_dir / "scaler.joblib")
    except ImportError:
        pass

    if return_raw:
        return (X_train, X_test, y_train, y_test, feature_names, scaler,
                {"X_train_raw": X_train_raw, "y_train_raw": y_train_raw})
    return X_train, X_test, y_train, y_test, feature_names, scaler
