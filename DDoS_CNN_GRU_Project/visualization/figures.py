# Publication figure helpers. Every figure is exported as PNG + PDF + SVG
# (IEEE templates want vector formats; slides want PNG).

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

FORMATS = ("png", "pdf", "svg")


def save_fig(fig, path_stem):
    """Save one figure in all export formats and close it."""
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in FORMATS:
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gate_heatmap(gate_model, X, y, feature_names, figures_dir, sample_size=500,
                 seed=42):
    """ADFG visualization: per-flow gate heatmap + class-mean gate profile.
    Because gates are per-sample, the heatmap shows the gating is genuinely
    dynamic, and the class means show WHICH features it amplifies per class."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    gates = gate_model.predict(X[idx], verbose=0)  # (n, F)
    labels = y[idx]

    order = np.argsort(labels)  # group benign / attack rows for readability
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(gates[order], cmap="viridis", ax=ax,
                xticklabels=feature_names, yticklabels=False)
    ax.axhline((labels == 0).sum(), color="red", lw=1)
    ax.set_title("ADFG gate weights per flow (top: benign, bottom: attack)")
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    save_fig(fig, Path(figures_dir) / "adfg_gate_heatmap")

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(feature_names))
    w = 0.38
    for off, cls, nm, c in [(-w / 2, 0, "Benign", "#4c72b0"),
                            (w / 2, 1, "Attack", "#c44e52")]:
        ax.bar(x + off, gates[labels == cls].mean(axis=0), w, label=nm, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels(feature_names, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("mean gate weight")
    ax.set_title("ADFG learned feature importance by class")
    ax.legend()
    save_fig(fig, Path(figures_dir) / "adfg_feature_importance")


def dafm_heatmaps(aux, X, y, figures_dir, sample_size=500, seed=42):
    """DAFM visualization: temporal-attention and channel-attention profiles
    averaged per class."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    labels = y[idx]

    for key, xlabel in [("temporal_attention", "GRU time step"),
                        ("channel_attention", "GRU hidden channel")]:
        if key not in aux:
            continue
        w = aux[key].predict(X[idx], verbose=0)  # (n, T) or (n, U)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, cls, nm in zip(axes, [0, 1], ["Benign", "Attack"]):
            rows = w[labels == cls]
            ax.imshow(rows, aspect="auto", cmap="viridis", interpolation="nearest")
            ax.set_title(f"{key} — {nm}")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("sample")
        save_fig(fig, Path(figures_dir) / f"dafm_{key}_heatmap")

        fig, ax = plt.subplots(figsize=(8, 4))
        for cls, nm, c in [(0, "Benign", "#4c72b0"), (1, "Attack", "#c44e52")]:
            ax.plot(w[labels == cls].mean(axis=0), label=nm, color=c)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mean attention weight")
        ax.set_title(f"DAFM {key} — class-mean profile")
        ax.legend()
        save_fig(fig, Path(figures_dir) / f"dafm_{key}_profile")


def comparison_chart(df, metric_cols, path_stem, title):
    """Grouped bar chart across models — used for ablation and baselines."""
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(df)), 5))
    x = np.arange(len(df))
    w = 0.8 / len(metric_cols)
    for i, m in enumerate(metric_cols):
        ax.bar(x + i * w, df[m], w, label=m)
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels(df.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(min(0.9, df[metric_cols].min().min() - 0.02), 1.0)
    ax.set_title(title)
    ax.legend()
    save_fig(fig, path_stem)


def architecture_diagram(model, path_stem):
    """keras plot_model needs graphviz+pydot; skip quietly when absent."""
    try:
        from tensorflow.keras.utils import plot_model
        plot_model(model, to_file=f"{path_stem}.png", show_shapes=True,
                   show_layer_activations=True, dpi=200)
        return True
    except Exception as e:
        print(f"  architecture diagram skipped ({e})")
        return False
