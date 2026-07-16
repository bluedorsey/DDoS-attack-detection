# Explainability: turn the attention scores into something a human can read,
# and write the reproducibility report that documents the whole run.

import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _position_labels(feature_names, seq_len):
    """After Conv1D(padding=same) + MaxPooling(2), the sequence axis is the
    feature axis halved: position i covers (roughly) features 2i and 2i+1.
    Label each attention position with the feature pair it summarises, so the
    plot reads in network terms instead of 'position 3'."""
    labels = []
    for i in range(seq_len):
        pair = feature_names[2 * i:2 * i + 2]
        labels.append("\n".join(pair) if pair else f"pos {i}")
    return labels


def plot_attention_analysis(score_model, X_test, y_test, feature_names,
                            figures_dir, sample_size=2000, seed=42):
    """The project's headline explainability artifact.

    Two views of the same scores:
    1. Full attention matrix (query x key), averaged per class — shows the
       structure of what attends to what.
    2. Mean attention RECEIVED per position, benign vs attack side by side —
       effectively a feature-importance chart, because our sequence axis IS
       the feature axis.
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # A random slice is plenty for stable averages; scoring all 20k test rows
    # just burns time for identical plots.
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_test), size=min(sample_size, len(X_test)), replace=False)
    scores = score_model.predict(X_test[idx], verbose=0)  # (n, T, T)
    labels = y_test[idx]
    seq_len = scores.shape[-1]
    pos_labels = _position_labels(feature_names, seq_len)

    # View 1: class-averaged attention matrices
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, cls, title in zip(axes, [0, 1], ["Benign", "Attack"]):
        mean_matrix = scores[labels == cls].mean(axis=0)
        sns.heatmap(mean_matrix, cmap="viridis", ax=ax,
                    xticklabels=pos_labels, yticklabels=pos_labels)
        ax.set_title(f"Mean attention — {title} flows")
        ax.tick_params(axis="x", labelsize=7, rotation=90)
        ax.tick_params(axis="y", labelsize=7, rotation=0)
    fig.suptitle("What the model attends to (query x key)")
    fig.tight_layout()
    fig.savefig(figures_dir / "attention_matrix_by_class.png", dpi=150)
    plt.close(fig)

    # View 2: attention received per position = de-facto feature importance
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.38
    x = np.arange(seq_len)
    for offset, cls, title, color in [(-width / 2, 0, "Benign", "#4c72b0"),
                                      (width / 2, 1, "Attack", "#c44e52")]:
        received = scores[labels == cls].mean(axis=(0, 1))  # avg over samples & queries
        ax.bar(x + offset, received, width, label=title, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(pos_labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Mean attention weight received")
    ax.set_title("Attention as feature importance — where the model looks per class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "attention_feature_importance.png", dpi=150)
    plt.close(fig)


def write_reproducibility_report(logs_dir, seed, csv_path, prep_stats_path,
                                 comparison_table=None, extra=None):
    """Everything someone needs to rerun this experiment and get the same
    numbers: environment, data fingerprint, config, and the final results."""
    import numpy, pandas, sklearn, imblearn  # local: versions only
    try:
        import tensorflow
        tf_version = tensorflow.__version__
    except ImportError:  # report still gets written on machines without TF
        tf_version = "not installed"

    logs_dir = Path(logs_dir)
    csv_path = Path(csv_path)
    md5 = hashlib.md5(csv_path.read_bytes()).hexdigest()

    lines = [
        "REPRODUCIBILITY REPORT",
        "=" * 50,
        f"python:            {sys.version.split()[0]} ({platform.platform()})",
        f"tensorflow:        {tf_version}",
        f"numpy:             {numpy.__version__}",
        f"pandas:            {pandas.__version__}",
        f"scikit-learn:      {sklearn.__version__}",
        f"imbalanced-learn:  {imblearn.__version__}",
        "",
        f"global seed:       {seed}",
        f"dataset file:      {csv_path.name}",
        f"dataset md5:       {md5}",
        "",
        "PREPROCESSING",
        "-" * 50,
        Path(prep_stats_path).read_text(),
    ]
    if comparison_table is not None:
        lines += ["FINAL RESULTS", "-" * 50, comparison_table.round(4).to_string(), ""]
    if extra:
        lines += ["NOTES", "-" * 50, json.dumps(extra, indent=2)]

    report = "\n".join(lines)
    (logs_dir / "reproducibility_report.txt").write_text(report)
    print(report)
