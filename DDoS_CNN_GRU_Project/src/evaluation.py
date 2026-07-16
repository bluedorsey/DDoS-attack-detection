# Evaluation: every metric and plot the report needs, generated and saved
# automatically per model, plus a head-to-head comparison at the end.
# Filenames are prefixed with the model name so runs never overwrite each other.

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _save(fig, figures_dir, filename):
    fig.tight_layout()
    fig.savefig(Path(figures_dir) / filename, dpi=150)
    plt.close(fig)


def plot_training_history(history, name, figures_dir):
    """Train vs validation loss/accuracy — the first place overfitting shows up."""
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(h[metric], label=f"train {metric}")
        ax.plot(h[f"val_{metric}"], label=f"val {metric}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"{name} — training history")
    _save(fig, figures_dir, f"{name}_training_history.png")


def evaluate_model(model, X_test, y_test, history, figures_dir, logs_dir,
                   train_time=None, feature_names=None):
    """Full test-set evaluation for one model. Returns a results dict that
    also carries y_prob so compare_models() can overlay ROC curves later."""
    figures_dir, logs_dir = Path(figures_dir), Path(logs_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    name = model.name

    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # --- metrics ---------------------------------------------------------
    report = classification_report(
        y_test, y_pred, target_names=["Benign", "Attack"], output_dict=True
    )
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": report["Attack"]["precision"],
        "recall": report["Attack"]["recall"],
        "f1": report["Attack"]["f1-score"],
        "roc_auc": roc_auc_score(y_test, y_prob),
        "avg_precision": average_precision_score(y_test, y_prob),
        "train_time_sec": train_time,
        "classification_report": report,
    }
    with open(logs_dir / f"{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(classification_report(y_test, y_pred, target_names=["Benign", "Attack"]))

    #  plots 
    if history is not None:
        plot_training_history(history, name, figures_dir)

    # Confusion matrix, raw and normalised. The normalised one is what
    # matters for a security tool: the top-right cell is the false-alarm
    # rate, the bottom-left is the attacks we let through.
    cm = confusion_matrix(y_test, y_pred)
    for normalised in (False, True):
        data = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalised else cm
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(data, annot=True, fmt=".2%" if normalised else "d",
                    cmap="Blues", cbar=False,
                    xticklabels=["Benign", "Attack"],
                    yticklabels=["Benign", "Attack"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        suffix = "normalized" if normalised else "raw"
        ax.set_title(f"{name} — confusion matrix ({suffix})")
        _save(fig, figures_dir, f"{name}_confusion_matrix_{suffix}.png")

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{name} — ROC curve")
    ax.legend()
    _save(fig, figures_dir, f"{name}_roc_curve.png")

    # Precision-Recall
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, label=f"AP = {metrics['avg_precision']:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{name} — Precision-Recall curve")
    ax.legend()
    _save(fig, figures_dir, f"{name}_pr_curve.png")

    # Confidence histogram — a healthy model pushes correct predictions to
    # the extremes; mistakes clustered near 0.5 mean it "knew" it was unsure.
    correct = y_prob[y_pred == y_test]
    wrong = y_prob[y_pred != y_test]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(correct, bins=50, alpha=0.6, label=f"correct (n={len(correct):,})")
    ax.hist(wrong, bins=50, alpha=0.6, label=f"misclassified (n={len(wrong):,})")
    ax.set_xlabel("Predicted attack probability")
    ax.set_ylabel("Count")
    ax.set_yscale("log")  # correct predictions dwarf mistakes; log keeps both visible
    ax.set_title(f"{name} — confidence distribution")
    ax.legend()
    _save(fig, figures_dir, f"{name}_confidence_histogram.png")

    # Error analysis: dump every misclassified sample (scaled features +
    # confidence) so someone can eyeball WHAT kind of traffic fools the model.
    wrong_idx = np.where(y_pred != y_test)[0]
    err = pd.DataFrame(
        X_test[wrong_idx].squeeze(-1),
        columns=feature_names if feature_names else None,
    )
    err.insert(0, "true_label", y_test[wrong_idx])
    err.insert(1, "predicted_prob", y_prob[wrong_idx])
    err.to_csv(logs_dir / f"{name}_misclassified.csv", index=False)

    metrics["y_prob"] = y_prob  # not serialised; used by compare_models
    return metrics


def compare_models(results, y_test, figures_dir, logs_dir):
    """Head-to-head table + overlaid ROC. `results` is a list of dicts from
    evaluate_model(). This is the artifact that answers the project's core
    question: did attention actually help?"""
    figures_dir, logs_dir = Path(figures_dir), Path(logs_dir)

    rows = [{k: r[k] for k in
             ["model", "accuracy", "precision", "recall", "f1", "roc_auc",
              "avg_precision", "train_time_sec"]} for r in results]
    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(logs_dir / "model_comparison.csv")
    print(table.round(4).to_string())

    fig, ax = plt.subplots(figsize=(6, 5))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
        ax.plot(fpr, tpr, label=f"{r['model']} (AUC={r['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Baseline vs Attention — ROC comparison")
    ax.legend()
    _save(fig, figures_dir, "model_comparison_roc.png")

    return table
