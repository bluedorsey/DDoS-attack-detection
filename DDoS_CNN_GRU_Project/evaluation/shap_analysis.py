# Explainability with SHAP. GradientExplainer works directly on the Keras
# graph, so the attributions reflect the ACTUAL trained network (gates,
# multi-scale convs and dual attention included), not a surrogate.

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visualization.figures import save_fig


def compute_shap(model, X_background, X_sample):
    """Returns SHAP values shaped (n_samples, n_features)."""
    import shap
    explainer = shap.GradientExplainer(model, X_background)
    values = explainer.shap_values(X_sample)
    if isinstance(values, list):  # single-output models come back as [array]
        values = values[0]
    return np.asarray(values).reshape(len(X_sample), -1)


def shap_report(model, X_background, X_sample, y_sample, feature_names,
                figures_dir, prefix, gate_model=None):
    """Global + local SHAP artifacts for one model. If gate_model is given
    (ADFG variants), also correlates SHAP importance with the learned gate
    weights — the check that the gate agrees with post-hoc attribution.

    Returns the feature-importance ranking as {feature: mean_abs_shap}."""
    import shap
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    sv = compute_shap(model, X_background, X_sample)
    X2d = X_sample.reshape(len(X_sample), -1)

    # --- global: beeswarm summary + bar ranking --------------------------
    shap.summary_plot(sv, X2d, feature_names=feature_names, show=False)
    save_fig(plt.gcf(), figures_dir / f"{prefix}_shap_summary")

    order = np.argsort(np.abs(sv).mean(axis=0))[::-1]
    importance = {feature_names[i]: float(np.abs(sv).mean(axis=0)[i]) for i in order}
    fig, ax = plt.subplots(figsize=(8, 6))
    top = list(importance.items())[:15][::-1]
    ax.barh([k for k, _ in top], [v for _, v in top], color="#4c72b0")
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(f"{prefix} — feature importance ranking")
    save_fig(fig, figures_dir / f"{prefix}_shap_importance")

    # --- decision plot (global view of many samples) ---------------------
    base = float(model.predict(X_background, verbose=0).mean())
    shap.decision_plot(base, sv[:50], feature_names=list(feature_names), show=False)
    save_fig(plt.gcf(), figures_dir / f"{prefix}_shap_decision")

    # --- local: one force plot per class ---------------------------------
    for cls, cls_name in [(0, "benign"), (1, "attack")]:
        idx = np.where(y_sample == cls)[0]
        if not len(idx):
            continue
        i = int(idx[0])
        shap.force_plot(base, sv[i], X2d[i], feature_names=list(feature_names),
                        matplotlib=True, show=False)
        save_fig(plt.gcf(), figures_dir / f"{prefix}_shap_force_{cls_name}")

    # --- SHAP vs the Adaptive Feature Gate -------------------------------
    if gate_model is not None:
        gates = gate_model.predict(X_sample, verbose=0)      # (n, F)
        mean_gate = gates.mean(axis=0)
        mean_shap = np.abs(sv).mean(axis=0)
        r = float(np.corrcoef(mean_gate, mean_shap)[0, 1])
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(mean_gate, mean_shap, color="#4c72b0")
        for i, n in enumerate(feature_names):
            ax.annotate(n, (mean_gate[i], mean_shap[i]), fontsize=6, alpha=0.8)
        ax.set_xlabel("mean ADFG gate weight")
        ax.set_ylabel("mean |SHAP value|")
        ax.set_title(f"Gate vs SHAP agreement (Pearson r = {r:.3f})")
        save_fig(fig, figures_dir / f"{prefix}_gate_vs_shap")
        importance["_gate_shap_pearson_r"] = r

    return importance
