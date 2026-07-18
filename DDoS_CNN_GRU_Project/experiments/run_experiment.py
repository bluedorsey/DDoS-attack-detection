# ADF-MSDA-CGNet experiment runner — the single entry point for every stage
# of the study. Each invocation creates a timestamped, self-contained run
# directory under experiments/ holding config, environment, seeds, metrics,
# predictions, checkpoints and figures.
#
#   python experiments/run_experiment.py --stages all
#   python experiments/run_experiment.py --stages prepare,train,robustness
#   python experiments/run_experiment.py --stages optuna --optuna-trials 50
#
# Stage order (when chained): prepare -> optuna -> train -> ablation ->
# baselines -> cv -> robustness -> shap -> report.

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.computational import computational_report
from evaluation.metrics import full_metrics
from evaluation.robustness import robustness_report
from models.dl_baselines import DL_BASELINES, build_dl_baseline
from models.factory import ABLATION_VARIANTS, MODEL_NAME, build_model, build_variant
from models.ml_baselines import fit_predict_ml, get_ml_baselines
from src.evaluation import evaluate_model
from src.preprocessing import load_and_clean, prepare_data, run_eda
from training.trainer import kfold_cv, maybe_enable_mixed_precision, train
from utils.repro import env_info, make_run_dir, save_json, set_global_seed
from visualization.figures import (architecture_diagram, comparison_chart,
                                   dafm_heatmaps, gate_heatmap)

ALL_STAGES = ["prepare", "optuna", "train", "ablation", "baselines", "cv",
              "robustness", "shap", "report"]
METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
               "mcc", "cohen_kappa", "balanced_accuracy", "fpr", "fnr"]


def _metrics_row(name, y_test, y_prob, train_time=None, params=None):
    m = full_metrics(y_test, y_prob)
    m.pop("confusion_matrix")
    return {"model": name, **m, "train_time_sec": train_time, "parameters": params}


def stage_prepare(state, cfg):
    print("== prepare ==")
    df, stats = load_and_clean(state["csv_path"])
    run_eda(df, state["run"] / "figures", state["run"] / "logs")
    (X_train, X_test, y_train, y_test, feats, scaler, raw) = prepare_data(
        df, state["run"] / "logs", stats=stats, test_size=cfg["test_size"],
        seed=cfg["seed"], return_raw=True)
    state.update(X_train=X_train, X_test=X_test, y_train=y_train,
                 y_test=y_test, feats=feats, raw=raw)
    print(f"  train {X_train.shape}, test {X_test.shape}, "
          f"{len(feats)} features")


def stage_optuna(state, cfg):
    print("== optuna ==")
    from optimization.optuna_search import run_search
    best_hp, best_cfg, study = run_search(
        state["X_train"], state["y_train"], state["run"] / "optuna",
        n_trials=cfg["optuna_trials"], epochs=cfg["optuna_epochs"],
        seed=cfg["seed"])
    cfg["hp"].update(best_hp)
    cfg["train"].update(best_cfg)
    save_json({"best_value": study.best_value, "hp": best_hp,
               "train": best_cfg}, state["run"] / "results" / "optuna_best.json")
    print(f"  best val_auc={study.best_value:.4f}")


def _train_and_eval(state, cfg, name, build):
    """Build, train and fully evaluate one Keras model. Returns (model, aux,
    metrics_row)."""
    import tensorflow as tf
    tf.keras.backend.clear_session()
    set_global_seed(cfg["seed"])
    model, aux = build()
    history, t = train(model, state["X_train"], state["y_train"], state["run"],
                       cfg=cfg["train"], verbose=2)
    model.save_weights(state["run"] / "checkpoints" / f"{name}.weights.h5")
    evaluate_model(model, state["X_test"], state["y_test"], history,
                   state["run"] / "figures", state["run"] / "logs",
                   train_time=t, feature_names=state["feats"])
    y_prob = model.predict(state["X_test"], verbose=0).ravel()
    row = _metrics_row(name, state["y_test"], y_prob, t, model.count_params())
    return model, aux, row


def stage_train(state, cfg):
    print(f"== train {MODEL_NAME} ==")
    model, aux, row = _train_and_eval(
        state, cfg, "ADF_MSDA_CGNet",
        lambda: build_model(state["X_train"].shape[1:], hp=cfg["hp"],
                            name="ADF_MSDA_CGNet"))
    state["model"], state["aux"] = model, aux

    y_prob = model.predict(state["X_test"], verbose=0).ravel()
    pd.DataFrame({"y_true": state["y_test"], "y_prob": y_prob,
                  "y_pred": (y_prob >= 0.5).astype(int)}).to_csv(
        state["run"] / "results" / "predictions.csv", index=False)
    save_json(row, state["run"] / "results" / "proposed_metrics.json")
    save_json(computational_report(model, state["X_test"], row["train_time_sec"]),
              state["run"] / "results" / "computational_report.json")

    figs = state["run"] / "figures"
    architecture_diagram(model, figs / "architecture")
    if "gate" in aux:
        gate_heatmap(aux["gate"], state["X_test"], state["y_test"],
                     state["feats"], figs)
    dafm_heatmaps(aux, state["X_test"], state["y_test"], figs)
    print(f"  {MODEL_NAME}: f1={row['f1']:.4f} auc={row['roc_auc']:.4f}")


def stage_ablation(state, cfg):
    print("== ablation ==")
    rows, comp_rows = [], []
    for name in ABLATION_VARIANTS:
        print(f"  training {name}")
        model, aux, row = _train_and_eval(
            state, cfg, name,
            lambda n=name: build_variant(n, state["X_train"].shape[1:],
                                         hp=cfg["hp"]))
        rows.append(row)
        comp_rows.append(computational_report(model, state["X_test"],
                                              row["train_time_sec"]))
        if name == "ADF_MSDA_CGNet":  # reuse the full model downstream
            state.setdefault("model", model)
            state.setdefault("aux", aux)

    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(state["run"] / "results" / "ablation_results.csv")
    pd.DataFrame(comp_rows).set_index("model").to_csv(
        state["run"] / "results" / "ablation_computational.csv")
    comparison_chart(df, ["accuracy", "f1", "roc_auc", "mcc"],
                     state["run"] / "figures" / "ablation_comparison",
                     f"Ablation study — module contributions ({MODEL_NAME})")
    # per-module contribution vs the plain CNN+GRU backbone
    base_f1 = df.loc["CNN_GRU", "f1"]
    df["f1_gain_vs_cnn_gru"] = df["f1"] - base_f1
    df[["f1", "f1_gain_vs_cnn_gru"]].to_csv(
        state["run"] / "results" / "module_contributions.csv")
    print(df[METRIC_COLS[:5]].round(4).to_string())


def stage_baselines(state, cfg):
    print("== baselines ==")
    rows = []
    X_tr2d = state["X_train"].squeeze(-1)
    X_te2d = state["X_test"].squeeze(-1)
    for name, clf in get_ml_baselines(cfg["seed"]).items():
        print(f"  training {name}")
        y_prob, t_train, _ = fit_predict_ml(clf, X_tr2d, state["y_train"], X_te2d)
        rows.append(_metrics_row(name, state["y_test"], y_prob, t_train))

    for kind in DL_BASELINES:
        print(f"  training {kind}")
        _, _, row = _train_and_eval(
            state, cfg, f"baseline_{kind}",
            lambda k=kind: (build_dl_baseline(k, state["X_train"].shape[1:]), {}))
        rows.append(row)

    if (state["run"] / "results" / "proposed_metrics.json").exists():
        rows.append(json.loads(
            (state["run"] / "results" / "proposed_metrics.json").read_text()))

    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(state["run"] / "results" / "baseline_comparison.csv")
    comparison_chart(df, ["accuracy", "f1", "roc_auc"],
                     state["run"] / "figures" / "baseline_comparison",
                     f"{MODEL_NAME} vs baselines")
    print(df[METRIC_COLS[:5]].round(4).to_string())


def stage_cv(state, cfg):
    print(f"== {cfg['kfold']}-fold cross-validation ==")
    result = kfold_cv(
        lambda shape: build_model(shape, hp=cfg["hp"], name="ADF_MSDA_CGNet"),
        state["raw"]["X_train_raw"], state["raw"]["y_train_raw"],
        state["run"] / "cv", k=cfg["kfold"], cfg=cfg["train"],
        seed=cfg["seed"])
    save_json(result, state["run"] / "results" / "kfold_cv.json")
    s = result["summary"]
    print(f"  f1 = {s['f1']['mean']:.4f} ± {s['f1']['std']:.4f}, "
          f"auc = {s['roc_auc']['mean']:.4f} ± {s['roc_auc']['std']:.4f}")


def _require_model(state, cfg):
    """Rebuild + load weights if the train stage didn't run in this process."""
    if "model" in state:
        return
    w = state["run"] / "checkpoints" / "ADF_MSDA_CGNet.weights.h5"
    if not w.exists():
        raise SystemExit("no trained model in this run — run the 'train' "
                         "stage first (same --run-dir)")
    model, aux = build_model(state["X_train"].shape[1:], hp=cfg["hp"],
                             name="ADF_MSDA_CGNet")
    model.load_weights(w)
    state["model"], state["aux"] = model, aux


def stage_robustness(state, cfg):
    print("== robustness ==")
    _require_model(state, cfg)
    df = robustness_report(state["model"], state["X_test"], state["y_test"],
                           seed=cfg["seed"])
    df.to_csv(state["run"] / "results" / "robustness.csv")

    from visualization.figures import save_fig
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    df.drop(index="clean")["accuracy_drop_pp"].plot.barh(ax=ax, color="#c44e52")
    ax.set_xlabel("accuracy drop vs clean (percentage points)")
    ax.set_title(f"{MODEL_NAME} — robustness to input perturbations")
    save_fig(fig, state["run"] / "figures" / "robustness_degradation")
    print(df[["accuracy", "f1", "accuracy_drop_pp"]].round(4).to_string())


def stage_shap(state, cfg):
    print("== shap ==")
    _require_model(state, cfg)
    from evaluation.shap_analysis import shap_report
    rng = np.random.default_rng(cfg["seed"])
    bg = state["X_train"][rng.choice(
        len(state["X_train"]),
        min(cfg["shap_background_size"], len(state["X_train"])), replace=False)]
    idx = rng.choice(len(state["X_test"]),
                     min(cfg["shap_sample_size"], len(state["X_test"])),
                     replace=False)
    Xs, ys = state["X_test"][idx], state["y_test"][idx]

    importance = shap_report(
        state["model"], bg, Xs, ys, state["feats"],
        state["run"] / "figures", "ADF_MSDA_CGNet",
        gate_model=state["aux"].get("gate"))
    save_json(importance, state["run"] / "results" / "shap_importance.json")

    # before/after-gating comparison: same architecture minus ADFG, if the
    # ablation stage left its weights behind
    w = state["run"] / "checkpoints" / "CNN_GRU_MSR_DAFM.weights.h5"
    if w.exists():
        nogate, _ = build_variant("CNN_GRU_MSR_DAFM",
                                  state["X_train"].shape[1:], hp=cfg["hp"])
        nogate.load_weights(w)
        imp_nogate = shap_report(nogate, bg, Xs, ys, state["feats"],
                                 state["run"] / "figures", "no_gate")
        pd.DataFrame({"with_gate": pd.Series(importance),
                      "without_gate": pd.Series(imp_nogate)}).to_csv(
            state["run"] / "results" / "shap_gate_comparison.csv")


def stage_report(state, cfg):
    print("== report ==")
    results = state["run"] / "results"
    summary = {"model_name": MODEL_NAME, "environment": env_info(),
               "config": cfg, "artifacts": sorted(
                   str(p.relative_to(state["run"]))
                   for p in state["run"].rglob("*") if p.is_file())}
    save_json(summary, results / "experiment_summary.json")
    print(f"  run directory: {state['run']}")
    print(f"  {len(summary['artifacts'])} artifacts")


STAGE_FN = {"prepare": stage_prepare, "optuna": stage_optuna,
            "train": stage_train, "ablation": stage_ablation,
            "baselines": stage_baselines, "cv": stage_cv,
            "robustness": stage_robustness, "shap": stage_shap,
            "report": stage_report}


def main():
    ap = argparse.ArgumentParser(description=f"{MODEL_NAME} experiment runner")
    ap.add_argument("--stages", default="all",
                    help=f"comma list from {ALL_STAGES}, or 'all' "
                         "(all excludes optuna; add it explicitly)")
    ap.add_argument("--csv", default=str(ROOT / "data" / "raw" / "dataset_sdn.csv.zip"))
    ap.add_argument("--config", default=str(ROOT / "config" / "default.json"))
    ap.add_argument("--run-dir", default=None,
                    help="reuse an existing run directory (resume)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--optuna-trials", type=int, default=None)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.optuna_trials:
        cfg["optuna_trials"] = args.optuna_trials

    stages = [s for s in ALL_STAGES if s != "optuna"] \
        if args.stages == "all" else args.stages.split(",")
    for s in stages:
        if s not in STAGE_FN:
            raise SystemExit(f"unknown stage '{s}' — choose from {ALL_STAGES}")

    set_global_seed(cfg["seed"])
    maybe_enable_mixed_precision(cfg["train"].get("mixed_precision", "auto"))

    run = Path(args.run_dir) if args.run_dir else make_run_dir(
        ROOT / "experiments", tag="_".join(stages[:2]))
    for sub in ["figures", "logs", "checkpoints", "results"]:
        (run / sub).mkdir(parents=True, exist_ok=True)
    state = {"run": run, "csv_path": args.csv}
    save_json({"config": cfg, "stages": stages, "environment": env_info()},
              run / "results" / "run_config.json")

    if "prepare" not in stages:  # every stage needs the data
        stages = ["prepare"] + stages
    for s in stages:
        STAGE_FN[s](state, cfg)
    print("\nDONE.")


if __name__ == "__main__":
    main()
