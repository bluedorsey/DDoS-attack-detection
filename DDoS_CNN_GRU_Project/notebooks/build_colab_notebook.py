# Regenerates notebooks/CNN_GRU_Colab_Standalone.ipynb from the REAL source
# files, so the standalone Colab notebook can never drift out of sync with
# the framework code. Rerun after any source edit:
#
#   python notebooks/build_colab_notebook.py

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "CNN_GRU_Colab_Standalone.ipynb"

# files embedded into the notebook as %%writefile cells, in this order
EMBEDDED_FILES = [
    "src/preprocessing.py",
    "src/evaluation.py",
    "modules/__init__.py",
    "modules/gating.py",
    "modules/msr_cnn.py",
    "modules/dafm.py",
    "models/__init__.py",
    "models/factory.py",
    "models/dl_baselines.py",
    "models/ml_baselines.py",
    "training/trainer.py",
    "evaluation/metrics.py",
    "evaluation/computational.py",
    "evaluation/robustness.py",
    "evaluation/shap_analysis.py",
    "optimization/optuna_search.py",
    "visualization/figures.py",
    "utils/repro.py",
    "experiments/run_experiment.py",
    "config/default.json",
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


def writefile_cell(rel_path):
    content = (ROOT / rel_path).read_text(encoding="utf-8")
    return code(f"%%writefile {rel_path}\n{content}")


cells = [
    md("""# ADF-MSDA-CGNet — DDoS Detection in SDN (Standalone Colab)

**A**daptive Dynamic Feature Gating + **M**ulti-**S**cale Residual CNN + **D**ual **A**ttention Fusion **CNN-GRU Net**work,
trained on the Kaggle *Aiken Kazin DDoS SDN dataset*.

This notebook is fully standalone: it downloads the dataset, writes the research framework
to the Colab VM as a Python package, then runs every stage of the study —
training, ablation (11 variants), 12 baselines, K-fold CV, robustness, SHAP explainability,
computational profiling — and displays every figure inline.

> Runtime: enable a GPU (`Runtime → Change runtime type → T4 GPU`).
> A full run takes a few hours; set `QUICK = True` below for a fast sanity pass first."""),

    code("""# Colab preinstalls tensorflow/pandas/sklearn/xgboost/lightgbm;
# add the rest (SMOTE, Optuna, SHAP, dataset download, model diagrams).
!pip -q install imbalanced-learn optuna shap kagglehub pydot"""),

    code("""import os
from pathlib import Path

# idempotent: safe to rerun this cell after the chdir below
PROJECT = Path.cwd() if Path.cwd().name == "ADF_MSDA_CGNet" \\
    else Path.cwd() / "ADF_MSDA_CGNet"
for sub in ["src", "modules", "models", "training", "evaluation",
            "optimization", "visualization", "utils", "config",
            "experiments", "data/raw"]:
    (PROJECT / sub).mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT)
print("project root:", PROJECT)"""),

    md("## 0. Get the dataset (auto-download from Kaggle)"),

    code("""import kagglehub

ds_dir = Path(kagglehub.dataset_download("aikenkazin/ddos-sdn-dataset"))
DATA_PATH = next(ds_dir.glob("*.csv"))
print("dataset:", DATA_PATH)"""),

    md("""## Framework code
Each cell below writes one module of the framework to disk. The package layout
mirrors the GitHub project (`modules/`, `models/`, `training/`, `evaluation/`,
`optimization/`, `visualization/`, `utils/`, `config/`, `experiments/`), so
everything that runs here runs identically outside Colab."""),
]

cells += [writefile_cell(f) for f in EMBEDDED_FILES]

cells += [
    md("""## 1. Configure the run

`QUICK = True` trains every model for 5 epochs with 3-fold CV — enough to verify the
pipeline end-to-end in well under an hour. Set it to `False` for the full
publication run (30-epoch budget with early stopping, 5-fold CV)."""),

    code("""import json, sys
sys.path.insert(0, str(PROJECT))

from experiments.run_experiment import (
    stage_prepare, stage_optuna, stage_train, stage_ablation, stage_baselines,
    stage_cv, stage_robustness, stage_shap, stage_report)
from training.trainer import maybe_enable_mixed_precision
from utils.repro import env_info, make_run_dir, save_json, set_global_seed

QUICK = True          # <-- flip to False for the full publication run
OPTUNA_TRIALS = 0     # <-- set e.g. 30 to run hyperparameter search first

cfg = json.loads((PROJECT / "config" / "default.json").read_text())
if QUICK:
    cfg["train"]["epochs"] = 5
    cfg["kfold"] = 3
cfg["optuna_trials"] = OPTUNA_TRIALS

set_global_seed(cfg["seed"])
print("mixed precision:", maybe_enable_mixed_precision(cfg["train"]["mixed_precision"]))

run = make_run_dir(PROJECT / "experiments", tag="colab")
state = {"run": run, "csv_path": str(DATA_PATH)}
save_json({"config": cfg, "environment": env_info()},
          run / "results" / "run_config.json")
print("run directory:", run)"""),

    code("""# inline figure viewer — every stage saves PNG+PDF+SVG under run/figures
import pandas as pd
from IPython.display import Image, display

def show(*stems):
    for s in stems:
        p = run / "figures" / f"{s}.png"
        display(Image(str(p))) if p.exists() else print("missing:", s)"""),

    md("""## 2. Data pipeline
Cleaning (duplicates, IDs, missing values), EDA, constant/redundant-feature detection,
stratified split → SMOTE (train only) → scaling (train-fit only) → 3D tensors.
The test set stays 100% real, untouched traffic — no leakage anywhere."""),

    code("""stage_prepare(state, cfg)
show("eda_class_distribution", "eda_feature_correlation")
print(json.dumps({k: v for k, v in json.loads(
    (run / "logs" / "preprocessing_stats.json").read_text()).items()
    if k != "feature_names"}, indent=2))"""),

    md("""## 3. (Optional) Hyperparameter optimization with Optuna
Searches learning rate, batch size, filters, CNN blocks, GRU units/layers, dropout,
weight decay, gate/attention dimensions, optimizer and scheduler. The study persists
to SQLite, so an interrupted search resumes. Skipped when `OPTUNA_TRIALS = 0`."""),

    code("""if cfg["optuna_trials"] > 0:
    stage_optuna(state, cfg)   # updates cfg with the best hp in place
else:
    print("skipped — set OPTUNA_TRIALS above to enable")"""),

    md("""## 4. Train ADF-MSDA-CGNet
The full proposed model: ADFG feature gate → 3-branch multi-scale residual CNN →
GRU → dual attention fusion. Cosine-annealed AdamW, label smoothing, gradient
clipping, early stopping, checkpointing, resume-safe."""),

    code("""stage_train(state, cfg)"""),

    code("""show("ADF_MSDA_CGNet_training_history",
     "ADF_MSDA_CGNet_confusion_matrix_normalized",
     "ADF_MSDA_CGNet_roc_curve",
     "ADF_MSDA_CGNet_pr_curve",
     "ADF_MSDA_CGNet_confidence_histogram")
print(json.dumps(json.loads(
    (run / "results" / "computational_report.json").read_text()), indent=2))"""),

    md("""### What the modules learned
ADFG gate weights per flow (is the gating genuinely dynamic?), the gate's per-class
feature importance, and the DAFM temporal/channel attention profiles."""),

    code("""show("adfg_gate_heatmap", "adfg_feature_importance",
     "dafm_temporal_attention_heatmap", "dafm_temporal_attention_profile",
     "dafm_channel_attention_heatmap", "dafm_channel_attention_profile",
     "architecture")"""),

    md("""## 5. Ablation study — 11 variants
CNN / GRU / CNN-GRU / +StdAtt / +ADFG / +MSR / +DAFM / all pairs / full model,
all trained with identical data, seeds and training loop. This is the table that
quantifies each module's contribution."""),

    code("""stage_ablation(state, cfg)
show("ablation_comparison")
display(pd.read_csv(run / "results" / "ablation_results.csv", index_col=0).round(4))
display(pd.read_csv(run / "results" / "module_contributions.csv", index_col=0).round(4))"""),

    md("""## 6. Baseline comparison — 12 models
Decision Tree, Random Forest, XGBoost, LightGBM, MLP, CNN, LSTM, BiLSTM, GRU,
CNN-LSTM, CNN-GRU, CNN-GRU-Attention (the original baseline) vs ADF-MSDA-CGNet —
identical preprocessing and splits."""),

    code("""stage_baselines(state, cfg)
show("baseline_comparison")
display(pd.read_csv(run / "results" / "baseline_comparison.csv", index_col=0).round(4))"""),

    md("""## 7. Stratified K-fold cross-validation
Folds are cut from the RAW training split; SMOTE and the scaler are re-fit inside
every fold, so fold validation data is never touched by resampling or scaling."""),

    code("""stage_cv(state, cfg)
print(json.dumps(json.loads(
    (run / "results" / "kfold_cv.json").read_text())["summary"], indent=2))"""),

    md("""## 8. Robustness analysis
Gaussian noise (0.1/0.25/0.5 σ), random feature perturbation, missing features,
input corruption, feature masking — and the resulting metric degradation."""),

    code("""stage_robustness(state, cfg)
show("robustness_degradation")
display(pd.read_csv(run / "results" / "robustness.csv", index_col=0).round(4))"""),

    md("""## 9. Explainability — SHAP
Global summary/importance/decision plots, local force plots for one benign and one
attack flow, and the check that matters for the paper: does post-hoc SHAP
attribution agree with what the ADFG gate learned during training?"""),

    code("""stage_shap(state, cfg)
show("ADF_MSDA_CGNet_shap_summary", "ADF_MSDA_CGNet_shap_importance",
     "ADF_MSDA_CGNet_shap_decision", "ADF_MSDA_CGNet_shap_force_benign",
     "ADF_MSDA_CGNet_shap_force_attack", "ADF_MSDA_CGNet_gate_vs_shap")
p = run / "results" / "shap_gate_comparison.csv"
if p.exists():
    display(pd.read_csv(p, index_col=0).round(4))"""),

    md("""## 10. Reproducibility report & download
Everything — config, seeds, environment, metrics, predictions, checkpoints,
Optuna study, figures in PNG/PDF/SVG — lives in the run directory. Zip and download it."""),

    code("""stage_report(state, cfg)

import shutil
from google.colab import files
archive = shutil.make_archive(str(PROJECT / run.name), "zip", run)
files.download(archive)"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {OUT} ({len(cells)} cells)")
