# Framework smoke test: a tiny synthetic dataset through EVERY stage of the
# experiment runner — all 11 ablation variants, baselines, CV, Optuna,
# robustness, SHAP, figures. If any tensor wiring, leakage guard or file
# path is wrong, this fails in minutes instead of wasting a Colab run.
#
# Run:  python tests/test_framework.py

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_fake_csv(path, n=400, n_features=18, seed=0):
    """Synthetic data shaped like the real SDN CSV: ID columns, a Protocol
    column, a constant column and a redundant column to exercise the
    feature-quality checks, imbalanced labels so SMOTE has work to do."""
    rng = np.random.default_rng(seed)
    n_attack = n // 4
    X0 = rng.normal(0, 1, (n - n_attack, n_features))
    X1 = rng.normal(1.5, 1, (n_attack, n_features))
    df = pd.DataFrame(np.vstack([X0, X1]),
                      columns=[f"f{i}" for i in range(n_features)])
    df["f_const"] = 1.0
    df["f_redundant"] = df["f0"] * 1.0 + 1e-6  # corr ~ 1 with f0
    df["dt"] = np.arange(len(df))
    df["switch"] = 1
    df["src"] = "10.0.0.1"
    df["dst"] = "10.0.0.2"
    df["Protocol"] = rng.choice(["TCP", "UDP", "ICMP"], len(df))
    df["label"] = [0] * (n - n_attack) + [1] * n_attack
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.to_csv(path, index=False)


def main():
    tmp = Path(tempfile.mkdtemp())
    csv = tmp / "fake_sdn.csv"
    make_fake_csv(csv)

    # tiny config so the whole thing runs in minutes on CPU
    cfg = json.loads((ROOT / "config" / "default.json").read_text())
    cfg["train"].update({"epochs": 1, "batch_size": 32,
                         "early_stopping_patience": 1})
    cfg["hp"].update({"filters": 8, "gru_units": 8, "dense_units": 8})
    cfg.update({"kfold": 2, "optuna_trials": 2, "optuna_epochs": 1,
                "shap_background_size": 20, "shap_sample_size": 20})
    cfg_path = tmp / "test_config.json"
    cfg_path.write_text(json.dumps(cfg))

    run_dir = tmp / "run"
    sys.argv = ["run_experiment.py",
                "--stages", "prepare,optuna,train,ablation,baselines,cv,"
                            "robustness,shap,report",
                "--csv", str(csv), "--config", str(cfg_path),
                "--run-dir", str(run_dir)]
    from experiments.run_experiment import main as run_main
    run_main()

    # --- assertions on the artifacts the paper depends on -----------------
    results = run_dir / "results"
    prep = json.loads((run_dir / "logs" / "preprocessing_stats.json").read_text())
    assert "f_const" in prep["constant_features_dropped"], prep
    assert "f_redundant" in prep["redundant_features_dropped"], prep
    b = prep["train_class_balance_after_smote"]
    assert len(set(b.values())) == 1, f"SMOTE left classes unbalanced: {b}"

    ablation = pd.read_csv(results / "ablation_results.csv", index_col=0)
    assert len(ablation) == 11, ablation.index
    assert {"accuracy", "f1", "roc_auc", "mcc", "cohen_kappa", "fpr",
            "fnr"} <= set(ablation.columns)

    baselines = pd.read_csv(results / "baseline_comparison.csv", index_col=0)
    assert len(baselines) >= 11, baselines.index  # ML + DL + proposed

    cv = json.loads((results / "kfold_cv.json").read_text())
    assert len(cv["folds"]) == 2 and "f1" in cv["summary"]

    rob = pd.read_csv(results / "robustness.csv", index_col=0)
    assert "clean" in rob.index and len(rob) == 8

    comp = json.loads((results / "computational_report.json").read_text())
    assert comp["parameters"] > 0 and comp["throughput_samples_per_sec"] > 0

    shap_imp = json.loads((results / "shap_importance.json").read_text())
    assert "_gate_shap_pearson_r" in shap_imp
    assert (results / "shap_gate_comparison.csv").exists()

    assert json.loads((results / "optuna_best.json").read_text())["hp"]

    figures = list((run_dir / "figures").glob("*"))
    for stem in ["adfg_gate_heatmap", "dafm_temporal_attention_heatmap",
                 "ablation_comparison", "baseline_comparison",
                 "robustness_degradation", "ADF_MSDA_CGNet_shap_summary"]:
        for ext in ("png", "pdf", "svg"):
            assert (run_dir / "figures" / f"{stem}.{ext}").exists(), f"{stem}.{ext}"
    assert len(figures) > 30

    shutil.rmtree(tmp, ignore_errors=True)
    print("\nALL FRAMEWORK SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
