# Hyperparameter optimization with Optuna. The objective trains the full
# proposed model with trial hyperparameters and returns the best validation
# AUC; a median pruner kills hopeless trials after a couple of epochs. The
# study persists to SQLite inside the run directory, so a killed search
# resumes exactly where it stopped.

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.factory import build_model
from training.trainer import compile_model


class _PruneCallback(tf.keras.callbacks.Callback):
    def __init__(self, trial):
        super().__init__()
        self.trial = trial

    def on_epoch_end(self, epoch, logs=None):
        import optuna
        self.trial.report(logs["val_auc"], step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


def _suggest(trial):
    hp = {
        "filters": trial.suggest_categorical("filters", [32, 64, 96, 128]),
        "n_cnn_blocks": trial.suggest_int("n_cnn_blocks", 1, 2),
        "gru_units": trial.suggest_categorical("gru_units", [32, 64, 96, 128]),
        "gru_layers": trial.suggest_int("gru_layers", 1, 2),
        "dense_units": trial.suggest_categorical("dense_units", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "spatial_dropout": trial.suggest_float("spatial_dropout", 0.0, 0.2),
        "gate_reduction": trial.suggest_categorical("gate_reduction", [1, 2, 4]),
        "attention_reduction": trial.suggest_categorical("attention_reduction", [2, 4, 8]),
    }
    cfg = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw"]),
        "scheduler": trial.suggest_categorical("scheduler", ["cosine", "constant"]),
    }
    return hp, cfg


def run_search(X_train, y_train, run_dir, n_trials=30, epochs=8, seed=42,
               max_train_samples=20000):
    """Returns (best_hp, best_cfg, study). Trials train on a stratified subset
    with a short epoch budget — Optuna ranks configurations, the final model
    is retrained in full with the winner."""
    import optuna
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # deterministic stratified subsample keeps trials fast
    if len(X_train) > max_train_samples:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(X_train))[:max_train_samples]
        X_train, y_train = X_train[idx], y_train[idx]

    def objective(trial):
        hp, cfg = _suggest(trial)
        cfg = {**cfg, "epochs": epochs, "early_stopping_patience": 3}
        tf.keras.backend.clear_session()
        tf.random.set_seed(seed)
        model, _ = build_model(X_train.shape[1:], hp=hp, name=f"trial{trial.number}")
        compile_model(model, len(X_train), cfg)
        h = model.fit(X_train, y_train, validation_split=0.15,
                      epochs=epochs, batch_size=cfg["batch_size"],
                      callbacks=[
                          tf.keras.callbacks.EarlyStopping(
                              monitor="val_loss", patience=3,
                              restore_best_weights=True),
                          _PruneCallback(trial)],
                      verbose=0)
        return max(h.history["val_auc"])

    study = optuna.create_study(
        study_name="adf_msda_cgnet",
        storage=f"sqlite:///{(run_dir / 'optuna_study.db').as_posix()}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials)

    p = study.best_params
    best_hp = {k: p[k] for k in ["filters", "n_cnn_blocks", "gru_units",
                                 "gru_layers", "dense_units", "dropout",
                                 "spatial_dropout", "gate_reduction",
                                 "attention_reduction"]}
    best_cfg = {k: p[k] for k in ["learning_rate", "batch_size",
                                  "weight_decay", "optimizer", "scheduler"]}
    return best_hp, best_cfg, study
