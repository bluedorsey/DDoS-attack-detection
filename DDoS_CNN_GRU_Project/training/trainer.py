# Training engine shared by the proposed model, every ablation variant and
# every DL baseline: identical optimizer, schedule, regularisation and
# callbacks, so any metric difference between two models is architecture.

import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.metrics import full_metrics

DEFAULT_TRAIN = {
    "epochs": 30,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "optimizer": "adamw",          # adam | adamw
    "scheduler": "cosine",         # cosine | constant
    "label_smoothing": 0.05,
    "clipnorm": 1.0,
    "early_stopping_patience": 5,
    "validation_split": 0.1,
    "mixed_precision": "auto",     # auto = only when a GPU is present
}


def maybe_enable_mixed_precision(setting="auto"):
    """float16 compute on GPU roughly halves memory and speeds up training;
    on CPU it just slows things down, so 'auto' checks for a GPU first."""
    if setting is True or (setting == "auto" and tf.config.list_physical_devices("GPU")):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        return True
    return False


def detect_class_weight(y_train, threshold=1.5):
    """Balanced class weights, but only when imbalance actually exists —
    after SMOTE the classes are equal and weighting is a no-op we skip."""
    classes, counts = np.unique(y_train, return_counts=True)
    if counts.max() / counts.min() < threshold:
        return None
    total = counts.sum()
    return {int(c): total / (len(classes) * n) for c, n in zip(classes, counts)}


def compile_model(model, n_train_samples, cfg=None):
    cfg = {**DEFAULT_TRAIN, **(cfg or {})}
    lr = cfg["learning_rate"]
    if cfg["scheduler"] == "cosine":
        steps = max(1, n_train_samples // cfg["batch_size"]) * cfg["epochs"]
        lr = tf.keras.optimizers.schedules.CosineDecay(cfg["learning_rate"], steps)

    if cfg["optimizer"] == "adamw":
        opt = tf.keras.optimizers.AdamW(
            learning_rate=lr, weight_decay=cfg["weight_decay"],
            clipnorm=cfg["clipnorm"])
    else:
        opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=cfg["clipnorm"])

    model.compile(
        optimizer=opt,
        loss=tf.keras.losses.BinaryCrossentropy(
            label_smoothing=cfg["label_smoothing"]),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def train(model, X_train, y_train, run_dir, cfg=None, verbose=1,
          extra_callbacks=None):
    """Compile + fit with the standard callback stack. BackupAndRestore makes
    an interrupted run resume from the last finished epoch on re-execution.

    Returns (history, wall_clock_seconds)."""
    cfg = {**DEFAULT_TRAIN, **(cfg or {})}
    run_dir = Path(run_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    compile_model(model, len(X_train), cfg)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg["early_stopping_patience"],
            restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            str(run_dir / "checkpoints" / f"{model.name}_best.keras"),
            monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.BackupAndRestore(
            str(run_dir / "checkpoints" / f"{model.name}_backup")),
        tf.keras.callbacks.CSVLogger(
            str(run_dir / "logs" / f"{model.name}_history.csv")),
    ] + (extra_callbacks or [])

    start = time.time()
    history = model.fit(
        X_train, y_train,
        validation_split=cfg["validation_split"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        class_weight=detect_class_weight(y_train),
        callbacks=callbacks,
        verbose=verbose,
    )
    return history, time.time() - start


def kfold_cv(build_fn, X_raw, y_raw, run_dir, k=5, cfg=None, seed=42, verbose=0):
    """Stratified K-fold on the RAW (un-SMOTEd, un-scaled) training data.
    SMOTE and the scaler are re-fit inside every fold on that fold's training
    portion only — the fold's validation data stays real and unseen, the same
    leakage rule the main pipeline follows.

    Returns a dict: per-fold metric rows + mean/std summary."""
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    rows = []
    for fold, (tr, va) in enumerate(skf.split(X_raw, y_raw), start=1):
        X_tr, y_tr = SMOTE(random_state=seed).fit_resample(X_raw[tr], y_raw[tr])
        scaler = StandardScaler().fit(X_tr)
        X_tr = scaler.transform(X_tr).astype(np.float32)[..., np.newaxis]
        X_va = scaler.transform(X_raw[va]).astype(np.float32)[..., np.newaxis]

        tf.keras.backend.clear_session()
        model, _ = build_fn(X_tr.shape[1:])
        model._name = f"{model.name}_fold{fold}"
        _, t = train(model, X_tr, y_tr, Path(run_dir) / f"fold{fold}",
                     cfg=cfg, verbose=verbose)
        m = full_metrics(y_raw[va], model.predict(X_va, verbose=0).ravel())
        m.pop("confusion_matrix")
        rows.append({"fold": fold, "train_time_sec": t, **m})
        print(f"  fold {fold}/{k}: f1={m['f1']:.4f} auc={m['roc_auc']:.4f}")

    keys = [c for c in rows[0] if c != "fold"]
    summary = {c: {"mean": float(np.mean([r[c] for r in rows])),
                   "std": float(np.std([r[c] for r in rows]))} for c in keys}
    return {"folds": rows, "summary": summary}
