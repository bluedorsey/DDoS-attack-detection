# Model definitions: the paper's CNN-GRU baseline, and our upgraded
# CNN-GRU + Attention. Both share the exact same CNN front-end and dense
# head so the comparison isolates ONE variable: the attention block.

import os
import random
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers


def set_global_seed(seed=42):
    """Pin every RNG we touch. Call this before anything else in a run."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _cnn_backbone(input_shape):
    """Shared front-end: Conv1D scans across neighbouring features looking for
    local patterns (e.g. a suspicious packet-count/byte-count relationship),
    MaxPooling halves the sequence and keeps the strongest signals."""
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling1D(pool_size=2)(x)
    return inputs, x


def _dense_head(x):
    """Shared classifier head. Dropout(0.3) is the paper's regularisation —
    with SMOTE-generated samples in the mix, overfitting to synthetic points
    is a real risk, so we keep it."""
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return layers.Dense(1, activation="sigmoid")(x)


def _compiled(inputs, outputs, name):
    model = Model(inputs, outputs, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_baseline_model(input_shape):
    """The paper's architecture: the GRU compresses the whole sequence into a
    single final hidden state and the head classifies from that summary."""
    inputs, x = _cnn_backbone(input_shape)
    x = layers.GRU(64)(x)
    return _compiled(inputs, _dense_head(x), "cnn_gru_baseline")


def build_attention_model(input_shape):
    """The upgrade. Three things change versus the baseline:

    1. GRU gets return_sequences=True — instead of one compressed summary it
       outputs its hidden state at EVERY step (a 3D tensor), because the
       attention layer needs the full timeline to score.
    2. Self-attention ([g, g]) lets every position look at every other
       position and weight the ones that matter for the decision.
    3. GlobalAveragePooling1D squashes the attention-weighted 3D tensor back
       to 2D so the dense head can consume it.

    Returns (model, score_model). score_model shares the trained layers and
    outputs the raw attention score matrix — no retraining needed to
    visualise what the model attended to.
    """
    inputs, x = _cnn_backbone(input_shape)
    g = layers.GRU(64, return_sequences=True)(x)
    attended, scores = layers.Attention(name="attention")(
        [g, g], return_attention_scores=True
    )
    x = layers.GlobalAveragePooling1D()(attended)
    model = _compiled(inputs, _dense_head(x), "cnn_gru_attention")
    score_model = Model(inputs, scores, name="attention_scores")
    return model, score_model


def train_model(model, X_train, y_train, models_dir, logs_dir,
                epochs=20, batch_size=64):
    """Train with the paper's schedule. Validation is carved from the training
    set (10%) so EarlyStopping never peeks at the test data.

    Returns (history, wall_clock_seconds)."""
    models_dir, logs_dir = Path(models_dir), Path(logs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        # Stop as soon as validation loss stalls for 3 epochs and roll back to
        # the best weights — 20 epochs is a ceiling, not a target.
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(models_dir / f"{model.name}_best.keras"),
            monitor="val_loss", save_best_only=True,
        ),
        tf.keras.callbacks.CSVLogger(str(logs_dir / f"{model.name}_history.csv")),
    ]

    start = time.time()
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    return history, time.time() - start
