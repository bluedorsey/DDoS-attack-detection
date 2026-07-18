# Model factory for ADF-MSDA-CGNet and every ablation variant.
#
# One builder, four switches (adfg / cnn / gru / attention). Every ablation
# row in the paper is just a different flag combination, so all variants are
# guaranteed to share the same head, seed handling and training loop — the
# comparison isolates the modules themselves.

import sys
from pathlib import Path

from tensorflow.keras import Model, layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules import AdaptiveFeatureGate, DualAttentionFusion, msr_cnn_block

MODEL_NAME = "ADF-MSDA-CGNet"

DEFAULT_HP = {
    "filters": 64,
    "n_cnn_blocks": 1,
    "gru_units": 64,
    "gru_layers": 1,
    "dense_units": 64,
    "dropout": 0.3,
    "spatial_dropout": 0.1,
    "gate_reduction": 2,
    "attention_reduction": 4,
}

# name -> (use_adfg, cnn_type, use_gru, attention_type)
ABLATION_VARIANTS = {
    "CNN":                      (False, "standard", False, "none"),
    "GRU":                      (False, "none",     True,  "none"),
    "CNN_GRU":                  (False, "standard", True,  "none"),
    "CNN_GRU_StdAtt":           (False, "standard", True,  "single"),
    "CNN_GRU_ADFG":             (True,  "standard", True,  "none"),
    "CNN_GRU_MSR":              (False, "msr",      True,  "none"),
    "CNN_GRU_DAFM":             (False, "standard", True,  "dafm"),
    "CNN_GRU_ADFG_MSR":         (True,  "msr",      True,  "none"),
    "CNN_GRU_ADFG_DAFM":        (True,  "standard", True,  "dafm"),
    "CNN_GRU_MSR_DAFM":         (False, "msr",      True,  "dafm"),
    "ADF_MSDA_CGNet":           (True,  "msr",      True,  "dafm"),
}


def build_model(input_shape, use_adfg=True, cnn="msr", use_gru=True,
                attention="dafm", hp=None, name="ADF_MSDA_CGNet"):
    """Build one (uncompiled) variant.

    Returns (model, aux) where aux maps introspection names to sub-models
    sharing the trained weights: "gate" -> (B, F) feature-gate weights,
    "temporal_attention" -> (B, T), "channel_attention" -> (B, U),
    "attention_scores" -> (B, T, T) for the single-attention variant.
    """
    hp = {**DEFAULT_HP, **(hp or {})}
    inputs = layers.Input(shape=input_shape)
    x = inputs
    aux_tensors = {}

    if use_adfg:
        x, gate = AdaptiveFeatureGate(
            reduction=hp["gate_reduction"], name="adfg")(x, return_gate=True)
        aux_tensors["gate"] = gate

    if cnn == "standard":
        for _ in range(hp["n_cnn_blocks"]):
            x = layers.Conv1D(hp["filters"], 3, padding="same", activation="relu")(x)
            x = layers.MaxPooling1D(pool_size=2)(x)
    elif cnn == "msr":
        for i in range(hp["n_cnn_blocks"]):
            x = msr_cnn_block(x, filters=hp["filters"],
                              dropout=hp["spatial_dropout"], name=f"msr{i}")
    elif cnn != "none":
        raise ValueError(f"unknown cnn type: {cnn}")

    if use_gru:
        # All GRU layers except possibly the last must return sequences;
        # the last returns sequences only if an attention stage consumes them.
        for i in range(hp["gru_layers"] - 1):
            x = layers.GRU(hp["gru_units"], return_sequences=True)(x)
        if attention == "none":
            x = layers.GRU(hp["gru_units"])(x)
        else:
            g = layers.GRU(hp["gru_units"], return_sequences=True)(x)
            if attention == "single":
                attended, scores = layers.Attention(name="attention")(
                    [g, g], return_attention_scores=True)
                aux_tensors["attention_scores"] = scores
                x = layers.GlobalAveragePooling1D()(attended)
            elif attention == "dafm":
                x, t_w, ch_w = DualAttentionFusion(
                    reduction=hp["attention_reduction"], name="dafm"
                )(g, return_weights=True)
                aux_tensors["temporal_attention"] = t_w
                aux_tensors["channel_attention"] = ch_w
            else:
                raise ValueError(f"unknown attention type: {attention}")
    else:
        x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(hp["dense_units"], activation="relu")(x)
    x = layers.Dropout(hp["dropout"])(x)
    # dtype pinned to float32 so the sigmoid stays numerically safe under
    # mixed-precision training
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32")(x)

    model = Model(inputs, outputs, name=name)
    aux = {k: Model(inputs, v, name=f"{name}_{k}") for k, v in aux_tensors.items()}
    return model, aux


def build_variant(variant_name, input_shape, hp=None):
    """Build an ablation variant by name (see ABLATION_VARIANTS)."""
    use_adfg, cnn, use_gru, attention = ABLATION_VARIANTS[variant_name]
    return build_model(input_shape, use_adfg=use_adfg, cnn=cnn, use_gru=use_gru,
                       attention=attention, hp=hp, name=variant_name)
