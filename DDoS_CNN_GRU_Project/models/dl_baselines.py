# Deep-learning baselines for the comparison table. All share the same input
# shape (features-as-sequence), same head, same training loop as the proposed
# model — only the backbone differs.

from tensorflow.keras import Model, layers


def _head(x, dense_units=64, dropout=0.3):
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    return layers.Dense(1, activation="sigmoid", dtype="float32")(x)


def _cnn(x, filters=64):
    x = layers.Conv1D(filters, 3, padding="same", activation="relu")(x)
    return layers.MaxPooling1D(pool_size=2)(x)


def build_dl_baseline(kind, input_shape, filters=64, units=64):
    """kind in: MLP, CNN, LSTM, BiLSTM, GRU, CNN_LSTM, CNN_GRU,
    CNN_GRU_Attention (the original project baseline)."""
    inputs = layers.Input(shape=input_shape)
    x = inputs

    if kind == "MLP":
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dense(64, activation="relu")(x)
    elif kind == "CNN":
        x = _cnn(x, filters)
        x = layers.GlobalAveragePooling1D()(x)
    elif kind == "LSTM":
        x = layers.LSTM(units)(x)
    elif kind == "BiLSTM":
        x = layers.Bidirectional(layers.LSTM(units))(x)
    elif kind == "GRU":
        x = layers.GRU(units)(x)
    elif kind == "CNN_LSTM":
        x = _cnn(x, filters)
        x = layers.LSTM(units)(x)
    elif kind == "CNN_GRU":
        x = _cnn(x, filters)
        x = layers.GRU(units)(x)
    elif kind == "CNN_GRU_Attention":
        x = _cnn(x, filters)
        g = layers.GRU(units, return_sequences=True)(x)
        x = layers.Attention()([g, g])
        x = layers.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"unknown baseline: {kind}")

    return Model(inputs, _head(x), name=f"baseline_{kind}")


DL_BASELINES = ["MLP", "CNN", "LSTM", "BiLSTM", "GRU",
                "CNN_LSTM", "CNN_GRU", "CNN_GRU_Attention"]
