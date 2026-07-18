# Module 1 — Adaptive Dynamic Feature Gating (ADFG).
#
# A small MLP looks at the whole flow's feature vector and emits one sigmoid
# weight PER FEATURE for THAT flow: x_out = x * g(x) + x. The residual "+ x"
# means the gate can only re-weight information, never destroy it — worst
# case it learns g=0 and the model degrades gracefully to the ungated input.

import tensorflow as tf
from tensorflow.keras import layers


class AdaptiveFeatureGate(layers.Layer):
    """Input (B, F, 1) -> gated (B, F, 1). Call with return_gate=True to also
    get the (B, F) gate matrix for visualization/analysis."""

    def __init__(self, reduction=2, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction

    def build(self, input_shape):
        n_features = int(input_shape[1])
        hidden = max(4, n_features // self.reduction)
        self.hidden_layer = layers.Dense(hidden, activation="gelu", name="gate_hidden")
        self.gate_layer = layers.Dense(n_features, activation="sigmoid", name="gate_out")

    def call(self, inputs, return_gate=False):
        x = tf.squeeze(inputs, axis=-1)              # (B, F)
        gate = self.gate_layer(self.hidden_layer(x))  # (B, F) in [0, 1]
        gated = x * gate + x                          # weight + residual
        out = tf.expand_dims(gated, axis=-1)          # (B, F, 1)
        if return_gate:
            return out, gate
        return out

    def get_config(self):
        return {**super().get_config(), "reduction": self.reduction}
