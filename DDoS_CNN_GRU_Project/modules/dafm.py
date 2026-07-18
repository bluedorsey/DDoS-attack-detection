# Module 3 — Dual Attention Fusion Module (DAFM).
#
# Two complementary views of the GRU's hidden-state sequence H (B, T, U):
#   1. Feature (channel) attention — squeeze-excitation style: WHICH of the
#      U hidden channels carry signal, independent of when.
#   2. Temporal attention — Bahdanau-style: WHEN in the sequence the signal
#      occurs, producing a weighted context vector.
# The two U-dim summaries are then combined by a learnable gated fusion
# (z = g*temporal + (1-g)*feature) instead of a blind concatenation, so the
# model itself decides per-sample which view to trust.

import tensorflow as tf
from tensorflow.keras import layers


class DualAttentionFusion(layers.Layer):
    """Input (B, T, U) -> fused (B, U). Call with return_weights=True to also
    get (temporal_weights (B, T), channel_weights (B, U)) for heatmaps."""

    def __init__(self, reduction=4, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction

    def build(self, input_shape):
        units = int(input_shape[-1])
        hidden = max(4, units // self.reduction)
        # feature/channel attention
        self.ch_hidden = layers.Dense(hidden, activation="gelu", name="ch_hidden")
        self.ch_gate = layers.Dense(units, activation="sigmoid", name="ch_gate")
        # temporal attention (score e_t = v . tanh(W h_t))
        self.t_score_w = layers.Dense(units, activation="tanh", name="t_score_w")
        self.t_score_v = layers.Dense(1, use_bias=False, name="t_score_v")
        # gated fusion
        self.fuse_gate = layers.Dense(units, activation="sigmoid", name="fuse_gate")
        self.fuse_out = layers.Dense(units, activation="gelu", name="fuse_out")

    def call(self, h, return_weights=False):
        # --- feature attention: which channels matter --------------------
        ch_w = self.ch_gate(self.ch_hidden(tf.reduce_mean(h, axis=1)))  # (B, U)
        feat_summary = tf.reduce_mean(h * ch_w[:, tf.newaxis, :], axis=1)  # (B, U)

        # --- temporal attention: which time steps matter -----------------
        scores = self.t_score_v(self.t_score_w(h))          # (B, T, 1)
        t_w = tf.nn.softmax(scores, axis=1)                 # (B, T, 1)
        temp_summary = tf.reduce_sum(h * t_w, axis=1)       # (B, U)

        # --- learnable fusion --------------------------------------------
        g = self.fuse_gate(tf.concat([temp_summary, feat_summary], axis=-1))
        fused = self.fuse_out(g * temp_summary + (1.0 - g) * feat_summary)

        if return_weights:
            return fused, tf.squeeze(t_w, axis=-1), ch_w
        return fused

    def get_config(self):
        return {**super().get_config(), "reduction": self.reduction}
