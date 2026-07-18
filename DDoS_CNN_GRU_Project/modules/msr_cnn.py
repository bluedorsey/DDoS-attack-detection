# Module 2 — Multi-Scale Residual CNN (MSR-CNN).
#
# Three parallel Conv1D branches (kernels 3/5/7) read the same input at
# different receptive fields: k=3 catches tight local feature interactions,
# k=7 catches signatures spread across distant features. Branch outputs are
# concatenated, fused by a 1x1 conv, and added back to a projected shortcut
# (classic residual) so gradients always have a clean path.

from tensorflow.keras import layers

KERNEL_SIZES = (3, 5, 7)


def _branch(x, filters, kernel_size, dropout):
    x = layers.Conv1D(filters, kernel_size, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)
    return layers.SpatialDropout1D(dropout)(x)


def msr_cnn_block(x, filters=64, dropout=0.1, pool=True, name=None):
    """One MSR block: (B, T, C) -> (B, T/2 if pool else T, filters)."""
    branches = [_branch(x, filters, k, dropout) for k in KERNEL_SIZES]
    merged = layers.Concatenate(name=None if name is None else f"{name}_concat")(branches)

    # 1x1 fusion conv squeezes 3*filters back down and lets the block learn
    # how much each scale contributes, instead of a fixed concat split.
    fused = layers.Conv1D(filters, 1, padding="same",
                          name=None if name is None else f"{name}_fusion")(merged)
    fused = layers.BatchNormalization()(fused)

    # Shortcut: project input channels to `filters` if they don't match.
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same")(x)
    out = layers.Activation("gelu")(layers.Add()([fused, shortcut]))

    if pool:
        out = layers.MaxPooling1D(pool_size=2)(out)
    return out
