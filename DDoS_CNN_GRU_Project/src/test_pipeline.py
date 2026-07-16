# Smoke test: pushes a tiny synthetic dataset through the ENTIRE pipeline
# (clean -> split -> SMOTE -> scale -> reshape -> both models -> 1 epoch ->
# evaluate -> attention scores). Runs in well under a minute; if the tensor
# shapes or the attention wiring are wrong, this fails before you waste a
# full Colab training run.
#
# Run:  python src/test_pipeline.py

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from evaluation import compare_models, evaluate_model
from explain import plot_attention_analysis
from model import build_attention_model, build_baseline_model, set_global_seed
from preprocessing import prepare_data


def make_fake_dataset(n=400, n_features=20, seed=0):
    """Imbalanced two-class blob data shaped like the real thing."""
    rng = np.random.default_rng(seed)
    n_attack = n // 4  # deliberately imbalanced so SMOTE has work to do
    X0 = rng.normal(0, 1, (n - n_attack, n_features))
    X1 = rng.normal(1.5, 1, (n_attack, n_features))  # separable-ish
    df = pd.DataFrame(np.vstack([X0, X1]),
                      columns=[f"f{i}" for i in range(n_features)])
    df["label"] = [0] * (n - n_attack) + [1] * n_attack
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    set_global_seed(42)
    tmp = Path(tempfile.mkdtemp())
    df = make_fake_dataset()

    X_train, X_test, y_train, y_test, feats, _ = prepare_data(df, tmp, seed=42)

    # SMOTE must have balanced the training classes exactly
    counts = np.unique(y_train, return_counts=True)[1]
    assert counts[0] == counts[1], f"SMOTE left classes unbalanced: {counts}"
    # 3D shape: (samples, n_features, 1)
    assert X_train.shape[1:] == (len(feats), 1), X_train.shape

    input_shape = X_train.shape[1:]
    baseline = build_baseline_model(input_shape)
    attention, score_model = build_attention_model(input_shape)

    results = []
    for m in (baseline, attention):
        m.fit(X_train, y_train, epochs=1, batch_size=32, verbose=0)
        r = evaluate_model(m, X_test, y_test, history=None,
                           figures_dir=tmp, logs_dir=tmp, feature_names=feats)
        assert 0.0 <= r["accuracy"] <= 1.0
        assert set(["precision", "recall", "f1", "roc_auc"]) <= r.keys()
        results.append(r)

    compare_models(results, y_test, tmp, tmp)

    # attention scores must be (n, T, T) with T = seq len after pooling
    scores = score_model.predict(X_test[:8], verbose=0)
    T = len(feats) // 2
    assert scores.shape == (8, T, T), scores.shape
    plot_attention_analysis(score_model, X_test, y_test, feats, tmp, sample_size=50)

    print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
