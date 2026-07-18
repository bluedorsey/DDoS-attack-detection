# Computational profile of a model: parameters, FLOPs, size on disk,
# memory, latency and throughput — the "deployability" table of the paper.

import tempfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


def count_flops(model):
    """Forward-pass FLOPs for batch size 1 via the TF graph profiler.
    Uses private TF APIs (the only way in TF2), so it degrades to None
    rather than crashing if a TF release moves them."""
    try:
        from tensorflow.python.framework.convert_to_constants import (
            convert_variables_to_constants_v2)
        from tensorflow.python.profiler.model_analyzer import profile
        from tensorflow.python.profiler.option_builder import ProfileOptionBuilder

        spec = tf.TensorSpec([1, *model.input_shape[1:]], tf.float32)
        frozen = convert_variables_to_constants_v2(
            tf.function(model).get_concrete_function(spec))
        opts = ProfileOptionBuilder.float_operation()
        opts["output"] = "none"
        return int(profile(frozen.graph, options=opts).total_float_ops)
    except Exception:
        return None


def model_size_mb(model):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "m.keras"
        model.save(p)
        return p.stat().st_size / 1e6


def measure_inference(model, X, batch_size=64, warmup=2, repeats=5):
    """Median latency per sample and throughput over the given test slice."""
    for _ in range(warmup):
        model.predict(X[:batch_size], verbose=0)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(X, batch_size=batch_size, verbose=0)
        times.append(time.perf_counter() - t0)
    t = float(np.median(times))
    return {"inference_time_total_sec": t,
            "inference_latency_ms_per_sample": t / len(X) * 1e3,
            "throughput_samples_per_sec": len(X) / t}


def memory_usage_mb():
    out = {}
    try:
        import psutil
        out["cpu_rss_mb"] = psutil.Process().memory_info().rss / 1e6
    except ImportError:
        pass
    try:
        info = tf.config.experimental.get_memory_info("GPU:0")
        out["gpu_peak_mb"] = info["peak"] / 1e6
    except Exception:
        pass
    return out


def computational_report(model, X_test, train_time_sec=None, batch_size=64):
    return {
        "model": model.name,
        "parameters": int(model.count_params()),
        "flops_forward_batch1": count_flops(model),
        "model_size_mb": model_size_mb(model),
        "train_time_sec": train_time_sec,
        **measure_inference(model, X_test, batch_size=batch_size),
        **memory_usage_mb(),
    }
