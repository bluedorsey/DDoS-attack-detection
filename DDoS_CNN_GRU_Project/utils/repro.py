# Reproducibility helpers: seeds, environment capture, experiment directories.

import json
import os
import platform
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def set_global_seed(seed=42):
    """Pin every RNG. TF's op-determinism flag makes GPU kernels reproducible
    too (at a small speed cost)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass  # non-TF stages (pure sklearn) still get numpy/random seeding


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def env_info():
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    for mod in ["tensorflow", "numpy", "pandas", "sklearn", "imblearn",
                "optuna", "shap", "xgboost", "lightgbm"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = "not installed"
    return info


def make_run_dir(experiments_root, tag="run"):
    """experiments/<YYYYmmdd_HHMMSS>_<tag>/ with the standard sub-folders."""
    run_dir = Path(experiments_root) / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}"
    for sub in ["figures", "logs", "checkpoints", "results"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir
