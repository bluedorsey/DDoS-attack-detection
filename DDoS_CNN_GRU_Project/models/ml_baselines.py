# Classical ML baselines. They consume the same 2D scaled features as the
# deep models (just without the trailing channel axis), same split, same seed
# — the fairness requirement for the comparison table.

import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def get_ml_baselines(seed=42):
    """name -> unfitted sklearn-API classifier. XGBoost/LightGBM are optional
    installs; they simply drop out of the table if unavailable."""
    models = {
        "DecisionTree": DecisionTreeClassifier(random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=-1),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, random_state=seed, eval_metric="logloss",
            n_jobs=-1, verbosity=0)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200, random_state=seed, n_jobs=-1, verbose=-1)
    except ImportError:
        pass
    return models


def fit_predict_ml(model, X_train_2d, y_train, X_test_2d):
    """Returns (y_prob, train_time_sec, infer_time_sec)."""
    t0 = time.time()
    model.fit(X_train_2d, y_train)
    train_time = time.time() - t0
    t0 = time.time()
    y_prob = model.predict_proba(X_test_2d)[:, 1]
    return y_prob, train_time, time.time() - t0
