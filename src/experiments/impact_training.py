import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _parse_ts(value: str) -> pd.Timestamp:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp: {value}")
    return ts


def _split_by_time(df: pd.DataFrame, train_end: str, val_end: str):
    train_end = _parse_ts(train_end)
    val_end = _parse_ts(val_end)
    train = df[df.index <= train_end]
    val = df[(df.index > train_end) & (df.index <= val_end)]
    test = df[df.index > val_end]
    return train, val, test


def _estimate_pos_weight(y: np.ndarray) -> float:
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    if pos == 0:
        return 1.0
    return max(1.0, neg / pos)


def fit_impact_classifier(X_train, y_train, X_val, y_val, X_test, y_test):
    pos_weight = _estimate_pos_weight(y_train)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 64,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "scale_pos_weight": pos_weight,
    }

    dtrain = lgb.Dataset(X_train, label=y_train, free_raw_data=True)
    dval = (
        lgb.Dataset(X_val, label=y_val, reference=dtrain, free_raw_data=True)
        if len(y_val)
        else None
    )

    callbacks = [lgb.log_evaluation(period=50)]
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=300,
        valid_sets=[dval] if dval is not None else None,
        callbacks=callbacks,
    )

    metrics = {}
    if len(y_val):
        val_probs = model.predict(X_val)
        metrics["val_roc_auc"] = (
            roc_auc_score(y_val, val_probs) if len(np.unique(y_val)) > 1 else None
        )
        metrics["val_pr_auc"] = (
            average_precision_score(y_val, val_probs)
            if len(np.unique(y_val)) > 1
            else None
        )
    if len(y_test):
        test_probs = model.predict(X_test)
        metrics["test_roc_auc"] = (
            roc_auc_score(y_test, test_probs) if len(np.unique(y_test)) > 1 else None
        )
        metrics["test_pr_auc"] = (
            average_precision_score(y_test, test_probs)
            if len(np.unique(y_test)) > 1
            else None
        )

    return model, pos_weight, metrics
