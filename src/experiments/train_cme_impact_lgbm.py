import argparse
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

if __package__:
    from .impact_training import _split_by_time, fit_impact_classifier
else:
    from impact_training import _split_by_time, fit_impact_classifier



def _encode_categories(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = out[col].astype("category").cat.codes.replace({-1: np.nan})
    return out


def train(data_csv: str, model_dir: str, train_end: str, val_end: str):
    df = pd.read_csv(data_csv, parse_dates=["time"])
    df = df.set_index("time").sort_index()

    if "earth_impact" not in df.columns:
        raise ValueError("earth_impact label not found in dataset")

    cat_cols = [c for c in ("catalog", "cme_type") if c in df.columns]
    df = _encode_categories(df, cat_cols)

    raw_feature_cols = [
        c
        for c in df.columns
        if c not in {"earth_impact", "transit_hours", "label_source"}
    ]
    df[raw_feature_cols] = df[raw_feature_cols].apply(pd.to_numeric, errors="coerce")

    missing_frac = df[raw_feature_cols].isna().mean()
    feature_cols = [c for c in raw_feature_cols if missing_frac.get(c, 0) <= 0.5]

    train_df, val_df, test_df = _split_by_time(df, train_end, val_end)

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df["earth_impact"].to_numpy(dtype=np.int8)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    y_val = val_df["earth_impact"].to_numpy(dtype=np.int8)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["earth_impact"].to_numpy(dtype=np.int8)

    model, pos_weight, metrics = fit_impact_classifier(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    reg_metrics = {}
    reg_model = None
    pos_df = train_df[train_df["earth_impact"] == 1].dropna(subset=["transit_hours"])
    if len(pos_df):
        X_reg = pos_df[feature_cols].to_numpy(dtype=np.float32)
        y_reg = pos_df["transit_hours"].to_numpy(dtype=np.float32)
        reg_params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.05,
            "num_leaves": 64,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
        }
        dreg = lgb.Dataset(X_reg, label=y_reg, free_raw_data=True)
        reg_model = lgb.train(reg_params, dreg, num_boost_round=300)

        if len(val_df):
            val_pos = val_df[val_df["earth_impact"] == 1].dropna(
                subset=["transit_hours"]
            )
            if len(val_pos):
                pred = reg_model.predict(
                    val_pos[feature_cols].to_numpy(dtype=np.float32)
                )
                reg_metrics["val_mae_hours"] = mean_absolute_error(
                    val_pos["transit_hours"], pred
                )
        if len(test_df):
            test_pos = test_df[test_df["earth_impact"] == 1].dropna(
                subset=["transit_hours"]
            )
            if len(test_pos):
                pred = reg_model.predict(
                    test_pos[feature_cols].to_numpy(dtype=np.float32)
                )
                reg_metrics["test_mae_hours"] = mean_absolute_error(
                    test_pos["transit_hours"], pred
                )

    os.makedirs(model_dir, exist_ok=True)
    clf_path = os.path.join(model_dir, "cme_impact_model.txt")
    model.save_model(clf_path)

    reg_path = None
    if reg_model is not None:
        reg_path = os.path.join(model_dir, "cme_transit_model.txt")
        reg_model.save_model(reg_path)

    meta = {
        "feature_cols": feature_cols,
        "train_end": train_end,
        "val_end": val_end,
        "pos_weight": pos_weight,
        "metrics": metrics,
        "regression_metrics": reg_metrics,
    }
    meta_path = os.path.join(model_dir, "cme_impact_model_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[cme] saved classifier -> {clf_path}")
    if reg_path:
        print(f"[cme] saved regressor -> {reg_path}")
    print(f"[cme] saved meta -> {meta_path}")
    print(f"[cme] metrics -> {metrics}")
    if reg_metrics:
        print(f"[cme] transit metrics -> {reg_metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train CME impact + transit time models"
    )
    parser.add_argument("--data-csv", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--train-end", required=True)
    parser.add_argument("--val-end", required=True)
    args = parser.parse_args()

    train(args.data_csv, args.model_dir, args.train_end, args.val_end)
