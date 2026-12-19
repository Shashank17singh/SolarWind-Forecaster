"""Prediction windows and metrics shared by the Dst evaluation and plotting CLIs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
from train_dst_lstm_attention import FEATURE_COLS


@dataclass
class Window:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp


DEFAULT_WINDOWS = [
    Window(
        "2023-02-14_to_2023-05-05",
        pd.Timestamp("2023-02-14"),
        pd.Timestamp("2023-05-05 23:00:00"),
    ),
    Window(
        "2024-04-24_to_2024-05-31",
        pd.Timestamp("2024-04-24"),
        pd.Timestamp("2024-05-31 23:00:00"),
    ),
]


def _standardize(df: pd.DataFrame, mean: dict, std: dict) -> pd.DataFrame:
    out = df.copy()
    for col in FEATURE_COLS:
        out[col] = (out[col] - mean[col]) / (std[col] if std[col] else 1.0)
    return out


def predict_series(
    df: pd.DataFrame,
    mean: dict,
    std: dict,
    seq_len: int,
    horizon_hours: int,
    model: tf.keras.Model,
):
    df = _standardize(df, mean, std)

    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["dst_target"].to_numpy(dtype=np.float32)
    target_offset = seq_len - 1 + horizon_hours
    if len(y) <= target_offset:
        raise ValueError("Not enough rows to create sequences for evaluation.")

    targets = y[target_offset:]
    end_index = len(X) - target_offset - 1
    times = df.index[target_offset:]

    ds = tf.keras.utils.timeseries_dataset_from_array(
        data=X,
        targets=targets,
        sequence_length=seq_len,
        sequence_stride=1,
        sampling_rate=1,
        start_index=0,
        end_index=end_index,
        batch_size=256,
        shuffle=False,
    )
    preds = model.predict(ds, verbose=0).reshape(-1)
    return times, targets[: len(preds)], preds


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
