from pathlib import Path

import pyarrow.parquet as pq

LABEL_COLS = {"storm_risk", "symh_future", "flare_mx_next_15m"}


def _list_parquet_files(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Missing parquet directory: {path}")
    files = sorted(path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in: {path}")
    return files


def read_parquet_layout(parquet_dir: str):
    root = Path(parquet_dir)
    train_files = _list_parquet_files(root / "train")
    val_files = _list_parquet_files(root / "val")
    test_files = _list_parquet_files(root / "test")
    schema_cols = pq.ParquetFile(train_files[0]).schema.names
    feature_cols = [c for c in schema_cols if c not in LABEL_COLS and c != "time"]
    flare_available = "flare_mx_next_15m" in schema_cols
    return train_files, val_files, test_files, feature_cols, flare_available
