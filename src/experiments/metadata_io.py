"""Read model metadata from JSON or gzip-compressed JSON."""

import gzip
import json
from pathlib import Path


def metadata_path(path: str | Path) -> Path:
    item = Path(path)
    if item.suffix == ".json" and not item.exists():
        compressed = item.with_suffix(".json.gz")
        if compressed.exists():
            return compressed
    return item


def read_metadata(path: str | Path) -> dict:
    resolved = metadata_path(path)
    opener = gzip.open if resolved.suffix == ".gz" else open
    with opener(resolved, "rt", encoding="utf-8") as handle:
        return json.load(handle)
