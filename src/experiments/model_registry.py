import gzip
import json
from datetime import UTC, datetime

if __package__:
    from .metadata_io import metadata_path, read_metadata
else:
    from metadata_io import metadata_path, read_metadata


DEFAULT_REGISTRY = "models_deploy/registry.json"


def _load_registry(path: str) -> dict:
    resolved = metadata_path(path)
    return read_metadata(resolved) if resolved.exists() else {"models": []}


def _write_registry(path: str, payload: dict) -> None:
    resolved = metadata_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if resolved.suffix == ".gz" else open
    with opener(resolved, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def register_model(
    name: str,
    version: str,
    artifact_path: str,
    registry_path: str = DEFAULT_REGISTRY,
    metrics: dict | None = None,
    metadata: dict | None = None,
) -> dict:
    payload = _load_registry(registry_path)
    entry = {
        "name": name,
        "version": version,
        "artifact_path": artifact_path,
        "created_at": datetime.now(UTC).replace(tzinfo=None).isoformat(),
        "metrics": metrics or {},
        "metadata": metadata or {},
    }
    payload.setdefault("models", []).append(entry)
    _write_registry(registry_path, payload)
    return entry


def list_models(registry_path: str = DEFAULT_REGISTRY) -> list[dict]:
    payload = _load_registry(registry_path)
    return payload.get("models", [])
