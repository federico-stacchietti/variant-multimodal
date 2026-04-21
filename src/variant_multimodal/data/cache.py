from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from variant_multimodal.utils.misc import get_current_timestamp


def build_cache_key(payload: dict[str, Any], length: int = 12) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]


def build_tokenized_bundle_cache_path(
    processed_dataset_root: Path,
    payload: dict[str, Any],
    timestamp: str | None = None,
) -> Path:
    cache_key = build_cache_key(payload)
    timestamp = timestamp or get_current_timestamp()
    return processed_dataset_root / "tokenized" / f"{timestamp}.{cache_key}"


def find_existing_tokenized_bundle_cache_path(
    processed_dataset_root: Path,
    payload: dict[str, Any],
) -> Path | None:
    cache_key = build_cache_key(payload)
    tokenized_root = processed_dataset_root / "tokenized"

    if not tokenized_root.is_dir():
        return None

    matches = sorted(
        path
        for path in tokenized_root.iterdir()
        if path.is_dir() and path.name.endswith(f".{cache_key}")
    )

    if not matches:
        return None

    return matches[-1]


def get_tokenized_split_path(bundle_path: Path, split_name: str) -> Path:
    return bundle_path / split_name


def write_cache_metadata(
    cache_path: Path,
    metadata: dict[str, Any],
) -> None:
    cache_path.mkdir(parents=True, exist_ok=True)
    with open(cache_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
