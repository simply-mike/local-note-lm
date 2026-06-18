"""Generic helper utilities for config loading, filesystem IO, and metadata timestamps."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from slugify import slugify


def load_yaml_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_local_model_cache(root_dir: Path, cache_root: str) -> Path:
    cache_dir = ensure_directory(root_dir / cache_root)
    huggingface_dir = ensure_directory(cache_dir / "huggingface")
    os.environ.setdefault("HF_HOME", str(huggingface_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(huggingface_dir / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(huggingface_dir / "transformers"))
    return cache_dir


def slugify_name(value: str) -> str:
    return slugify(value.strip(), lowercase=True)


def current_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
