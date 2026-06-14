"""Generic helper utilities for config loading, filesystem IO, and metadata timestamps."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from slugify import slugify


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load an application YAML config file into a dictionary."""
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_json_file(path: Path, default: Any) -> Any:
    """Load JSON from disk and fall back to a supplied default if missing."""
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json_file(path: Path, payload: Any) -> None:
    """Write JSON to disk with stable formatting for human inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def ensure_directory(path: Path) -> Path:
    """Create a directory if needed and return the path for fluent usage."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def slugify_name(value: str) -> str:
    """Generate a filesystem-friendly project slug."""
    return slugify(value.strip(), lowercase=True)


def current_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp suitable for persistent metadata."""
    return datetime.now(timezone.utc).isoformat()
