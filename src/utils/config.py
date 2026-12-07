"""Configuration and atomic JSON utilities."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and attach PROJECT_ROOT."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["project_root"] = str(PROJECT_ROOT)
    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_json_file(path: str | Path) -> dict[str, Any]:
    """Load a JSON file relative to PROJECT_ROOT, returning {} if missing."""
    target = resolve_path(path)
    if not target.exists():
        return {}
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json_atomic(target: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file in the target directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def save_json_file(path: str | Path, data: dict[str, Any]) -> None:
    """Save JSON atomically relative to PROJECT_ROOT."""
    write_json_atomic(resolve_path(path), data)


def load_metrics_summary(path: str | Path | None = None) -> dict[str, Any]:
    """Load reports/metrics_summary.json if present, otherwise return empty dict."""
    return load_json_file(path or load_config()["paths"]["metrics_summary_path"])


def update_metrics_summary(
    section: str,
    payload: dict[str, Any],
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Atomically update a top-level section in reports/metrics_summary.json."""
    target = resolve_path(path or load_config()["paths"]["metrics_summary_path"])
    current = load_metrics_summary(target)
    current[section] = payload
    write_json_atomic(target, current)
    return current
