"""Configuration helpers for the trustworthy ML pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return config


def ensure_directories(config: dict[str, Any]) -> None:
    """Create configured output directories if they do not exist."""
    Path(config["project"]["output_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["project"]["model_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["data"]["local_path"]).parent.mkdir(parents=True, exist_ok=True)
