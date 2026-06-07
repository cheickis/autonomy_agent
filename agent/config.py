# agent/config.py

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("config/settings.yaml")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load YAML configuration for the autonomy agent.

    If no config path is provided, the safe baseline config is used:
        config/settings.yaml
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    return config