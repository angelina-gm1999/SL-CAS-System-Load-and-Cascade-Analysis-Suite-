from __future__ import annotations

import yaml
from pathlib import Path

from .schemas import RunConfig


def load_yaml(path: str | Path) -> dict:
    """
    Load a YAML file and return its raw dictionary content.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_run_config(path: str | Path) -> RunConfig:
    """
    Load a RunConfig object from a YAML file.
    """
    raw = load_yaml(path)
    return RunConfig(**raw)
