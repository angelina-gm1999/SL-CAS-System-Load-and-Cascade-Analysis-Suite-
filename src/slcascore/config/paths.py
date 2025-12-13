from __future__ import annotations

from pathlib import Path


# Detect the project root automatically (where this file lives ? slcas/config)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve(path: str | Path) -> Path:
    """
    Resolve a file path relative to the project root.

    Examples:
      resolve(\"data/raw/example.csv\") ?
      C:/Users/.../SL-CAS/ROOT/SLCAS/data/raw/example.csv
    """
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
