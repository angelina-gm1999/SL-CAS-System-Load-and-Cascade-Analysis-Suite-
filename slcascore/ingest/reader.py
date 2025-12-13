import pandas as pd
from pathlib import Path


def load_file(path: str | Path) -> pd.DataFrame:
    """
    Load a CSV, Excel, or JSON file into a pandas DataFrame.
    This is the very first stage of the ingest layer.
    """
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    suffix = p.suffix.lower()

    # CSV
    if suffix == ".csv":
        return pd.read_csv(p)

    # Excel
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(p)

    # JSON
    if suffix == ".json":
        return pd.read_json(p)

    raise ValueError(f"Unsupported file type: {suffix}")
