import pandas as pd

def fill_missing(df: pd.DataFrame, method: str = "ffill") -> pd.DataFrame:
    """
    Basic missing-value handling for the ingest layer.
    
    Options:
        - ffill: forward-fill then backward-fill
        - zero: fill NA with zero
        - drop: drop rows with any NA
    """

    if method == "ffill":
        return df.ffill().bfill()

    if method == "zero":
        return df.fillna(0)

    if method == "drop":
        return df.dropna()

    raise ValueError(f"Unknown missing-value method: {method}")
