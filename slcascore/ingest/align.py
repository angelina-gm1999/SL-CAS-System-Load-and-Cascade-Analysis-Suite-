import pandas as pd

def align_time(df: pd.DataFrame, freq: str = "1D") -> pd.DataFrame:
    """
    Time alignment + resampling.
    
    - Sort by timestamp
    - Set timestamp as index
    - Resample to fixed frequency
    - Apply mean aggregation
    
    Matches ingest requirements in SL-CAS dev notes.
    """

    if "timestamp" not in df.columns:
        raise ValueError("DataFrame must contain a 'timestamp' column for alignment.")

    # Ensure datetime
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps detected during alignment.")

    df = df.sort_values("timestamp")
    df = df.set_index("timestamp")

    # Resample to user-specified frequency
    df = df.resample(freq).mean()

    return df
