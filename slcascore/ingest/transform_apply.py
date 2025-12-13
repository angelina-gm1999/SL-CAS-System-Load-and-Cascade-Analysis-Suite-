import numpy as np

def apply_transforms(df, metrics: dict, registry) -> dict:
    """
    Convert raw input columns into transformed metric values.

    df: Pandas DataFrame with raw columns
    metrics: Dict[str, MetricSpec]
    registry: transform registry
    """

    out = {}

    for metric_id, spec in metrics.items():
        if not hasattr(spec, "source_column"):
            raise ValueError(
                f"Metric '{metric_id}' missing 'source_column'."
            )

        if spec.source_column not in df.columns:
            raise KeyError(
                f"Metric '{metric_id}' expects '{spec.source_column}' "
                f"in DataFrame columns."
            )

        x = df[spec.source_column].values
        transform = registry.get(spec.transform)

        if transform is None:
            raise ValueError(
                f"Unknown transform '{spec.transform}' for metric '{metric_id}'."
            )

        y = transform.forward(x)

        out[metric_id] = y
