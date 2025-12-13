from slcascore.transforms.validation import validate_support, safe_clip

def validate_metric_values(metric_id: str, x, metric_spec):
    """
    Validate raw or transformed metric values before they enter the pipeline.

    Checks:
        - support domain (positive, unit_interval, bounded_count)
        - optional min/max bounds (if present in MetricSpec)
        - safe clipping if metric_spec.safe == True
    """
    support = getattr(metric_spec, "support", None)

    # Domain support validation
    if support:
        validate_support(x, support)

    # Additional metric-specific constraints
    if hasattr(metric_spec, "min_value") and metric_spec.min_value is not None:
        if (x < metric_spec.min_value).any():
            raise ValueError(
                f"Metric '{metric_id}' has values below minimum {metric_spec.min_value}."
            )

    if hasattr(metric_spec, "max_value") and metric_spec.max_value is not None:
        if (x > metric_spec.max_value).any():
            raise ValueError(
                f"Metric '{metric_id}' has values above maximum {metric_spec.max_value}."
            )

    return x


def validate_and_clip(metric_id: str, x, metric_spec):
    """
    A more tolerant version:
        - validates support
        - clips out-of-support using safe_clip()
        - returns cleaned array
    """

    support = getattr(metric_spec, "support", None)

    if support:
        try:
            validate_support(x, support)
        except ValueError:
            # gentle fallback instead of hard crash
            x = safe_clip(x, support)

    # enforce min/max if needed
    if hasattr(metric_spec, "min_value") and metric_spec.min_value is not None:
        x = x.clip(min=metric_spec.min_value)

    if hasattr(metric_spec, "max_value") and metric_spec.max_value is not None:
        x = x.clip(max=metric_spec.max_value)

    return x
