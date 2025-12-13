import numpy as np


def validate_support(x, support: str):
    """
    Validate that array x lies in the declared support domain.
    Used during ingest + transform pre-checks.
    """
    x = np.asarray(x, float)

    if support == "strictly_positive":
        if (x <= 0).any():
            raise ValueError("Value violates strictly_positive support")

    elif support == "unit_interval":
        if ((x < 0) | (x > 1)).any():
            raise ValueError("Value violates unit_interval support")

    elif support == "nonnegative_count":
        if (x < 0).any() or (np.round(x) != x).any():
            raise ValueError("Value violates nonnegative_count support")

    elif support == "bounded":
        # actual bounds validated in TransformContext, skip here
        pass

    else:
        # identity or unsupported → do nothing
        pass



def safe_clip(x, support: str, eps=1e-9):
    """
    Non-throwing version of support enforcement.
    Projects x back into the valid domain.
    """
    x = np.asarray(x, float)

    if support == "strictly_positive":
        return np.maximum(x, eps)

    elif support == "unit_interval":
        return np.clip(x, eps, 1 - eps)

    elif support == "nonnegative_count":
        return np.maximum(np.round(x), 0.0)

    return x
