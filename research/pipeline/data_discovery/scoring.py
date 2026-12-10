"""Score normalisation."""

from __future__ import annotations

import numpy as np


def max_norm(values: np.ndarray) -> np.ndarray:
    """Negative values -> 0, then divided by the maximum (all zeros when the maximum is not positive)."""
    top = float(values.max()) if values.size else 0.0
    if top <= 0:
        return np.zeros_like(values, dtype=np.float64)
    return np.clip(values, 0, None) / top


def minmax(values: np.ndarray) -> np.ndarray:
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros_like(values)
    return (values - low) / (high - low)
