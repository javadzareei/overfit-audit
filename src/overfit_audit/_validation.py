"""Input checks shared by all modules.

The library refuses ambiguous input instead of guessing: NaN or infinite values,
too few observations and constant series raise ``ValueError`` with a message that
says what to fix.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["as_returns_1d", "as_returns_2d"]


def as_returns_1d(returns: Any, *, name: str = "returns", min_obs: int = 2) -> np.ndarray:
    """Return ``returns`` as a finite 1-D float64 array with at least ``min_obs`` values.

    Accepts lists, NumPy arrays and pandas Series. A 2-D input with a single
    column is flattened; any other shape is refused.
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise ValueError(
            f"{name} contains {bad} NaN or infinite value(s); drop or fill them before calling"
        )
    if arr.size < min_obs:
        raise ValueError(f"{name} needs at least {min_obs} observations, got {arr.size}")
    return arr


def as_returns_2d(returns: Any, *, name: str = "returns", min_obs: int = 2) -> np.ndarray:
    """Return a T x N matrix (rows = periods, columns = trials) as finite float64.

    A 1-D input is treated as a single trial (one column).
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional (periods x trials), got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise ValueError(
            f"{name} contains {bad} NaN or infinite value(s); drop or fill them before calling"
        )
    if arr.shape[0] < min_obs:
        raise ValueError(f"{name} needs at least {min_obs} periods, got {arr.shape[0]}")
    if arr.shape[1] < 1:
        raise ValueError(f"{name} needs at least one trial column")
    return arr
