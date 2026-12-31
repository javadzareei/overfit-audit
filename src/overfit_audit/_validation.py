"""Input checks shared by all modules.

The library refuses ambiguous input instead of guessing: NaN or infinite values,
too few observations and constant series raise ``ValueError`` with a message that
says what to fix.
"""

from __future__ import annotations

import datetime
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "as_p_values_1d",
    "as_returns_1d",
    "as_returns_2d",
    "looks_like_levels",
    "refuse_disorder",
]


# Relative to the mean so changing return units does not change the decision.
SHARPE_REL_TOL = 1e-12


def _real_returns(returns: Any, name: str) -> NDArray[np.float64]:
    """Check for information that a cast to float64 would discard."""
    if np.ma.is_masked(returns):
        raise ValueError(f"{name} must not contain masked values")
    if np.iscomplexobj(returns):
        raise ValueError(f"{name} must contain only real numbers")
    return np.asarray(returns, dtype=np.float64)


def as_returns_1d(returns: Any, *, name: str = "returns", min_obs: int = 2) -> np.ndarray:
    """Return ``returns`` as a finite 1-D float64 array with at least ``min_obs`` values.

    Accepts lists, NumPy arrays and pandas Series. A 2-D input with a single
    column is flattened; any other shape is refused.
    """
    arr = _real_returns(returns, name)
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
    arr = _real_returns(returns, name)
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


def as_p_values_1d(p_values: ArrayLike) -> NDArray[np.float64]:
    """Return a nonempty vector of finite real probabilities as float64."""
    if np.ma.is_masked(p_values):
        raise ValueError("p_values must not contain masked values")
    try:
        values = np.asarray(p_values)
    except (TypeError, ValueError) as exc:
        raise ValueError("p_values must be a one-dimensional array of real numbers") from exc
    if values.ndim != 1:
        raise ValueError(f"p_values must be one-dimensional, got shape {values.shape}")
    if not values.size:
        raise ValueError("p_values must contain at least one value")
    if values.dtype.kind not in "fiu":
        raise ValueError("p_values must contain only real numeric values")
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must be finite and in [0, 1]")
    return values.astype(np.float64, copy=False)


def looks_like_levels(values: np.ndarray) -> bool:
    """Say whether one column looks like account values or prices instead of returns.

    Two signs, each far outside what returns do: every value is positive with a
    median above 0.5 (a gain of 50 % in a typical period), or, from 60 values
    on, a correlation above 0.75 between each value and the next.
    """
    if values.min() > 0 and float(np.median(values)) > 0.5:
        return True
    if values.size < 60:
        return False
    centred = values - values.mean()
    total = float(centred @ centred)
    return total > 0 and float(centred[1:] @ centred[:-1]) / total > 0.75


def refuse_disorder(returns: Any) -> None:
    """Refuse a pandas input whose time index has repeated labels or is out of order.

    ``audit``, ``cscv``, ``reality_check``, ``spa`` and ``stepm`` need rows in
    order of time, oldest first. Shuffled rows destroy the autocorrelation that
    the block bootstrap keeps, and repeated dates make the sample look longer
    than it is. A missing date (NaT) is refused with its own message. Only a
    ``DatetimeIndex`` or ``PeriodIndex`` is checked: other
    labels, such as trade numbers after a ``groupby``, say nothing about time,
    and NumPy arrays carry no dates.
    """
    if not isinstance(returns, (pd.Series, pd.DataFrame)):
        return
    index = returns.index
    if not isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex)):
        return
    missing = int(index.isna().sum())
    if missing:
        raise ValueError(
            f"the index has {missing} missing date(s); drop those rows or fill in "
            "their dates before calling"
        )
    if not index.is_unique:
        raise ValueError(
            "the index has repeated dates, which makes the sample look longer than it is; "
            "add up the rows of one day (groupby(level=0).sum() for returns) or drop the "
            "repeats before calling"
        )
    if len(index) > 1 and not index.is_monotonic_increasing:
        raise ValueError(
            "rows must be in time order, oldest first; sort the input with "
            "returns.sort_index() before calling"
        )


def on_its_side(returns: Any, benchmark: Any) -> str | None:
    """Say why ``returns`` looks like it has trials in its rows, or return ``None``.

    A table on its side is a valid matrix, so the tests would run and answer a different
    question. The sign is dates as column names, or far more columns than rows. A benchmark
    series with one value per row settles the matter: the rows are periods.
    """
    if np.ndim(returns) != 2 or np.ndim(benchmark) > 0:
        return None
    n_rows, n_columns = np.shape(returns)
    advice = (
        "The tests need one row per period (or match) and one column per trial. If the table is "
        "on its side, turn it with returns.T, because the p-values answer another question."
    )
    if isinstance(returns, pd.DataFrame) and _all_dates(returns.columns):
        return f"The column names of returns are dates. {advice}"
    if n_columns >= 10 * n_rows or (n_rows < 30 and n_columns > n_rows):
        return f"returns has {n_columns} columns and only {n_rows} rows. {advice}"
    return None


def _all_dates(labels: pd.Index) -> bool:
    if len(labels) < 2:  # one column cannot show that the trials are in the rows
        return False
    if isinstance(labels, (pd.DatetimeIndex, pd.PeriodIndex)):
        return True
    return all(isinstance(label, datetime.date) for label in labels)
