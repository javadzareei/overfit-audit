"""Synthetic market returns and false-positive calibration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import binomtest

from overfit_audit._resample import as_rng, stationary_bootstrap_indices
from overfit_audit._validation import as_returns_2d

__all__ = [
    "FalsePositiveRate",
    "TradeNull",
    "block_bootstrap",
    "draw_entries",
    "false_positive_rate",
    "garch11",
    "gbm",
    "random_trade_null",
    "simulate_trades",
]

_Sample = TypeVar("_Sample")


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def gbm(
    n_obs: int,
    n_assets: int = 1,
    mu: float = 0.0,
    sigma: float = 0.01,
    corr: ArrayLike | None = None,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Draw simple returns from geometric Brownian motion.

    Each return is ``expm1(mu - sigma**2 / 2 + sigma * Z)`` for a standard
    normal innovation ``Z``. Rows are independent. Within a row the normal
    innovations have correlation matrix ``corr``.

    Parameters
    ----------
    n_obs : int
        Number of periods to simulate.
    n_assets : int, default 1
        Number of assets to simulate.
    mu : float, default 0.0
        Per-period drift of the geometric Brownian motion.
    sigma : float, default 0.01
        Nonnegative per-period volatility of log returns.
    corr : array_like or None, default None
        Positive semidefinite correlation matrix of shape
        ``(n_assets, n_assets)``. ``None`` gives independent assets.
    seed : int or numpy.random.Generator or None, default None
        Seed or generator for the normal innovations.

    Returns
    -------
    numpy.ndarray
        Simple returns of shape ``(n_obs, n_assets)`` or ``(n_obs,)`` when
        simulating one asset.

    References
    ----------
    Black, F. and Scholes, M. (1973). The pricing of options and corporate
    liabilities. Journal of Political Economy, 81(3), 637–654.
    """
    n_obs = _positive_int(n_obs, "n_obs")
    n_assets = _positive_int(n_assets, "n_assets")
    if not np.isfinite(mu):
        raise ValueError("mu must be finite")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and nonnegative")

    rng = as_rng(seed)
    if corr is None:
        innovations = rng.standard_normal((n_obs, n_assets))
    else:
        matrix = np.asarray(corr, dtype=np.float64)
        if matrix.shape != (n_assets, n_assets) or not np.isfinite(matrix).all():
            raise ValueError("corr must be a finite matrix of shape (n_assets, n_assets)")
        if not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12) or not np.allclose(
            np.diag(matrix), 1.0, rtol=0, atol=1e-12
        ):
            raise ValueError("corr must be symmetric with a unit diagonal")
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        if eigenvalues[0] < -1e-12:
            raise ValueError("corr must be positive semidefinite")
        factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
        innovations = rng.standard_normal((n_obs, n_assets)) @ factor.T

    returns = np.expm1(mu - 0.5 * sigma * sigma + sigma * innovations)
    return returns[:, 0] if n_assets == 1 else returns


def garch11(
    n_obs: int,
    omega: float = 1e-6,
    alpha: float = 0.08,
    beta: float = 0.9,
    df: float = 5.0,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Draw returns from a Student-t GARCH(1,1) model of log returns.

    Log returns are ``x[t] = sqrt(h[t]) * z[t]``, with conditional variance
    ``h[t] = omega + alpha * x[t-1]**2 + beta * h[t-1]`` and initial variance
    ``omega / (1 - alpha - beta)``. Each ``z[t]`` is a Student-t draw scaled
    by ``sqrt((df - 2) / df)`` to give unit variance. The function returns
    simple returns ``exp(x[t]) - 1``, which are always above ``-1``, so a
    price path built from them stays positive however heavy the tails.

    Parameters
    ----------
    n_obs : int
        Number of periods to simulate.
    omega : float, default 1e-6
        Positive variance intercept.
    alpha : float, default 0.08
        Nonnegative coefficient on the previous squared return.
    beta : float, default 0.9
        Nonnegative coefficient on the previous variance. The sum of
        ``alpha`` and ``beta`` must be less than one.
    df : float, default 5.0
        Degrees of freedom of the Student-t innovations. Must exceed two.
    seed : int or numpy.random.Generator or None, default None
        Seed or generator for the Student-t draws.

    Returns
    -------
    numpy.ndarray
        Simple returns of shape ``(n_obs,)``, each greater than ``-1``.

    References
    ----------
    Bollerslev, T. (1986). Generalized autoregressive conditional
    heteroskedasticity. Journal of Econometrics, 31(3), 307–327.
    Bollerslev, T. (1987). A conditionally heteroskedastic time series model
    for speculative prices and rates of return. Review of Economics and
    Statistics, 69(3), 542–547.
    """
    n_obs = _positive_int(n_obs, "n_obs")
    if not np.isfinite(omega) or omega <= 0.0:
        raise ValueError("omega must be finite and positive")
    persistence = alpha + beta
    if alpha < 0.0 or beta < 0.0 or not 0.0 <= persistence < 1.0:
        raise ValueError("alpha and beta must be nonnegative and sum to less than one")
    if not np.isfinite(df) or df <= 2.0:
        raise ValueError("df must be finite and greater than two")

    innovations = as_rng(seed).standard_t(df, size=n_obs) * np.sqrt((df - 2.0) / df)
    variance = np.full(n_obs, omega, dtype=np.float64)
    variance[0] = omega / (1.0 - persistence)
    multiplier = np.zeros(n_obs)
    multiplier[1:] = beta + alpha * innovations[:-1] ** 2

    # Each variance update is an affine map (intercept, multiplier).
    # Compose maps in doubling spans until each includes the initial variance.
    span = 1
    while span < n_obs:
        variance[span:] += multiplier[span:] * variance[:-span]
        multiplier[span:] *= multiplier[:-span]
        span *= 2

    return np.expm1(np.sqrt(variance) * innovations)


def block_bootstrap(
    returns: ArrayLike | pd.Series | pd.DataFrame,
    n_obs: int | None = None,
    mean_block: float = 20.0,
    demean: bool = True,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Draw a stationary bootstrap sample of whole return rows.

    The first index is uniform over the source rows. At each following step,
    restart at a uniform row with probability ``1 / mean_block`` or advance
    to the next row, wrapping to the beginning when needed. Demeaning uses
    the source means before sampling, so the expected sample mean is zero.

    Parameters
    ----------
    returns : array_like, pandas.Series or pandas.DataFrame
        Finite, nonconstant simple returns in time order, with at least two
        source periods. A two-dimensional input has one asset per column.
    n_obs : int or None, default None
        Number of output periods. ``None`` uses the source length.
    mean_block : float, default 20.0
        Mean geometric block length in periods. Must be finite and at least one.
    demean : bool, default True
        Subtract each column's source mean before resampling.
    seed : int or numpy.random.Generator or None, default None
        Seed or generator for the stationary bootstrap.

    Returns
    -------
    numpy.ndarray
        Sample of shape ``(n_obs, n_assets)`` or ``(n_obs,)`` for one asset.

    References
    ----------
    Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap.
    Journal of the American Statistical Association, 89(428), 1303–1313.
    """
    source = as_returns_2d(returns)
    if np.any(source.min(axis=0) == source.max(axis=0)):
        raise ValueError("returns contains a constant series. Every column must vary")
    if not np.isfinite(mean_block) or mean_block < 1.0:
        raise ValueError("mean_block must be finite and at least one")

    n_source, n_assets = source.shape
    n_obs = n_source if n_obs is None else _positive_int(n_obs, "n_obs")
    if demean:
        source = source - source.mean(axis=0)

    # On a whole number of source cycles, uniform restarts and circular advances
    # remain uniform restarts and circular advances when folded onto the source.
    draw_length = ((n_obs + n_source - 1) // n_source) * n_source
    indices = stationary_bootstrap_indices(draw_length, 1, mean_block, seed)[0, :n_obs] % n_source
    sample = source[indices]
    return sample[:, 0] if n_assets == 1 else sample


@dataclass(frozen=True)
class FalsePositiveRate:
    """Discovery frequency and exact 95% binomial interval on null samples.

    Attributes
    ----------
    rate : float
        Fraction of generated samples with a discovery.
    n_hits : int
        Number of samples with a discovery.
    n_series : int
        Number of generated samples.
    ci_low, ci_high : float
        Lower and upper endpoints of the Clopper–Pearson interval.
    """

    rate: float
    n_hits: int
    n_series: int
    ci_low: float
    ci_high: float

    def to_dict(self) -> dict[str, float | int]:
        """Return the discovery counts, rate and Clopper–Pearson (1934) interval.

        Returns
        -------
        dict of str to float or int
            JSON-safe field names and values.
        """
        return asdict(self)


def false_positive_rate(
    pipeline: Callable[[_Sample], bool | np.bool_],
    generator: Callable[[np.random.Generator], _Sample],
    n_series: int = 300,
    seed: int | np.random.Generator | None = 0,
) -> FalsePositiveRate:
    """Measure how often a pipeline reports a discovery on null samples.

    The estimated false-positive rate is ``n_hits / n_series``. Its exact
    two-sided 95% Clopper–Pearson interval comes from the binomial count of
    discoveries.

    Parameters
    ----------
    pipeline : callable
        Receives each sample in the format provided by ``generator`` and
        returns whether it yielded a discovery.
    generator : callable
        Receives the same advancing NumPy generator at each draw and returns
        an independent sample under the chosen null.
    n_series : int, default 300
        Number of samples to generate and evaluate.
    seed : int or numpy.random.Generator or None, default 0
        Seed or generator passed to the null generator.

    Returns
    -------
    FalsePositiveRate
        Discovery rate, counts and exact 95% confidence limits.

    References
    ----------
    Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial
    limits illustrated in the case of the binomial. Biometrika, 26(4), 404–413.
    """
    n_series = _positive_int(n_series, "n_series")
    rng = as_rng(seed)
    n_hits = sum(bool(pipeline(generator(rng))) for _ in range(n_series))
    interval = binomtest(n_hits, n_series).proportion_ci(confidence_level=0.95, method="exact")
    return FalsePositiveRate(
        rate=n_hits / n_series,
        n_hits=n_hits,
        n_series=n_series,
        ci_low=float(interval.low),
        ci_high=float(interval.high),
    )


_TRADE_REQUIRED_COLUMNS = ("entry", "side", "stop", "target", "max_bars")
_DRAW_REQUIRED_COLUMNS = ("entry", "max_bars")


# Observed and null statistics this close are equal up to floating-point
# rounding and count as ties.
_TIE_RTOL = 1e-9
_TIE_ATOL = 1e-12


def _format_row(row_pos: int, row_label: Any) -> str:
    if not isinstance(row_label, (bool, np.bool_)) and row_label == row_pos:
        return f"row {row_pos}"
    return f"row {row_pos} (index {row_label!r})"


def _check_not_missing(col: pd.Series, name: str, row_index: pd.Index) -> None:
    is_na = col.isna().to_numpy(dtype=bool)
    if is_na.any():
        bad = int(np.flatnonzero(is_na)[0])
        raise ValueError(f"trades['{name}'] is missing at {_format_row(bad, row_index[bad])}")


def _check_datetime_index_order(index: pd.Index, name: str) -> None:
    if not isinstance(index, pd.DatetimeIndex):
        return
    if not index.is_unique:
        raise ValueError(f"{name} must not contain duplicate timestamps")
    if not index.is_monotonic_increasing:
        raise ValueError(f"{name} must be strictly increasing (sorted oldest first)")


def _as_price_array(values: ArrayLike | pd.Series, name: str) -> np.ndarray:
    raw = values.to_numpy() if isinstance(values, pd.Series) else np.asarray(values)
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} must be numeric, not boolean")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a 1-D numeric array") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr.ndim}-D")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def _validate_prices(
    high: ArrayLike | pd.Series,
    low: ArrayLike | pd.Series,
    close: ArrayLike | pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Index]:
    series_inputs = [s for s in (high, low, close) if isinstance(s, pd.Series)]
    if len(series_inputs) > 1:
        first_index = series_inputs[0].index
        for other in series_inputs[1:]:
            if not other.index.equals(first_index):
                raise ValueError("high, low, and close Series must share the same index")

    high_arr = _as_price_array(high, "high")
    low_arr = _as_price_array(low, "low")
    close_arr = _as_price_array(close, "close")

    if not (high_arr.size == low_arr.size == close_arr.size):
        raise ValueError(
            "high, low, and close must have equal length, "
            f"got {high_arr.size}, {low_arr.size}, {close_arr.size}"
        )
    if not (
        np.isfinite(high_arr).all()
        and np.isfinite(low_arr).all()
        and np.isfinite(close_arr).all()
    ):
        raise ValueError("high, low, and close must be finite")
    if not ((high_arr > 0.0).all() and (low_arr > 0.0).all() and (close_arr > 0.0).all()):
        raise ValueError("high, low, and close must be strictly positive")
    if np.any(low_arr > high_arr):
        raise ValueError("prices must satisfy low <= high")
    if np.any((close_arr < low_arr) | (close_arr > high_arr)):
        raise ValueError("prices must satisfy low <= close <= high")

    price_index: pd.Index = (
        series_inputs[0].index if series_inputs else pd.RangeIndex(close_arr.size)
    )
    if isinstance(price_index, pd.DatetimeIndex) and price_index.isna().any():
        raise ValueError("price DatetimeIndex must not contain NaT values")
    _check_datetime_index_order(price_index, "price DatetimeIndex")
    return high_arr, low_arr, close_arr, price_index


def _validate_index(index: pd.Index | ArrayLike) -> pd.Index:
    if isinstance(index, pd.Index):
        idx = index
    else:
        arr = np.asarray(index)
        if arr.ndim != 1:
            raise ValueError(f"index must be 1-D, got {arr.ndim}-D")
        idx = pd.Index(index)
    if len(idx) == 0:
        raise ValueError("index must not be empty")
    if isinstance(idx, pd.DatetimeIndex) and idx.isna().any():
        raise ValueError("DatetimeIndex must not contain NaT values")
    _check_datetime_index_order(idx, "DatetimeIndex")
    return idx


def _validate_window(window: Any, index: pd.Index) -> Literal["month", "all"] | int:
    if isinstance(window, str):
        if window == "month":
            if not isinstance(index, pd.DatetimeIndex):
                raise ValueError("window='month' requires a DatetimeIndex")
            return "month"
        if window == "all":
            return "all"
        raise ValueError(f"window must be 'month', 'all', or a positive integer, got {window!r}")
    if not isinstance(window, (bool, np.bool_)) and isinstance(window, (int, np.integer)):
        width = int(window)
        if width < 1:
            raise ValueError(f"window must be a positive integer, got {window!r}")
        return width
    raise ValueError(f"window must be 'month', 'all', or a positive integer, got {window!r}")


def _validate_cost(cost: Any) -> float:
    if isinstance(cost, (bool, np.bool_)) or not isinstance(
        cost, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"cost must be a finite nonnegative number, got {cost!r}")
    cost_val = float(cost)
    if not np.isfinite(cost_val) or cost_val < 0.0:
        raise ValueError(f"cost must be finite and nonnegative, got {cost!r}")
    return cost_val


def _validate_trades_frame(trades: Any, required_columns: tuple[str, ...]) -> pd.DataFrame:
    if not isinstance(trades, pd.DataFrame):
        raise ValueError("trades must be a pandas DataFrame")
    missing = [col for col in required_columns if col not in trades.columns]
    if missing:
        raise ValueError(f"trades is missing required columns: {', '.join(missing)}")
    if len(trades) == 0:
        raise ValueError("trades must contain at least one row")
    return trades


def _resolve_timestamp_entries(
    col: pd.Series, row_index: pd.Index, price_index: pd.Index
) -> np.ndarray:
    if not isinstance(price_index, pd.DatetimeIndex):
        raise ValueError("timestamp entries require prices as pandas Series with a DatetimeIndex")
    if not price_index.is_unique:
        raise ValueError("price DatetimeIndex must not contain duplicate timestamps")
    is_na = col.isna().to_numpy()
    if is_na.any():
        bad = int(np.flatnonzero(is_na)[0])
        raise ValueError(f"trades['entry'] contains NaT at {_format_row(bad, row_index[bad])}")
    try:
        ts_index = pd.DatetimeIndex(col)
        positions = price_index.get_indexer(ts_index)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"trades['entry'] timestamps do not match the price DatetimeIndex: {exc}"
        ) from exc
    missing = positions < 0
    if missing.any():
        bad = int(np.flatnonzero(missing)[0])
        raise ValueError(
            f"trades['entry'] timestamp {col.iloc[bad]!r} at "
            f"{_format_row(bad, row_index[bad])} is not in the price index"
        )
    return positions.astype(np.int64, copy=False)


def _parse_entries(col: pd.Series, row_index: pd.Index, price_index: pd.Index) -> np.ndarray:
    n_bars = len(price_index)
    if pd.api.types.is_bool_dtype(col.dtype):
        raise ValueError("trades['entry'] must contain integer bar positions or timestamps")
    if pd.api.types.is_integer_dtype(col.dtype):
        is_na = col.isna().to_numpy()
        if is_na.any():
            bad = int(np.flatnonzero(is_na)[0])
            raise ValueError(f"trades['entry'] is missing at {_format_row(bad, row_index[bad])}")
        positions = col.to_numpy(dtype=np.int64)
    elif pd.api.types.is_datetime64_any_dtype(col.dtype):
        return _resolve_timestamp_entries(col, row_index, price_index)
    elif pd.api.types.is_float_dtype(col.dtype):
        _check_not_missing(col, "entry", row_index)
        raise ValueError(
            "trades['entry'] must contain integer bar positions or timestamps, not floats"
        )
    else:
        values = col.tolist()
        for pos, val in enumerate(values):
            if pd.isna(val):
                raise ValueError(
                    f"trades['entry'] is missing at {_format_row(pos, row_index[pos])}"
                )
        if all(
            not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, np.integer))
            for v in values
        ):
            positions = np.array(values, dtype=np.int64)
        elif all(isinstance(v, (pd.Timestamp, np.datetime64, datetime)) for v in values):
            return _resolve_timestamp_entries(col, row_index, price_index)
        else:
            for pos, val in enumerate(values):
                is_int = not isinstance(val, (bool, np.bool_)) and isinstance(
                    val, (int, np.integer)
                )
                is_ts = isinstance(val, (pd.Timestamp, np.datetime64, datetime))
                if not (is_int or is_ts):
                    raise ValueError(
                        f"trades['entry'] has invalid value {val!r} at "
                        f"{_format_row(pos, row_index[pos])}"
                    )
            raise ValueError("trades['entry'] cannot mix integer positions and timestamps")

    out_of_range = (positions < 0) | (positions >= n_bars)
    if out_of_range.any():
        bad = int(np.flatnonzero(out_of_range)[0])
        raise ValueError(
            f"trades['entry'] at {_format_row(bad, row_index[bad])} is out of bounds: "
            f"{positions[bad]} not in [0, {n_bars - 1}]"
        )
    return positions


def _parse_max_bars(col: pd.Series, row_index: pd.Index) -> np.ndarray:
    _check_not_missing(col, "max_bars", row_index)
    if pd.api.types.is_bool_dtype(col.dtype) or pd.api.types.is_float_dtype(col.dtype):
        raise ValueError("trades['max_bars'] must contain positive integers")
    if pd.api.types.is_integer_dtype(col.dtype):
        vals = col.to_numpy(dtype=np.int64)
    else:
        values = col.tolist()
        parsed = np.empty(len(values), dtype=np.int64)
        for pos, val in enumerate(values):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                raise ValueError(
                    f"trades['max_bars'] must be a positive integer at "
                    f"{_format_row(pos, row_index[pos])}, got {val!r}"
                )
            parsed[pos] = int(val)
        vals = parsed
    invalid = vals < 1
    if invalid.any():
        bad = int(np.flatnonzero(invalid)[0])
        raise ValueError(
            f"trades['max_bars'] must be a positive integer at "
            f"{_format_row(bad, row_index[bad])}, got {vals[bad]!r}"
        )
    return vals


def _parse_side(col: pd.Series, row_index: pd.Index) -> np.ndarray:
    _check_not_missing(col, "side", row_index)
    if pd.api.types.is_bool_dtype(col.dtype):
        raise ValueError("trades['side'] must be 1/'long' or -1/'short', not booleans")
    if pd.api.types.is_integer_dtype(col.dtype):
        vals = col.to_numpy(dtype=np.int64)
        bad = (vals != 1) & (vals != -1)
        if bad.any():
            idx = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"trades['side'] must be 1/'long' or -1/'short' at "
                f"{_format_row(idx, row_index[idx])}, got {vals[idx]!r}"
            )
        return vals.astype(np.int8)

    out = np.empty(len(col), dtype=np.int8)
    for pos, val in enumerate(col.tolist()):
        if val == "long":
            out[pos] = 1
        elif val == "short":
            out[pos] = -1
        elif (
            not isinstance(val, (bool, np.bool_))
            and isinstance(val, (int, np.integer))
            and val in (1, -1)
        ):
            out[pos] = int(val)
        else:
            raise ValueError(
                f"trades['side'] must be 1/'long' or -1/'short' at "
                f"{_format_row(pos, row_index[pos])}, got {val!r}"
            )
    return out


def _parse_stop(col: pd.Series, row_index: pd.Index) -> np.ndarray:
    _check_not_missing(col, "stop", row_index)
    if pd.api.types.is_bool_dtype(col.dtype):
        raise ValueError("trades['stop'] must be finite and positive, not booleans")
    if pd.api.types.is_numeric_dtype(col.dtype):
        vals = col.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        vals = np.empty(len(col), dtype=np.float64)
        for pos, val in enumerate(col.tolist()):
            if isinstance(val, (bool, np.bool_)) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"trades['stop'] must be finite and positive at "
                    f"{_format_row(pos, row_index[pos])}, got {val!r}"
                )
            vals[pos] = float(val)
    bad = (~np.isfinite(vals)) | (vals <= 0.0)
    if bad.any():
        idx = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"trades['stop'] must be finite and positive at "
            f"{_format_row(idx, row_index[idx])}, got {col.iloc[idx]!r}"
        )
    return vals


def _target_missing(row_pos: int, row_label: Any) -> ValueError:
    return ValueError(
        f"trades['target'] is missing at {_format_row(row_pos, row_label)}; "
        "use NaN in a float column (not None or pd.NA) for no target"
    )


def _parse_target(col: pd.Series, row_index: pd.Index) -> np.ndarray:
    if pd.api.types.is_bool_dtype(col.dtype):
        raise ValueError("trades['target'] must be finite and positive or NaN, not booleans")
    if pd.api.types.is_extension_array_dtype(col.dtype):
        # Nullable dtypes store a missing value as pd.NA; only NaN means no target.
        is_na = col.isna().to_numpy(dtype=bool)
        if is_na.any():
            bad = int(np.flatnonzero(is_na)[0])
            raise _target_missing(bad, row_index[bad])
    if pd.api.types.is_numeric_dtype(col.dtype):
        vals = col.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        vals = np.empty(len(col), dtype=np.float64)
        for pos, val in enumerate(col.tolist()):
            if isinstance(val, (float, np.floating)) and np.isnan(val):
                vals[pos] = np.nan
            elif pd.isna(val):
                raise _target_missing(pos, row_index[pos])
            elif isinstance(val, (bool, np.bool_)) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"trades['target'] must be finite and positive or NaN at "
                    f"{_format_row(pos, row_index[pos])}, got {val!r}"
                )
            else:
                vals[pos] = float(val)
    bad = (~np.isnan(vals)) & ((~np.isfinite(vals)) | (vals <= 0.0))
    if bad.any():
        idx = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"trades['target'] must be finite and positive or NaN at "
            f"{_format_row(idx, row_index[idx])}, got {col.iloc[idx]!r}"
        )
    return vals


def _check_trade_room(
    entries: np.ndarray, max_bars: np.ndarray, row_index: pd.Index, n_bars: int
) -> None:
    over = entries + max_bars > n_bars - 1
    if over.any():
        bad = int(np.flatnonzero(over)[0])
        raise ValueError(
            f"trade at {_format_row(bad, row_index[bad])} has entry + max_bars "
            f"({int(entries[bad] + max_bars[bad])}) > len(close) - 1 ({n_bars - 1})"
        )


def _group_shapes(
    sides: np.ndarray,
    stops: np.ndarray,
    targets: np.ndarray,
    max_bars: np.ndarray,
) -> list[tuple[tuple[int, float, float | None, int], np.ndarray]]:
    groups: dict[tuple[int, float, float | None, int], list[int]] = {}
    for pos in range(len(sides)):
        target_val = float(targets[pos])
        key = (
            int(sides[pos]),
            float(stops[pos]),
            None if np.isnan(target_val) else target_val,
            int(max_bars[pos]),
        )
        groups.setdefault(key, []).append(pos)
    return [(key, np.array(cols, dtype=np.intp)) for key, cols in groups.items()]


def _build_rmq(
    values: np.ndarray,
    max_span: int,
    op: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> list[np.ndarray]:
    """Build a binary-lifting sparse table for range min/max queries up to ``max_span``."""
    tables = [values]
    max_power = max_span.bit_length() - 1
    for power in range(max_power):
        prev = tables[power]
        step = 1 << power
        tables.append(op(prev[:-step], prev[step:]))
    return tables


def _first_hit_bar(
    entries: np.ndarray,
    max_bars: int,
    levels: np.ndarray,
    tables: list[np.ndarray],
    *,
    is_le: bool,
) -> np.ndarray:
    """Return the first bar index in ``[entry + 1, entry + max_bars]`` hitting ``levels``.

    Returns ``entry + max_bars + 1`` when no bar in the holding window hits ``levels``.
    """
    pos = entries + 1
    end = pos + max_bars
    max_power = max_bars.bit_length() - 1
    for power in range(max_power, -1, -1):
        step = 1 << power
        table = tables[power]
        in_range = pos + step <= end
        if np.all(in_range):
            vals = table[pos]
            miss = vals > levels if is_le else vals < levels
            pos = np.where(miss, pos + step, pos)
        elif np.any(in_range):
            idx = np.flatnonzero(in_range)
            vals = table[pos[idx]]
            miss = vals > levels[idx] if is_le else vals < levels[idx]
            pos[idx[miss]] += step
    return pos


def _simulate_shape_at_entries(
    entries: np.ndarray,
    close: np.ndarray,
    rmq_low: list[np.ndarray] | None,
    rmq_high: list[np.ndarray] | None,
    side: int,
    stop: float,
    target: float | None,
    max_bars: int,
    cost: float,
) -> np.ndarray:
    entry_price = close[entries]
    end = entries + max_bars + 1

    if side == 1:
        assert rmq_low is not None
        stop_level = entry_price * (1.0 - stop)
        k_stop = _first_hit_bar(entries, max_bars, stop_level, rmq_low, is_le=True)
        if target is not None:
            assert rmq_high is not None
            target_level = entry_price * (1.0 + target)
            k_target = _first_hit_bar(entries, max_bars, target_level, rmq_high, is_le=False)
        else:
            k_target = end
    else:
        assert rmq_high is not None
        stop_level = entry_price * (1.0 + stop)
        k_stop = _first_hit_bar(entries, max_bars, stop_level, rmq_high, is_le=False)
        if target is not None:
            assert rmq_low is not None
            target_level = entry_price * (1.0 - target)
            k_target = _first_hit_bar(entries, max_bars, target_level, rmq_low, is_le=True)
        else:
            k_target = end

    # Pessimistic tie-breaking: if stop and target are reached on the same bar, stop wins.
    stop_wins = (k_stop < end) & (k_stop <= k_target)
    target_wins = (k_target < end) & (k_target < k_stop)

    r_out = np.empty(entries.size, dtype=np.float64)
    r_out[stop_wins] = -1.0
    if target is not None:
        r_out[target_wins] = target / stop
    time_exit = ~(stop_wins | target_wins)
    if np.any(time_exit):
        te_entries = entries[time_exit]
        ret = close[te_entries + max_bars] / entry_price[time_exit] - 1.0
        r_out[time_exit] = side * ret / stop

    if cost != 0.0:
        r_out -= cost / stop
    return r_out


def _build_needed_rmqs(
    high: np.ndarray,
    low: np.ndarray,
    shapes: list[tuple[tuple[int, float, float | None, int], np.ndarray]],
) -> tuple[list[np.ndarray] | None, list[np.ndarray] | None]:
    max_span = max(shape[3] for shape, _ in shapes)
    need_low = any(side == 1 or target is not None for (side, _, target, _), _ in shapes)
    need_high = any(side == -1 or target is not None for (side, _, target, _), _ in shapes)
    rmq_low = _build_rmq(low, max_span, np.minimum) if need_low else None
    rmq_high = _build_rmq(high, max_span, np.maximum) if need_high else None
    return rmq_low, rmq_high


def _canonical_order(*keys: np.ndarray) -> np.ndarray:
    """Stable row order sorted by ``keys`` (first key primary).

    Random draws are made in this order, so the draws a trade receives depend
    on the trade itself and not on its row position. Rows equal on every key
    are interchangeable.
    """
    return np.lexsort(tuple(reversed(keys)))


def _trade_order(
    entries: np.ndarray,
    sides: np.ndarray,
    stops: np.ndarray,
    targets: np.ndarray,
    max_bars: np.ndarray,
) -> np.ndarray:
    no_target = np.isnan(targets)
    return _canonical_order(
        entries, max_bars, sides, stops, no_target, np.where(no_target, 0.0, targets)
    )


def _draw_entries_validated(
    entries: np.ndarray,
    max_bars: np.ndarray,
    row_index: pd.Index,
    price_index: pd.Index,
    window: Literal["month", "all"] | int,
    n_sims: int,
    seed: int | np.random.Generator | None,
    order: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    n_bars = len(price_index)
    if order is None:
        order = _canonical_order(entries, max_bars)
    lo, hi = _candidate_bounds(entries, max_bars, row_index, price_index, window, n_bars)
    rng = as_rng(seed)
    drawn = np.empty((n_sims, entries.size), dtype=np.int64)
    drawn[:, order] = rng.integers(
        lo[order], hi[order], size=(n_sims, entries.size), dtype=np.int64
    )
    return drawn, int((hi - lo).min())


def _candidate_bounds(
    entries: np.ndarray,
    max_bars: np.ndarray,
    row_index: pd.Index,
    price_index: pd.Index,
    window: Literal["month", "all"] | int,
    n_bars: int,
) -> tuple[np.ndarray, np.ndarray]:
    if window == "all":
        hi = n_bars - max_bars
        invalid = hi <= 0
        if invalid.any():
            bad = int(np.flatnonzero(invalid)[0])
            raise ValueError(
                f"no candidate entries with max_bars room for {_format_row(bad, row_index[bad])}"
            )
        return np.zeros_like(hi), hi

    if isinstance(window, int):
        blocks = entries // window
        lo = blocks * window
        hi = np.minimum((blocks + 1) * window, n_bars - max_bars)
        invalid = hi <= lo
        if invalid.any():
            bad = int(np.flatnonzero(invalid)[0])
            raise ValueError(
                f"no candidate entries in window for {_format_row(bad, row_index[bad])}"
            )
        return lo, hi

    # window == "month"
    assert isinstance(price_index, pd.DatetimeIndex)
    month_keys = (
        price_index.year.to_numpy(dtype=np.int64) * 12
        + price_index.month.to_numpy(dtype=np.int64)
    )
    # The index is strictly increasing (checked on input), so each calendar
    # month is one contiguous run of bars.
    unique_keys, starts, counts = np.unique(month_keys, return_index=True, return_counts=True)
    trade_keys = month_keys[entries]
    key_idx = np.searchsorted(unique_keys, trade_keys)
    lo = starts[key_idx].astype(np.int64, copy=False)
    hi = np.minimum(lo + counts[key_idx], n_bars - max_bars)
    invalid = hi <= lo
    if invalid.any():
        bad = int(np.flatnonzero(invalid)[0])
        raise ValueError(
            f"no candidate entries in calendar month for {_format_row(bad, row_index[bad])}"
        )
    return lo, hi


def _trade_statistic(r: np.ndarray, statistic: str) -> np.ndarray:
    if statistic == "mean_r":
        return np.asarray(np.mean(r, axis=-1, dtype=np.float64))
    if statistic == "total_r":
        return np.asarray(np.sum(r, axis=-1, dtype=np.float64))
    if statistic == "sharpe_r":
        mean = np.asarray(np.mean(r, axis=-1, dtype=np.float64))
        is_constant = np.min(r, axis=-1) == np.max(r, axis=-1)
        std = np.std(r, axis=-1, ddof=1, dtype=np.float64)
        zero_std = is_constant | (std == 0.0)
        out = np.zeros_like(mean)
        valid = ~zero_std
        out[valid] = mean[valid] / std[valid]
        return out
    raise ValueError(f"statistic must be 'mean_r', 'total_r', or 'sharpe_r', got {statistic!r}")


@dataclass(frozen=True)
class TradeNull:
    """Result of the same-shape random-trade null test.

    Attributes
    ----------
    statistic : str
        Summary statistic evaluated on each trade history (``"mean_r"``,
        ``"total_r"`` or ``"sharpe_r"``).
    window : str or int
        Entry-randomisation window (``"month"``, ``"all"`` or positive block width).
    observed : float
        Statistic of the real trades evaluated with :func:`simulate_trades`.
    null_mean : float
        Mean of ``null_values``.
    null_std : float
        Sample standard deviation (``ddof=1``) of ``null_values``, or ``0.0``
        when ``n_sims == 1`` or all null values are equal.
    null_q05, null_q50, null_q95 : float
        5th, 50th and 95th percentiles of ``null_values``.
    p_value : float
        Monte Carlo p-value ``(1 + #{null >= observed}) / (n_sims + 1)``, where
        values equal up to rounding (``numpy.isclose`` with ``rtol=1e-9``,
        ``atol=1e-12``) count as ties.
    share_better : float
        Fraction of simulated histories strictly exceeding ``observed``
        beyond that tolerance, ``#{null > observed} / n_sims``.
    n_sims : int
        Number of simulated random-entry histories.
    n_trades : int
        Number of trades in each history.
    min_candidates : int or None
        Smallest number of eligible entry bars for any trade. A value of one
        means at least one entry cannot move across simulations.
    null_values : numpy.ndarray
        Simulated statistics of shape ``(n_sims,)``. Omitted from
        :meth:`to_dict`.
    """

    statistic: str
    window: str | int
    observed: float
    null_mean: float
    null_std: float
    null_q05: float
    null_q50: float
    null_q95: float
    p_value: float
    share_better: float
    n_sims: int
    n_trades: int
    null_values: np.ndarray
    min_candidates: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary dictionary without ``null_values``.

        Returns
        -------
        dict of str to Any
            Scalar result fields suitable for ``json.dumps``.
        """
        return {
            "statistic": self.statistic,
            "window": self.window,
            "observed": self.observed,
            "null_mean": self.null_mean,
            "null_std": self.null_std,
            "null_q05": self.null_q05,
            "null_q50": self.null_q50,
            "null_q95": self.null_q95,
            "p_value": self.p_value,
            "share_better": self.share_better,
            "n_sims": self.n_sims,
            "n_trades": self.n_trades,
            "min_candidates": self.min_candidates,
        }


def simulate_trades(
    trades: pd.DataFrame,
    high: ArrayLike | pd.Series,
    low: ArrayLike | pd.Series,
    close: ArrayLike | pd.Series,
    cost: float = 0.0,
) -> np.ndarray:
    """Evaluate R multiples for trades under deterministic OHLC bar rules.

    Each trade enters at ``e = close[i]`` and is checked on bars
    ``i + 1 .. i + max_bars`` in order. For a long trade (``side == 1`` or
    ``"long"``), the stop level is ``e * (1 - stop)`` and the target level is
    ``e * (1 + target)``; for a short trade (``side == -1`` or ``"short"``),
    the stop level is ``e * (1 + stop)`` and the target level is
    ``e * (1 - target)``. If a bar reaches the stop, the trade exits at the
    stop with ``R = -1`` even if the same bar also reaches the target
    (pessimistic tie-breaking). Otherwise, reaching the target exits with
    ``R = target / stop``. If neither level is reached within ``max_bars``
    bars, the trade exits at ``close[i + max_bars]`` with
    ``R = side * (close[i + max_bars] / e - 1) / stop``. Round-trip fractional
    cost is subtracted as ``R_net = R - cost / stop``.

    There is no open price, so a bar that gaps through the stop still fills
    at the stop level with ``R = -1``. Real fills after a gap are worse, so
    results can look better than live trading. Each trade is valued on its
    own: overlapping trades all count, with no capital or position limit.

    Parameters
    ----------
    trades : pandas.DataFrame
        One row per trade with columns ``entry`` (0-based bar position, or a
        timestamp in the price ``DatetimeIndex``), ``side`` (``1``/``"long"``
        or ``-1``/``"short"``), ``stop`` (positive fraction of entry price),
        ``target`` (positive fraction, or ``NaN`` for no target; ``None``
        and ``pd.NA`` are rejected) and
        ``max_bars`` (positive integer holding limit). pandas turns ``None``
        in a list of floats into ``NaN`` before this function sees it, so
        such a ``target`` means no target; only an object column keeps
        ``None``.
    high, low, close : array_like or pandas.Series
        Equal-length 1-D finite positive price arrays (or Series sharing the
        same index) satisfying ``low <= close <= high``. A ``DatetimeIndex``
        must be strictly increasing (no duplicate timestamps).
    cost : float, default 0.0
        Nonnegative round-trip transaction cost as a fraction of entry price.

    Returns
    -------
    numpy.ndarray
        Net R multiple for each trade, of shape ``(len(trades),)``.

    References
    ----------
    Aronson, D. R. (2006). Evidence-Based Technical Analysis: Applying the
    Scientific Method and Statistical Inference to Trading Signals. John Wiley
    & Sons.
    Masters, T. (2020). Permutation and Randomization Tests for Trading System
    Development: Algorithms in C++. Independently Published.
    """
    high_arr, low_arr, close_arr, price_index = _validate_prices(high, low, close)
    cost_val = _validate_cost(cost)
    frame = _validate_trades_frame(trades, _TRADE_REQUIRED_COLUMNS)

    entries = _parse_entries(frame["entry"], frame.index, price_index)
    sides = _parse_side(frame["side"], frame.index)
    stops = _parse_stop(frame["stop"], frame.index)
    targets = _parse_target(frame["target"], frame.index)
    max_bars = _parse_max_bars(frame["max_bars"], frame.index)
    _check_trade_room(entries, max_bars, frame.index, close_arr.size)

    shapes = _group_shapes(sides, stops, targets, max_bars)
    rmq_low, rmq_high = _build_needed_rmqs(high_arr, low_arr, shapes)

    r_out = np.empty(len(frame), dtype=np.float64)
    for (side, stop, target, horizon), cols in shapes:
        r_out[cols] = _simulate_shape_at_entries(
            entries[cols],
            close_arr,
            rmq_low,
            rmq_high,
            side,
            stop,
            target,
            horizon,
            cost_val,
        )
    return r_out


def draw_entries(
    trades: pd.DataFrame,
    index: pd.Index | ArrayLike,
    window: Literal["month", "all"] | int = "month",
    n_sims: int = 1000,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Draw random candidate entry bar positions preserving each trade's window.

    For each trade, candidate entries are all bars ``j`` satisfying
    ``j + max_bars <= len(index) - 1`` that fall in the same window as the
    trade's real entry: the same calendar year and month (``window="month"``),
    the same fixed-width block ``entry // window`` (positive integer
    ``window``), or any bar with room (``window="all"``). Each simulation
    draws one candidate per trade independently and uniformly. Draws are made
    in order of ``(entry, max_bars)``, so for a given ``seed`` the draws a trade
    receives do not depend on its row position. :func:`random_trade_null`
    orders its draws by ``(entry, max_bars, side, stop, target)`` instead, so
    when trades share ``entry`` and ``max_bars`` but differ in side, stop or
    target, this function with the same ``seed`` does not reproduce that
    null's draws.

    Parameters
    ----------
    trades : pandas.DataFrame
        One row per trade containing at least ``entry`` and ``max_bars``.
    index : pandas.Index or array_like
        1-D bar index whose length gives the number of bars. Must be a
        ``pandas.DatetimeIndex`` when ``window="month"`` or when ``entry``
        holds timestamps; a ``DatetimeIndex`` must be strictly increasing.
    window : {"month", "all"} or int, default "month"
        Entry-randomisation window.
    n_sims : int, default 1000
        Number of simulated entry histories to draw.
    seed : int or numpy.random.Generator or None, default None
        Seed or generator for the uniform candidate draws.

    Returns
    -------
    numpy.ndarray
        Integer 0-based bar positions of shape ``(n_sims, len(trades))``.

    References
    ----------
    Aronson, D. R. (2006). Evidence-Based Technical Analysis: Applying the
    Scientific Method and Statistical Inference to Trading Signals. John Wiley
    & Sons.
    Masters, T. (2020). Permutation and Randomization Tests for Trading System
    Development: Algorithms in C++. Independently Published.
    """
    idx = _validate_index(index)
    valid_window = _validate_window(window, idx)
    n_sims = _positive_int(n_sims, "n_sims")
    frame = _validate_trades_frame(trades, _DRAW_REQUIRED_COLUMNS)

    entries = _parse_entries(frame["entry"], frame.index, idx)
    max_bars = _parse_max_bars(frame["max_bars"], frame.index)
    draws, _ = _draw_entries_validated(
        entries, max_bars, frame.index, idx, valid_window, n_sims, seed
    )
    return draws


def random_trade_null(
    trades: pd.DataFrame,
    high: ArrayLike | pd.Series,
    low: ArrayLike | pd.Series,
    close: ArrayLike | pd.Series,
    window: Literal["month", "all"] | int = "month",
    statistic: Literal["mean_r", "total_r", "sharpe_r"] = "mean_r",
    n_sims: int = 1000,
    cost: float = 0.0,
    seed: int | np.random.Generator | None = None,
) -> TradeNull:
    """Test whether real trade entries beat same-shape trades at random times.

    Keeps the observed price path, market drift, calendar window, side, stop,
    target, holding limit and transaction cost fixed, and randomises only the
    entry bar of each trade within its window via :func:`draw_entries`. Both
    the observed statistic and every simulated null statistic are evaluated
    with the bar rules of :func:`simulate_trades`. The Monte Carlo p-value is
    ``(1 + #{null >= observed}) / (n_sims + 1)`` and the share of strictly
    better random histories is ``#{null > observed} / n_sims``. Null and
    observed values equal up to floating-point rounding (``numpy.isclose``
    with ``rtol=1e-9``, ``atol=1e-12``) count as ties. Draws are made and
    statistics summed in a fixed trade order (entry, max_bars, side, stop,
    target), so for a given ``seed`` the result does not depend on the row
    order of ``trades``. :func:`draw_entries` orders its draws by
    ``(entry, max_bars)`` only, so when trades share ``entry`` and
    ``max_bars`` but differ in side, stop or target, ``null_values`` cannot be
    rebuilt from ``draw_entries`` with the same ``seed``.

    Parameters
    ----------
    trades : pandas.DataFrame
        One row per trade with columns ``entry``, ``side``, ``stop``,
        ``target`` and ``max_bars``.
    high, low, close : array_like or pandas.Series
        Equal-length 1-D finite positive price arrays (or Series sharing the
        same index) satisfying ``low <= close <= high``. A ``DatetimeIndex``
        must be strictly increasing (no duplicate timestamps).
    window : {"month", "all"} or int, default "month"
        Entry-randomisation window: ``"month"`` (requires a
        ``DatetimeIndex``), positive integer block width, or ``"all"``.
    statistic : {"mean_r", "total_r", "sharpe_r"}, default "mean_r"
        Statistic computed over each trade history's R multiples.
        ``"sharpe_r"`` divides the mean by the sample standard deviation
        (``ddof=1``), returning ``0.0`` when the deviation is zero.
    n_sims : int, default 1000
        Number of random-entry simulations.
    cost : float, default 0.0
        Nonnegative round-trip transaction cost as a fraction of entry price.
    seed : int or numpy.random.Generator or None, default None
        Seed or generator for the random entry draws.

    Returns
    -------
    TradeNull
        Observed statistic, null distribution summary, p-value and raw
        ``null_values``.

    References
    ----------
    Aronson, D. R. (2006). Evidence-Based Technical Analysis: Applying the
    Scientific Method and Statistical Inference to Trading Signals. John Wiley
    & Sons.
    Masters, T. (2020). Permutation and Randomization Tests for Trading System
    Development: Algorithms in C++. Independently Published.
    """
    if statistic not in ("mean_r", "total_r", "sharpe_r"):
        raise ValueError(
            f"statistic must be 'mean_r', 'total_r', or 'sharpe_r', got {statistic!r}"
        )
    high_arr, low_arr, close_arr, price_index = _validate_prices(high, low, close)
    valid_window = _validate_window(window, price_index)
    n_sims = _positive_int(n_sims, "n_sims")
    cost_val = _validate_cost(cost)
    frame = _validate_trades_frame(trades, _TRADE_REQUIRED_COLUMNS)

    n_bars = close_arr.size
    n_trades = len(frame)
    if statistic == "sharpe_r" and n_trades < 2:
        raise ValueError("statistic='sharpe_r' requires at least 2 trades")

    entries = _parse_entries(frame["entry"], frame.index, price_index)
    sides = _parse_side(frame["side"], frame.index)
    stops = _parse_stop(frame["stop"], frame.index)
    targets = _parse_target(frame["target"], frame.index)
    max_bars = _parse_max_bars(frame["max_bars"], frame.index)
    _check_trade_room(entries, max_bars, frame.index, n_bars)

    order = _trade_order(entries, sides, stops, targets, max_bars)
    sim_entries, min_candidates = _draw_entries_validated(
        entries, max_bars, frame.index, price_index, valid_window, n_sims, seed, order
    )

    shapes = _group_shapes(sides, stops, targets, max_bars)
    rmq_low, rmq_high = _build_needed_rmqs(high_arr, low_arr, shapes)

    obs_r = np.empty(n_trades, dtype=np.float64)
    sim_r = np.empty((n_sims, n_trades), dtype=np.float64)

    for (side, stop, target, horizon), cols in shapes:
        n_valid = n_bars - horizon
        real_c = entries[cols]
        sim_c = sim_entries[:, cols]
        if cols.size * (n_sims + 1) >= n_valid // 2:
            all_bars = np.arange(n_valid, dtype=np.intp)
            r_table = _simulate_shape_at_entries(
                all_bars, close_arr, rmq_low, rmq_high, side, stop, target, horizon, cost_val
            )
            obs_r[cols] = r_table[real_c]
            sim_r[:, cols] = r_table[sim_c]
        else:
            used_bars, inv = np.unique(
                np.concatenate([real_c, sim_c.ravel()]), return_inverse=True
            )
            r_used = _simulate_shape_at_entries(
                used_bars, close_arr, rmq_low, rmq_high, side, stop, target, horizon, cost_val
            )
            n_c = cols.size
            obs_r[cols] = r_used[inv[:n_c]]
            sim_r[:, cols] = r_used[inv[n_c:]].reshape(n_sims, n_c)

    # Sum in the same trade order every time, so the row order of ``trades``
    # changes neither the draws nor the rounding of the statistics.
    observed = float(_trade_statistic(obs_r[None, order], statistic)[0])
    null_values = _trade_statistic(sim_r[:, order], statistic)

    null_mean = float(np.mean(null_values))
    if n_sims == 1 or null_values.min() == null_values.max():
        null_std = 0.0
    else:
        null_std = float(np.std(null_values, ddof=1))
    q05, q50, q95 = np.quantile(null_values, [0.05, 0.50, 0.95])
    # Statistics equal up to floating-point rounding are ties: a reordering of
    # the same trades must not move the p-value.
    tie = np.isclose(null_values, observed, rtol=_TIE_RTOL, atol=_TIE_ATOL)
    better = (null_values > observed) & ~tie
    p_value = float((1 + int(np.count_nonzero(better | tie))) / (n_sims + 1))
    share_better = float(int(np.count_nonzero(better)) / n_sims)

    return TradeNull(
        statistic=statistic,
        window=valid_window,
        observed=observed,
        null_mean=null_mean,
        null_std=null_std,
        null_q05=float(q05),
        null_q50=float(q50),
        null_q95=float(q95),
        p_value=p_value,
        share_better=share_better,
        n_sims=n_sims,
        n_trades=n_trades,
        null_values=null_values,
        min_candidates=min_candidates,
    )
