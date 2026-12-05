"""Audit signal functions for lookahead and sensitivity to available history."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from numbers import Integral

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_integer_dtype, is_numeric_dtype

from overfit_audit._resample import as_rng

__all__ = [
    "Failure",
    "LookaheadReport",
    "check_future_perturbation",
    "check_truncation",
    "check_warmup",
]

_Signal = Callable[[pd.DataFrame], pd.Series | pd.DataFrame]
_Seed = int | np.random.Generator | None
_MAX_FAILURES = 100


@dataclass(frozen=True)
class Failure:
    """One mismatched signal value at a given cut or start position."""

    check: str
    cut: int
    row_label: object
    column: object
    full_value: object
    other_value: object

    def to_dict(self) -> dict[str, object]:
        """Serialize one mismatch from a leakage or warm-up audit.

        Returns
        -------
        dict
            Failure fields with labels and values converted to JSON-safe forms.

        References
        ----------
        Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
        machine-learning-based science, Patterns 4(9), 100804.
        """
        return {
            "check": self.check,
            "cut": self.cut,
            "row_label": _json_value(self.row_label),
            "column": _json_value(self.column),
            "full_value": _json_value(self.full_value),
            "other_value": _json_value(self.other_value),
        }


@dataclass(frozen=True)
class LookaheadReport:
    """Audit status, number of signal values compared, and up to 100 mismatches."""

    ok: bool
    n_compared: int
    failures: list[Failure]

    def to_dict(self) -> dict[str, object]:
        """Serialize the audit result.

        Returns
        -------
        dict
            Audit status, comparison count, and JSON-safe failure records.

        References
        ----------
        Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
        machine-learning-based science, Patterns 4(9), 100804.
        """
        return {
            "ok": self.ok,
            "n_compared": self.n_compared,
            "failures": [failure.to_dict() for failure in self.failures],
        }

    def raise_if_failed(self) -> None:
        """Raise an assertion with the first mismatch if the audit failed.

        Raises
        ------
        AssertionError
            If the audit detected at least one mismatch.

        References
        ----------
        Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
        machine-learning-based science, Patterns 4(9), 100804.
        """
        if not self.ok:
            first = self.failures[0]
            raise AssertionError(
                f"{first.check} failed at cut or start {first.cut}, "
                f"row {first.row_label!r}, column {first.column!r}. "
                f"Full output {first.full_value!r}, comparison output {first.other_value!r}."
            )


def check_truncation(
    fn: _Signal,
    data: pd.DataFrame,
    cuts: Iterable[int] | None = None,
    n_cuts: int = 40,
    seed: _Seed = 0,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> LookaheadReport:
    """Compare full-run outputs with runs that omit future rows.

    Parameters
    ----------
    fn : callable
        Signal function returning a Series or DataFrame with its input index.
    data : pandas.DataFrame
        Observations ordered from oldest to newest.
    cuts : iterable of int, optional
        Positions of the first omitted row, between 1 and `len(data) - 1`.
    n_cuts : int, default 40
        Maximum number of distinct random cuts when `cuts` is omitted.
    seed : int, numpy.random.Generator or None, default 0
        Random seed or generator used to sample cuts.
    rtol, atol : float
        Relative and absolute tolerances for numeric outputs.

    Returns
    -------
    LookaheadReport
        Comparisons of `fn(data.iloc[:c])` with the first `c` full-run outputs.
        A numeric pair matches when `abs(other - full) <= atol + rtol * abs(full)`
        or both values are missing.

    References
    ----------
    Lopez de Prado (2018), Advances in Financial Machine Learning, chapter 7.
    Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
    machine-learning-based science, Patterns 4(9), 100804.
    """
    _validate_inputs(data, rtol, atol)
    positions = _cuts(len(data), cuts, n_cuts, as_rng(seed))
    full = _run_signal(fn, data)
    failures: list[Failure] = []
    n_compared = 0

    for cut in positions:
        other = _run_signal(fn, data.iloc[:cut])
        n_compared += _compare(full.iloc[:cut], other, "truncation", cut, rtol, atol, failures)

    return LookaheadReport(not failures, n_compared, failures)


def check_future_perturbation(
    fn: _Signal,
    data: pd.DataFrame,
    cuts: Iterable[int] | None = None,
    n_cuts: int = 20,
    seed: _Seed = 0,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> LookaheadReport:
    """Check whether changing future rows affects earlier outputs.

    Parameters
    ----------
    fn : callable
        Signal function returning a Series or DataFrame with its input index.
    data : pandas.DataFrame
        Observations ordered from oldest to newest.
    cuts : iterable of int, optional
        Positions of the first perturbed row, between 1 and `len(data) - 1`.
    n_cuts : int, default 20
        Maximum number of distinct random cuts when `cuts` is omitted.
    seed : int, numpy.random.Generator or None, default 0
        Random seed or generator used for sampling, permutation, and scaling.
    rtol, atol : float
        Relative and absolute tolerances for numeric outputs.

    Returns
    -------
    LookaheadReport
        Comparisons of outputs before each cut after permuting the later rows
        and multiplying their numeric values by independent uniform factors
        in `[0.5, 1.5]`. A numeric pair matches when
        `abs(other - full) <= atol + rtol * abs(full)` or both values are missing.

    References
    ----------
    Lopez de Prado (2018), Advances in Financial Machine Learning, chapter 7.
    Kapoor and Narayanan (2023), Leakage and the reproducibility crisis in
    machine-learning-based science, Patterns 4(9), 100804.
    """
    _validate_inputs(data, rtol, atol)
    rng = as_rng(seed)
    positions = _cuts(len(data), cuts, n_cuts, rng)
    numeric_columns = [
        i
        for i, dtype in enumerate(data.dtypes)
        if is_numeric_dtype(dtype) and not is_bool_dtype(dtype)
    ]
    wide_integers = {i for i in numeric_columns if _needs_exact_integers(data.iloc[:, i])}
    prefix_data = data
    if wide_integers:
        # Keep integers that could round when the scaled suffix promotes the column.
        prefix_data = data.copy()
        for column in wide_integers:
            prefix_data.isetitem(column, data.iloc[:, column].astype(object))
    full = _run_signal(fn, data)
    failures: list[Failure] = []
    n_compared = 0

    for cut in positions:
        future = data.iloc[cut + rng.permutation(len(data) - cut)].copy()
        future.index = data.index[cut:]
        factors = rng.uniform(0.5, 1.5, size=(len(future), len(numeric_columns)))
        for column, scale in zip(numeric_columns, factors.T, strict=True):
            scaled = future.iloc[:, column] * scale
            future.isetitem(column, scaled.astype(object) if column in wide_integers else scaled)

        perturbed = pd.concat([prefix_data.iloc[:cut], future])
        other = _run_signal(fn, perturbed)
        n_compared += _compare(
            full.iloc[:cut], other.iloc[:cut], "future_perturbation", cut, rtol, atol, failures
        )

    return LookaheadReport(not failures, n_compared, failures)


def check_warmup(
    fn: _Signal,
    data: pd.DataFrame,
    starts: Iterable[int],
    last: int = 1,
    rtol: float = 1e-6,
    atol: float = 1e-12,
) -> LookaheadReport:
    """Check how much starting history affects the latest signal outputs.

    Parameters
    ----------
    fn : callable
        Signal function returning a Series or DataFrame with its input index.
    data : pandas.DataFrame
        Observations ordered from oldest to newest.
    starts : iterable of int
        First row positions for the shortened runs, between 0 and
        `len(data) - last`.
    last : int, default 1
        Number of final rows to compare per starting position.
    rtol, atol : float
        Relative and absolute tolerances for numeric outputs.

    Returns
    -------
    LookaheadReport
        Comparisons of the final `last` outputs of `fn(data.iloc[s:])` and the
        full run. A numeric pair matches when
        `abs(other - full) <= atol + rtol * abs(full)` or both values are missing.

    References
    ----------
    Hunter (1986), The exponentially weighted moving average, Journal of
    Quality Technology 18(4), 203–210.
    """
    _validate_inputs(data, rtol, atol)
    if not _integer(last) or not 1 <= last <= len(data):
        raise ValueError("last must be a positive integer no greater than the number of rows")
    positions = _positions(starts, "starts", 0, len(data) - last)
    full = _run_signal(fn, data).iloc[-last:]
    failures: list[Failure] = []
    n_compared = 0

    for start in positions:
        other = _run_signal(fn, data.iloc[start:]).iloc[-last:]
        n_compared += _compare(full, other, "warmup", start, rtol, atol, failures)

    return LookaheadReport(not failures, n_compared, failures)


def _validate_inputs(data: pd.DataFrame, rtol: float, atol: float) -> None:
    if not isinstance(data, pd.DataFrame) or len(data) == 0:
        raise ValueError("data must be a pandas DataFrame with rows in time order")
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol >= 0 and atol >= 0):
        raise ValueError("rtol and atol must be finite and non-negative")


def _integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _needs_exact_integers(values: pd.Series) -> bool:
    return is_integer_dtype(values.dtype) and (values.gt(2**53).any() or values.lt(-(2**53)).any())


def _positions(values: Iterable[int], name: str, low: int, high: int) -> list[int]:
    positions = list(values)
    if not positions or any(not _integer(value) or not low <= value <= high for value in positions):
        raise ValueError(f"{name} must contain integer positions between {low} and {high}")
    return [int(value) for value in positions]


def _cuts(
    n_obs: int, cuts: Iterable[int] | None, n_cuts: int, rng: np.random.Generator
) -> list[int]:
    if n_obs < 2:
        raise ValueError("data must contain at least two rows to compare a prefix")
    if cuts is not None:
        return _positions(cuts, "cuts", 1, n_obs - 1)
    if not _integer(n_cuts) or n_cuts < 1:
        raise ValueError("n_cuts must be a positive integer")
    picks = rng.choice(n_obs - 1, size=min(n_cuts, n_obs - 1), replace=False) + 1
    return np.sort(picks).tolist()


def _run_signal(fn: _Signal, data: pd.DataFrame) -> pd.Series | pd.DataFrame:
    result = fn(data.copy())
    if not isinstance(result, (pd.Series, pd.DataFrame)):
        raise ValueError("fn must return a pandas Series or DataFrame")
    if not result.index.equals(data.index):
        raise ValueError("fn must return the input index in the same order")
    if isinstance(result, pd.DataFrame) and len(result.columns) == 0:
        raise ValueError("fn must return at least one signal column")
    return result


def _compare(
    full: pd.Series | pd.DataFrame,
    other: pd.Series | pd.DataFrame,
    check: str,
    cut: int,
    rtol: float,
    atol: float,
    failures: list[Failure],
) -> int:
    if isinstance(full, pd.Series) and isinstance(other, pd.Series):
        full_frame = full.to_frame()
        other_frame = other.to_frame()
        labels = [full.name]
    elif isinstance(full, pd.DataFrame) and isinstance(other, pd.DataFrame):
        if not full.columns.equals(other.columns):
            raise ValueError("fn must return the same DataFrame columns on every run")
        full_frame, other_frame = full, other
        labels = full.columns
    else:
        raise ValueError("fn must return the same pandas output type on every run")

    mismatches = np.column_stack(
        [
            ~_matches(full_frame.iloc[:, i], other_frame.iloc[:, i], rtol, atol)
            for i in range(len(labels))
        ]
    )
    remaining = _MAX_FAILURES - len(failures)
    if remaining:
        for cell in np.flatnonzero(mismatches)[:remaining]:
            row, column = divmod(cell, len(labels))
            failures.append(
                Failure(
                    check,
                    cut,
                    full_frame.index[row],
                    labels[column],
                    full_frame.iat[row, column],
                    other_frame.iat[row, column],
                )
            )

    return full_frame.size


def _matches(full: pd.Series, other: pd.Series, rtol: float, atol: float) -> np.ndarray:
    if (rtol or atol) and all(
        is_numeric_dtype(dtype) and not is_bool_dtype(dtype) for dtype in (full.dtype, other.dtype)
    ):
        dtype = (
            np.complex128
            if is_complex_dtype(full.dtype) or is_complex_dtype(other.dtype)
            else np.float64
        )
        return np.isclose(
            other.to_numpy(dtype=dtype, na_value=np.nan),
            full.to_numpy(dtype=dtype, na_value=np.nan),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )

    full_values = full.to_numpy(dtype=object)
    other_values = other.to_numpy(dtype=object)
    missing_full = pd.isna(full_values)
    missing_other = pd.isna(other_values)
    present = ~(missing_full | missing_other)
    matches = missing_full & missing_other
    matches[present] = full_values[present] == other_values[present]
    return matches


def _json_value(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return None
        result = float(value)
        return result if np.isfinite(result) else str(result)
    if isinstance(value, (date, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)
