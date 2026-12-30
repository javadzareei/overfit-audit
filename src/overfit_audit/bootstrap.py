"""Stationary-bootstrap tests for multiple trials against a common benchmark."""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Hashable, Iterator
from dataclasses import asdict, dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.signal import correlate

from overfit_audit._resample import _index_batches, as_rng, stationary_bootstrap_indices
from overfit_audit._validation import (
    as_returns_1d,
    as_returns_2d,
    on_its_side,
    refuse_disorder,
)

__all__ = [
    "RealityCheckResult",
    "SPAResult",
    "StepMResult",
    "optimal_block_length",
    "reality_check",
    "score_differences",
    "spa",
    "stationary_bootstrap_indices",
    "stepm",
]

_Returns: TypeAlias = ArrayLike | pd.DataFrame | pd.Series
_Benchmark: TypeAlias = ArrayLike | pd.Series
_Seed: TypeAlias = int | np.random.Generator | None
_Studentize: TypeAlias = Literal["sample", "resample"]


def _json_label(label: Hashable) -> str | int | float | list[Any]:
    if isinstance(label, np.generic):
        label = label.item()
    if isinstance(label, (str, int)) or (isinstance(label, float) and math.isfinite(label)):
        return label
    if isinstance(label, tuple):
        return [_json_label(item) for item in label]
    return str(label)


@dataclass(frozen=True)
class RealityCheckResult:
    """White's maximum mean differential and its bootstrap p-value."""

    statistic: float
    p_value: float
    n_boot: int
    mean_block: float
    trial_names: list[Hashable]

    def to_dict(self) -> dict[str, Any]:
        """Serialize White's (2000) Reality Check result.

        Returns
        -------
        dict
            Result fields with JSON-safe trial names.
        """
        return asdict(self, dict_factory=_json_result)


@dataclass(frozen=True)
class SPAResult:
    """Hansen's observed statistic and the three bootstrap p-values."""

    statistic: float
    p_lower: float
    p_consistent: float
    p_upper: float
    n_boot: int
    mean_block: float
    trial_names: list[Hashable]

    def to_dict(self) -> dict[str, Any]:
        """Serialize Hansen's (2005) SPA result.

        Returns
        -------
        dict
            Result fields with JSON-safe trial names.
        """
        return asdict(self, dict_factory=_json_result)


@dataclass(frozen=True)
class StepMResult:
    """Romano and Wolf's StepM discoveries and the critical values used.

    Statistics and adjusted p-values follow the input trial order. Superior
    trials follow the order of discovery. ``critical_values[k]`` is the
    cutoff used in step ``k + 1``; the final value may be the cutoff of a
    stopping step that discovers no new trial.
    """

    statistics: list[float]
    adjusted_p_values: list[float]
    superior_trials: list[Hashable]
    critical_values: list[float]
    alpha: float
    n_boot: int
    mean_block: float
    trial_names: list[Hashable]

    def to_dict(self) -> dict[str, Any]:
        """Serialize Romano and Wolf's (2005) StepM result.

        Returns
        -------
        dict
            Result fields with JSON-safe trial and discovery names.
        """
        return asdict(self, dict_factory=_json_result)


def _json_result(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(fields)
    for field in ("trial_names", "superior_trials"):
        if field in result:
            result[field] = [_json_label(label) for label in result[field]]
    return result


def optimal_block_length(x: ArrayLike | pd.Series) -> float:
    """Estimate the optimal mean block length for a stationary bootstrap.

    Parameters
    ----------
    x : array-like
        One finite, nonconstant time series in chronological order.

    Returns
    -------
    float
        The stationary-bootstrap plug-in estimate, which can be below one.
        Use at least one when passing the result as a resampling block length.

    Notes
    -----
    For autocovariances gamma(k), the bandwidth M is chosen from consecutive
    small sample autocorrelations. With flat-top weights w(k), compute
    G = 2 sum(w(k) k gamma(k)) and S = gamma(0) + 2 sum(w(k) gamma(k)).
    The estimate is (T G**2 / S**2)**(1/3), capped for short samples, using
    the corrected variance constant 2 S**2.

    References
    ----------
    Politis and White (2004), Automatic block-length selection for the
    dependent bootstrap, Econometric Reviews 23(1), 53-70.
    Patton, Politis and White (2009), Correction to automatic block-length
    selection for the dependent bootstrap, Econometric Reviews 28(4), 372-375.
    """
    values = as_returns_1d(x, name="x")
    if np.all(values == values[0]):
        raise ValueError("x is constant. Use a series with variation")
    n_obs = values.size
    # Normalization cancels in the autocorrelations and in G / S.
    _, exponent = np.frexp(np.max(np.abs(values)))
    scaled = np.ldexp(values, -exponent)
    shifted = scaled - scaled[0]
    centered = shifted - shifted.mean()
    log_size = math.log10(n_obs)
    run_length = max(5, math.ceil(log_size))
    max_lag = min(n_obs - 1, math.ceil(math.sqrt(n_obs)) + run_length)
    lags: np.ndarray = np.arange(1, max_lag + 1)

    cross = correlate(centered, centered)[n_obs - 1 : n_obs + max_lag]
    # The bandwidth rule normalizes each lag product with the two next-lag windows.
    squared = centered**2
    window_sizes = n_obs - lags - 1
    left_squares = np.r_[0.0, np.cumsum(squared)][window_sizes]
    right_squares = np.r_[0.0, np.cumsum(squared[::-1])][window_sizes]
    small = np.abs(cross[1:]) < 2 * math.sqrt(log_size / n_obs) * np.sqrt(
        left_squares * right_squares
    )
    bandwidth = max_lag
    if max_lag >= run_length:
        runs = np.lib.stride_tricks.sliding_window_view(small, run_length).all(axis=1)
        if np.any(runs):
            bandwidth = min(max_lag, 2 * (int(np.argmax(runs)) + 1))

    lags = lags[:bandwidth]
    weights = np.minimum(1.0, 2.0 * (1.0 - lags / bandwidth))
    weighted = weights * cross[1 : bandwidth + 1]
    g = 2.0 * np.dot(lags, weighted)
    s = cross[0] + 2.0 * weighted.sum()
    cap = math.ceil(min(3.0 * math.sqrt(n_obs), n_obs / 3.0))
    if s == 0.0:
        return float(cap if g else 0.0)
    estimate = np.cbrt(n_obs) * (abs(g / s) ** (2.0 / 3.0))
    return float(min(estimate, cap))


def score_differences(
    losses: ArrayLike | pd.DataFrame | pd.Series,
    benchmark: ArrayLike | pd.Series | pd.DataFrame,
    groups: ArrayLike | pd.Series | pd.DataFrame | None = None,
) -> np.ndarray | pd.DataFrame:
    """Build the score-difference table that the bootstrap tests take.

    Each cell is the benchmark loss minus the variant loss for one
    observation, so a positive number means the variant scored better than
    the benchmark on that observation. Pass the result as ``returns`` to
    :func:`reality_check`, :func:`spa` or :func:`stepm` and leave their
    ``benchmark`` at zero: the benchmark is already in every cell.

    Parameters
    ----------
    losses : array-like, pandas DataFrame or Series
        One row per observation (a match, a day, a station-day) and one
        column per variant, holding that variant's loss, such as log loss
        or Brier score. A Series is one variant. Rows must be in time
        order.
    benchmark : array-like, pandas Series or one-column DataFrame
        The benchmark's loss for each observation, in the same order.
    groups : array-like, pandas Series or one-column DataFrame, optional
        One label per observation, for observations that belong together,
        such as the matches of one matchday or the stations of one day.
        The differences are averaged within each group, so the result has
        one row per group. Groups keep the order in which they first
        appear; a group that returns after another group has started is
        refused, because then the rows are not in time order.

    Returns
    -------
    numpy.ndarray or pandas DataFrame
        Benchmark loss minus variant loss, one row per observation, or
        one row per group when ``groups`` is given. A DataFrame or Series
        input gives a DataFrame with the variant names as columns and,
        without ``groups``, the input index; with ``groups`` the index is
        the group labels in first-appearance order.

    Notes
    -----
    When ``losses`` is a DataFrame or Series and ``benchmark`` or
    ``groups`` is a Series or DataFrame, their indexes must be the same in the same
    order. Nothing is lined up silently: a different index is refused
    instead of being reordered or joined.

    A missing or infinite loss is refused with its row and variant in
    the message, for example a log loss from a forecast of zero for the
    outcome that happened. Decide how to handle such forecasts before
    scoring, not after.
    """
    frame = losses if isinstance(losses, (pd.DataFrame, pd.Series)) else None
    if isinstance(losses, pd.Series):
        columns: list[Hashable] = [losses.name if losses.name is not None else "trial_0"]
    elif isinstance(losses, pd.DataFrame):
        columns = list(losses.columns)
    else:
        columns = []
    values = _loss_values(losses, "losses")
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(
            "losses must be two-dimensional (observations x variants) with at "
            f"least one row and one variant, got shape {values.shape}"
        )
    if not columns:
        columns = [f"trial_{index}" for index in range(values.shape[1])]
    rows: list[Hashable] = list(frame.index) if frame is not None else list(range(values.shape[0]))
    _refuse_nonfinite(values, rows, columns, "losses")

    if frame is not None:
        _refuse_other_index(benchmark, frame.index, "benchmark")
        if groups is not None:
            _refuse_other_index(groups, frame.index, "groups")
    base = _loss_values(benchmark, "benchmark")
    if base.ndim == 2 and 1 in base.shape:
        base = base.reshape(-1)
    if base.ndim != 1 or base.size != values.shape[0]:
        raise ValueError(
            "benchmark must hold one loss per observation of losses "
            f"({values.shape[0]}), got shape {base.shape}"
        )
    _refuse_nonfinite(base[:, None], rows, ["benchmark"], "benchmark")

    differences = base[:, None] - values
    if not np.all(np.isfinite(differences)):
        raise ValueError("score differences must be finite. Rescale the losses")

    labels: list[Hashable] | None = None
    if groups is not None:
        labels = _group_labels(groups, rows)
        differences, labels = _group_means(differences, labels)
    if frame is None:
        return differences
    index = labels if labels is not None else frame.index
    index_name = groups.name if isinstance(groups, pd.Series) and labels is not None else None
    if labels is None:
        index_name = frame.index.name
    return pd.DataFrame(differences, index=pd.Index(index, name=index_name), columns=columns)


def _loss_values(values: Any, name: str) -> np.ndarray:
    """Return ``values`` as float64, refusing what a cast would silently change."""
    if np.ma.is_masked(values):
        raise ValueError(f"{name} must not contain masked values")
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must contain only real numbers")
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an array of real numbers") from exc
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain only real numbers")
    return array.astype(np.float64)


def _refuse_nonfinite(
    values: np.ndarray, rows: list[Hashable], columns: list[Hashable], name: str
) -> None:
    """Refuse the first missing or infinite value, naming its row and variant."""
    bad = np.argwhere(~np.isfinite(values))
    if bad.size:
        row, column = (int(part) for part in bad[0])
        kind = "a missing" if np.isnan(values[row, column]) else "an infinite"
        raise ValueError(
            f"{name} has {kind} loss at row {rows[row]!r}, variant {columns[column]!r}; "
            "decide how to handle it before scoring"
        )


def _refuse_other_index(values: Any, index: pd.Index, name: str) -> None:
    """Refuse a Series/DataFrame whose index is not exactly the losses index."""
    if isinstance(values, (pd.Series, pd.DataFrame)) and not values.index.equals(index):
        raise ValueError(
            f"{name} index does not match the losses index; "
            "line the rows up yourself, nothing is aligned silently"
        )


def _group_labels(
    groups: ArrayLike | pd.Series | pd.DataFrame, rows: list[Hashable]
) -> list[Hashable]:
    """Return one hashable, present group label per row, in row order."""
    if isinstance(groups, pd.Series):
        labels = list(groups)
    elif isinstance(groups, pd.DataFrame):
        if groups.shape[1] != 1:
            raise ValueError(
                f"groups must hold one label per observation, got shape {groups.shape}"
            )
        labels = list(groups.iloc[:, 0])
    elif isinstance(groups, (list, tuple)):
        # A list of tuples is one label per row; np.asarray would make it 2-D.
        array: np.ndarray = np.empty(len(groups), dtype=object)
        for position, label in enumerate(groups):
            array[position] = label
        labels = list(array)
    else:
        try:
            array = np.asarray(groups, dtype=object)
        except (TypeError, ValueError) as exc:
            raise ValueError("groups must hold one label per observation") from exc
        if array.ndim != 1:
            raise ValueError(f"groups must hold one label per observation, got shape {array.shape}")
        labels = list(array)
    if len(labels) != len(rows):
        raise ValueError(
            f"groups must hold one label per observation ({len(rows)}), got {len(labels)}"
        )
    for row, label in zip(rows, labels, strict=True):
        missing = pd.isna(label)
        if isinstance(missing, (bool, np.bool_)) and missing:
            raise ValueError(f"groups has a missing label at row {row!r}")
        if not isinstance(label, Hashable):
            raise ValueError(f"groups label at row {row!r} is not hashable: {label!r}")
    return labels


def _group_means(
    differences: np.ndarray, labels: list[Hashable]
) -> tuple[np.ndarray, list[Hashable]]:
    """Average consecutive rows of one group, refusing a group that returns."""
    order: list[Hashable] = []
    starts: list[int] = []
    seen: set[Hashable] = set()
    for position, label in enumerate(labels):
        if order and label == order[-1]:
            continue
        if label in seen:
            raise ValueError(
                f"group {label!r} returns after another group; "
                "rows must be in time order, one block per group"
            )
        seen.add(label)
        order.append(label)
        starts.append(position)
    bounds = [*starts, differences.shape[0]]
    means = np.array(
        [differences[bounds[i] : bounds[i + 1]].mean(axis=0) for i in range(len(starts))]
    )
    return means, order


def reality_check(
    returns: _Returns,
    benchmark: _Benchmark = 0.0,
    n_boot: int = 2000,
    mean_block: float | None = None,
    seed: _Seed = None,
) -> RealityCheckResult:
    """Test whether any trial beats the benchmark with White's Reality Check.

    Parameters
    ----------
    returns : array-like or pandas DataFrame
        A time-ordered matrix of returns with one row per period and one
        column per trial, or a single trial series. A table that looks like
        it is on its side gets a ``UserWarning``.
    benchmark : float or array-like, default 0.0
        Benchmark return per period, given as a scalar or a series of the
        same length as returns. When both returns and benchmark carry a
        pandas index, the benchmark is aligned to the returns index and must
        have the same labels. Otherwise values are matched by position.
    n_boot : int, default 2000
        Number of stationary-bootstrap samples.
    mean_block : float, optional
        Expected geometric block length. If omitted, average the optimal
        block lengths of the trial differentials and use at least one.
    seed : int or numpy.random.Generator, optional
        Seed or generator for drawing the samples.

    Returns
    -------
    RealityCheckResult
        Observed maximum, bootstrap p-value and resampling metadata.

    Notes
    -----
    With trial differentials d = returns - benchmark and sample means m, the
    statistic is sqrt(T) max(m). Each bootstrap draw resamples rows jointly
    and computes the maximum of sqrt(T) (m* - m). The p-value is the fraction
    of bootstrap maxima at least as large as the observed maximum.

    The test is asymptotic. In 4,000 simulated searches without skill per case
    the share of p-values below 0.05 was between 0.03 and 0.07 for 30 to 1,000
    periods without autocorrelation. With an autocorrelation of 0.2 it was up to
    0.12 at T = 30 and up to 0.07 at T = 1,000 (docs/false-alarms.md). ``audit`` adds a
    warning below ``overfit_audit.report.SMALL_SAMPLE_T`` periods.

    References
    ----------
    White (2000), A reality check for data snooping, Econometrica 68(5),
    1097-1126. Politis and Romano (1994), The stationary bootstrap, JASA
    89(428), 1303-1313.
    """
    means, centered, length, names = _prepare(returns, benchmark, n_boot, mean_block)
    _warn_on_its_side(returns, benchmark)
    _, exponent = np.frexp(np.max(np.abs(centered)))
    draws = _bootstrap_means(np.ldexp(centered, -exponent), n_boot, length, seed)
    max_mean = float(means.max())
    statistic = math.sqrt(centered.shape[0]) * max_mean
    if not math.isfinite(statistic):
        raise ValueError("Reality Check statistic is outside the finite range. Rescale returns")
    p_value = float(np.mean(draws.max(axis=1) >= np.ldexp(max_mean, -exponent)))
    return RealityCheckResult(statistic, p_value, int(n_boot), length, names)


def spa(
    returns: _Returns,
    benchmark: _Benchmark = 0.0,
    n_boot: int = 2000,
    mean_block: float | None = None,
    seed: _Seed = None,
    *,
    studentize: _Studentize = "sample",
) -> SPAResult:
    """Test for superior predictive ability with Hansen's SPA test.

    Parameters
    ----------
    returns : array-like or pandas DataFrame
        A time-ordered matrix of returns with one row per period and one
        column per trial, or a single trial series. A table that looks like
        it is on its side gets a ``UserWarning``.
    benchmark : float or array-like, default 0.0
        Benchmark return per period, given as a scalar or a series of the
        same length as returns. When both returns and benchmark carry a
        pandas index, the benchmark is aligned to the returns index and must
        have the same labels. Otherwise values are matched by position.
    n_boot : int, default 2000
        Number of stationary-bootstrap samples.
    mean_block : float, optional
        Expected geometric block length. If omitted, average the optimal
        block lengths of the trial differentials and use at least one.
    seed : int or numpy.random.Generator, optional
        Seed or generator for drawing the samples.
    studentize : {"sample", "resample"}, default "sample"
        Which standard deviations divide the resampled means. "sample" uses
        those of the original data. "resample" estimates them again in every
        resample, which needs more time and holds the error rate much better
        in short samples and wide searches; see Notes.

    Returns
    -------
    SPAResult
        Observed statistic, the lower, consistent and upper p-values,
        and resampling metadata.

    Notes
    -----
    The statistic is max(0, max(z)), where z is each trial's mean differential
    times sqrt(T) divided by its estimated long-run standard deviation. The
    resampled statistic uses the same denominator, or with
    ``studentize="resample"`` the one of its own resample, from the same
    formula but never less than half of the original one. Its lower version
    retains all negative sample means, its consistent version retains only
    means whose z is below -sqrt(2 log log T), and its upper version centers
    all trials at zero. P-values include ties with the observed statistic.

    The test is asymptotic and rejects too often in short samples and wide
    searches. In 4,000 simulated searches without skill per case the share of
    consistent p-values below 0.05 was 0.10 for 5 and 0.22 for 50 independent
    trials at T = 30, 0.08 and 0.11 at T = 60, and 0.06 and 0.07 at T = 250.
    With an autocorrelation of 0.2 it was 0.42 for 50 trials at T = 30 and
    still 0.09 at T = 1,000. ``studentize="resample"`` keeps it between 0.03
    and 0.07 without autocorrelation and below 0.10 with it, for 30 to 250
    periods (docs/false-alarms.md). ``audit`` adds a warning below
    ``overfit_audit.report.SMALL_SAMPLE_T`` periods.

    References
    ----------
    Hansen (2005), A test for superior predictive ability, Journal of Business
    and Economic Statistics 23(4), 365-380. Politis and Romano (1994),
    The stationary bootstrap, JASA 89(428), 1303-1313.
    """
    means, centered, length, names = _prepare(returns, benchmark, n_boot, mean_block)
    _warn_on_its_side(returns, benchmark)
    observed, draws, ratios = _studentized(means, centered, n_boot, length, seed, studentize)
    boundary = -math.sqrt(max(0.0, 2.0 * math.log(math.log(centered.shape[0]))))
    statistic = max(0.0, float(observed.max()))
    lower = np.minimum(observed, 0.0)
    consistent = np.where(observed < boundary, observed, 0.0)
    p_lower = _spa_p_value((draws + lower) * ratios, statistic)
    p_consistent = _spa_p_value((draws + consistent) * ratios, statistic)
    p_upper = _spa_p_value(draws * ratios, statistic)
    return SPAResult(statistic, p_lower, p_consistent, p_upper, int(n_boot), length, names)


def stepm(
    returns: _Returns,
    benchmark: _Benchmark = 0.0,
    alpha: float = 0.05,
    n_boot: int = 2000,
    mean_block: float | None = None,
    seed: _Seed = None,
    *,
    studentize: _Studentize = "sample",
) -> StepMResult:
    """Find trials that beat the benchmark with Romano and Wolf's StepM.

    Parameters
    ----------
    returns : array-like or pandas DataFrame
        A time-ordered matrix of returns with one row per period and one
        column per trial, or a single trial series. A table that looks like
        it is on its side gets a ``UserWarning``.
    benchmark : float or array-like, default 0.0
        Benchmark return per period, given as a scalar or a series of the
        same length as returns. When both returns and benchmark carry a
        pandas index, the benchmark is aligned to the returns index and must
        have the same labels. Otherwise values are matched by position.
    alpha : float, default 0.05
        Target familywise error rate, strictly between zero and one.
    n_boot : int, default 2000
        Number of stationary-bootstrap samples.
    mean_block : float, optional
        Expected geometric block length. If omitted, average the optimal
        block lengths of the trial differentials and use at least one.
    seed : int or numpy.random.Generator, optional
        Seed or generator for drawing the samples.
    studentize : {"sample", "resample"}, default "sample"
        Which standard deviations divide the resampled means. "sample" uses
        those of the original data. "resample" estimates them again in every
        resample, which needs more time and holds the error rate much better
        in short samples and wide searches; see Notes.

    Returns
    -------
    StepMResult
        Statistics and adjusted p-values in input order, significant trial
        names in discovery order, critical values and resampling metadata.

    Notes
    -----
    Rank trials by z = sqrt(T) mean(d) / long-run standard deviation, with
    column order breaking ties. At each step compare z to the 1 - alpha
    quantile of the recentered bootstrap maximum over the remaining trials,
    reusing the draws and their standard deviations, which come from the
    original sample or, with ``studentize="resample"`` as in the paper's
    studentized bootstrap, from each resample. Reject trials strictly above
    that critical value and repeat until no additional rejection occurs.
    Adjusted p-values are the running maximum of bootstrap tail probabilities
    in descending statistic order.

    StepM is asymptotic and uses the same studentized bootstrap as SPA. In
    simulated searches without skill it made a discovery about as often as the
    consistent SPA p-value was below 0.05: in 21% of the searches with 50
    independent trials at T = 30, in 10% at T = 60 and in 6% at T = 250, and
    more often with autocorrelated returns. ``studentize="resample"`` brings
    these rates close to 5% (docs/false-alarms.md). ``audit`` adds a warning
    below ``overfit_audit.report.SMALL_SAMPLE_T`` periods.

    References
    ----------
    Romano and Wolf (2005), Stepwise multiple testing as formalized data
    snooping, Econometrica 73(4), 1237-1282, Algorithm 4.1 and note 22.
    Politis and Romano (1994), The stationary bootstrap, JASA 89(428),
    1303-1313.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    means, centered, length, names = _prepare(returns, benchmark, n_boot, mean_block)
    _warn_on_its_side(returns, benchmark)
    if n_boot < 1000:
        warnings.warn(
            "StepM with n_boot < 1000 may produce noisy bootstrap quantile estimates.",
            UserWarning,
            stacklevel=2,
        )
    observed, draws, ratios = _studentized(means, centered, n_boot, length, seed, studentize)
    draws = draws * ratios
    order = np.argsort(-observed, kind="stable")
    ordered_observed = observed[order]
    suffix_maxima = np.maximum.accumulate(draws[:, order[::-1]], axis=1)[:, ::-1]
    p_values = np.empty_like(observed)
    p_values[order] = np.maximum.accumulate(np.mean(suffix_maxima >= ordered_observed, axis=0))

    critical_values = []
    n_rejected = 0
    while n_rejected < len(names):
        critical = float(
            np.quantile(suffix_maxima[:, n_rejected], 1.0 - alpha, method="inverted_cdf")
        )
        critical_values.append(critical)
        next_rejected = int(np.searchsorted(-ordered_observed, -critical))
        if next_rejected <= n_rejected:
            break
        n_rejected = next_rejected

    return StepMResult(
        observed.tolist(),
        p_values.tolist(),
        [names[index] for index in order[:n_rejected]],
        critical_values,
        float(alpha),
        int(n_boot),
        length,
        names,
    )


def _align_benchmark(
    returns: _Returns, benchmark: _Benchmark, *, name: str = "benchmark"
) -> _Benchmark:
    """Reorder a pandas benchmark to the returns index, refusing unmatched labels.

    A table with one column counts as its series. ``name`` is what the messages call the
    second series.
    """
    if isinstance(benchmark, pd.DataFrame) and benchmark.shape[1] == 1:
        benchmark = benchmark.iloc[:, 0]
    tables = (pd.DataFrame, pd.Series)
    if not isinstance(benchmark, tables) or not isinstance(returns, tables):
        return benchmark
    if benchmark.index.equals(returns.index):
        return benchmark
    if benchmark.index.has_duplicates or returns.index.has_duplicates:
        raise ValueError(f"{name} and returns indexes must be unique to align them")
    missing = returns.index.difference(benchmark.index)
    extra = benchmark.index.difference(returns.index)
    if len(missing) or len(extra):
        raise ValueError(
            f"{name} index does not match the returns index: {len(missing)} return "
            f"period(s) have no {name} and {len(extra)} {name} period(s) have no return"
        )
    return benchmark.reindex(returns.index)


def _warn_on_its_side(returns: _Returns, benchmark: _Benchmark) -> None:
    """Warn the caller of a test about a table with trials in its rows.

    ``audit()`` looks at its table itself, so that it warns once and not three times.
    """
    if sys._getframe(2).f_globals.get("__name__") == "overfit_audit.report":
        return
    if (message := on_its_side(returns, benchmark)) is not None:
        warnings.warn(message, UserWarning, stacklevel=3)


def _prepare(
    returns: _Returns,
    benchmark: _Benchmark,
    n_boot: int,
    mean_block: float | None,
) -> tuple[np.ndarray, np.ndarray, float, list[Hashable]]:
    refuse_disorder(returns)
    values = as_returns_2d(returns)
    if np.any(np.all(values == values[0], axis=0)):
        raise ValueError(
            "returns contain a constant trial (for example a variant that never trades); "
            "drop such columns before testing"
        )
    if (
        isinstance(n_boot, (bool, np.bool_))
        or not isinstance(n_boot, (int, np.integer))
        or n_boot < 1
    ):
        raise ValueError("n_boot must be a positive integer")

    benchmark = _align_benchmark(returns, benchmark)
    benchmark_values: np.ndarray = np.asarray(benchmark, dtype=np.float64)
    if benchmark_values.ndim == 0:
        if not np.isfinite(benchmark_values):
            raise ValueError("benchmark must be finite")
    else:
        benchmark_values = as_returns_1d(benchmark_values, name="benchmark")
        if benchmark_values.size != values.shape[0]:
            raise ValueError("benchmark must have the same number of periods as returns")
        benchmark_values = benchmark_values[:, None]
    with np.errstate(over="ignore"):
        differentials = values - benchmark_values
    if not np.all(np.isfinite(differentials)):
        raise ValueError("return differentials must be finite. Rescale returns and benchmark")
    if np.any(np.all(differentials == differentials[0], axis=0)):
        raise ValueError(
            "a trial differential is constant (for example a variant identical to the "
            "benchmark); drop such columns before testing"
        )

    if mean_block is None:
        mean_block = max(1.0, float(np.mean([optimal_block_length(x) for x in differentials.T])))
    if not math.isfinite(mean_block) or mean_block < 1.0:
        raise ValueError("mean_block must be finite and at least 1")

    # Center after binary rescaling and a common offset to preserve small deviations.
    _, exponents = np.frexp(np.max(np.abs(differentials), axis=0))
    rescaled = np.ldexp(differentials, -exponents)
    shifted = rescaled - rescaled[0]
    offsets = shifted.mean(axis=0)
    means = np.ldexp(rescaled[0] + offsets, exponents)
    with np.errstate(over="ignore"):
        centered = np.ldexp(shifted - offsets, exponents)
    if not np.all(np.isfinite(centered)) or np.any(np.all(centered == 0.0, axis=0)):
        raise ValueError("Centered differentials must be finite and vary. Rescale returns")
    if isinstance(returns, pd.DataFrame):
        names = list(returns.columns)
    else:
        names = [f"trial_{index}" for index in range(values.shape[1])]
    return means, centered, float(mean_block), names


def _bootstrap_means(
    centered: np.ndarray, n_boot: int, mean_block: float, seed: _Seed
) -> np.ndarray:
    means = np.empty((n_boot, centered.shape[1]))
    for rows, resamples in _resamples(centered, n_boot, mean_block, seed):
        means[rows] = resamples.mean(axis=1)
    return means


def _resamples(
    centered: np.ndarray, n_boot: int, mean_block: float, seed: _Seed
) -> Iterator[tuple[slice, np.ndarray]]:
    # The tables are large and the indices are small, so the two get different batch sizes:
    # the index draws in batches of their own limit, the tables as before. The index batches
    # still hold the same random numbers as batches of one row.
    table_batch = max(1, 1_000_000 // centered.size)
    index_batch = max(1, 1_000_000 // centered.shape[0])
    batches = _index_batches(centered.shape[0], n_boot, mean_block, as_rng(seed), index_batch)
    row = 0
    for indices in batches:
        for start in range(0, len(indices), table_batch):
            piece = indices[start : start + table_batch]
            yield slice(row, row + len(piece)), centered[piece]
            row += len(piece)


def _long_run_variance(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted sum of circular autocovariances over the second-to-last axis (periods)."""
    n_obs = values.shape[-2]
    power = np.abs(np.fft.rfft(values, axis=-2)) ** 2
    # The autocovariances and the weights are symmetric around the circle, so their sum of
    # products is a sum over frequencies. Frequency zero holds the mean and is left out.
    kernel = np.fft.rfft(np.r_[1.0, weights + weights[::-1]]).real
    kernel[1 : (n_obs + 1) // 2] *= 2.0
    kernel[0] = 0.0
    return np.einsum("...fk,f->...k", power, kernel) / n_obs**2


def _studentized(
    means: np.ndarray,
    centered: np.ndarray,
    n_boot: int,
    mean_block: float,
    seed: _Seed,
    studentize: _Studentize,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | float]:
    """Observed statistics, resampled statistics, and the factor that studentizes these again."""
    if studentize not in ("sample", "resample"):
        raise ValueError(f'studentize must be "sample" or "resample", got {studentize!r}')
    n_obs = centered.shape[0]
    scales = np.max(np.abs(centered), axis=0)
    standardized = centered / scales
    frequencies = np.fft.rfft(standardized, axis=0)
    covariance = np.fft.irfft(np.abs(frequencies) ** 2, n=n_obs, axis=0) / n_obs
    lags = np.arange(1, n_obs)
    weights = (1.0 - lags / n_obs) * (1.0 - 1.0 / mean_block) ** lags
    variance = covariance[0] + 2.0 * np.sum(weights[:, None] * covariance[1:], axis=0)
    if np.any(variance <= 0.0):
        raise ValueError("long-run variance must be positive. Use a shorter mean_block")
    multiplier = math.sqrt(n_obs) / np.sqrt(variance)
    with np.errstate(over="ignore"):
        observed = (means / scales) * multiplier
    if not np.all(np.isfinite(observed)):
        raise ValueError("Studentized trial statistics must be finite. Rescale returns")
    if studentize == "sample":
        draws = _bootstrap_means(standardized, n_boot, mean_block, seed) * multiplier
        return observed, draws, 1.0
    draws = np.empty((n_boot, means.size))
    again = np.empty((n_boot, means.size))
    for rows, resamples in _resamples(standardized, n_boot, mean_block, seed):
        draws[rows] = resamples.mean(axis=1) * multiplier
        again[rows] = _long_run_variance(resamples, weights)
    # A resample can miss every period in which a trial traded, and then has no variance left.
    # Without a limit such a trial would decide the maximum for all others: the factor stops at 2.
    return observed, draws, np.sqrt(variance / np.maximum(again, 0.25 * variance))


def _spa_p_value(draws: np.ndarray, statistic: float) -> float:
    return float(np.mean(np.maximum(0.0, draws.max(axis=1)) >= statistic))
