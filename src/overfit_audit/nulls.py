"""Synthetic market returns and false-positive calibration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TypeVar

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import binomtest

from overfit_audit._resample import as_rng, stationary_bootstrap_indices
from overfit_audit._validation import as_returns_2d

__all__ = ["FalsePositiveRate", "block_bootstrap", "false_positive_rate", "garch11", "gbm"]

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
    """Draw zero-mean returns from a Student-t GARCH(1,1) model.

    Returns are ``r[t] = sqrt(h[t]) * z[t]``, with conditional variance
    ``h[t] = omega + alpha * r[t-1]**2 + beta * h[t-1]`` and initial variance
    ``omega / (1 - alpha - beta)``. Each ``z[t]`` is a Student-t draw scaled
    by ``sqrt((df - 2) / df)`` to give unit variance.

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
        Simple returns of shape ``(n_obs,)``.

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

    return np.sqrt(variance) * innovations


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
