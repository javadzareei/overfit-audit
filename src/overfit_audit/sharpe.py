"""Sharpe ratio inference under non-normal returns and multiple testing.

All Sharpe ratios in this module are **per period** (not annualised): the mean
of the period returns divided by their standard deviation (``ddof=1``). Use
:func:`annualise` and :func:`deannualise` to convert, and pass per-period values
everywhere else. Mixing units is the most common error with these formulas, so
no function here annualises silently.

Kurtosis is **Pearson** (non-excess) kurtosis: 3 for a normal distribution.

References
----------
Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe ratio efficient
frontier. Journal of Risk 15(2), 3-44.

Bailey, D. H. and Lopez de Prado, M. (2014). The deflated Sharpe ratio:
correcting for selection bias, backtest overfitting and non-normality.
Journal of Portfolio Management 40(5), 94-107.

Mertens, E. (2002). Comments on variance of the IID estimator in Lo (2002).
Working paper (the variance term used by PSR).

Memmel, C. (2003). Performance hypothesis testing with the Sharpe ratio.
Finance Letters 1(1), 21-23.

Ledoit, O. and Wolf, M. (2008). Robust performance hypothesis testing with the
Sharpe ratio. Journal of Empirical Finance 15(5), 850-859.

Harvey, C. R. and Liu, Y. (2015). Backtesting. Journal of Portfolio Management
42(1), 13-28.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from scipy import integrate, special

from overfit_audit._validation import SHARPE_REL_TOL, as_returns_1d
from overfit_audit.bootstrap import _align_benchmark

__all__ = [
    "EULER_GAMMA",
    "Moments",
    "DeflatedSharpe",
    "SharpeDifference",
    "annualise",
    "deannualise",
    "sharpe_ratio",
    "moments",
    "sharpe_variance_term",
    "sharpe_std_error",
    "psr_from_stats",
    "probabilistic_sharpe_ratio",
    "min_track_record_length",
    "expected_max_standard_normal",
    "expected_max_sharpe",
    "dsr_from_stats",
    "deflated_sharpe_ratio",
    "sharpe_difference",
    "HaircutSharpe",
    "haircut_sharpe_from_stats",
    "haircut_sharpe_ratios",
]

EULER_GAMMA = 0.5772156649015329
"""Euler-Mascheroni constant, used by the approximate expected maximum."""


@dataclass(frozen=True)
class Moments:
    """Sample statistics of one return series (per-period Sharpe, Pearson kurtosis)."""

    sharpe: float
    skew: float
    kurtosis: float
    n_obs: int


@dataclass(frozen=True)
class DeflatedSharpe:
    """Result of :func:`deflated_sharpe_ratio`.

    ``probability`` is the DSR itself: the probability that the true Sharpe ratio
    of the selected strategy exceeds ``sr0``, the Sharpe ratio expected from the
    best of ``n_trials`` strategies that all have zero true Sharpe ratio.
    ``float(result)`` returns ``probability``.
    """

    probability: float
    sharpe: float
    sr0: float
    n_trials: float
    sr_variance: float
    n_obs: int
    skew: float
    kurtosis: float
    method: str

    def __float__(self) -> float:
        return self.probability


def _finite(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return v


def _periods_per_year(value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"periods_per_year must be a finite positive number, got {value!r}")
    return v


def annualise(sr: float, periods_per_year: float) -> float:
    """Convert a per-period Sharpe ratio to annual units (multiply by sqrt(periods)).

    Raises ``ValueError`` when ``periods_per_year`` is not finite or not positive.
    """
    return float(sr) * math.sqrt(_periods_per_year(periods_per_year))


def deannualise(sr: float, periods_per_year: float) -> float:
    """Convert an annual Sharpe ratio to per-period units (divide by sqrt(periods)).

    Raises ``ValueError`` when ``periods_per_year`` is not finite or not positive.
    """
    return float(sr) / math.sqrt(_periods_per_year(periods_per_year))


def sharpe_ratio(returns: Any) -> float:
    """Per-period Sharpe ratio: mean / sample standard deviation (``ddof=1``).

    ``returns`` should be excess returns (over the risk-free rate or a benchmark)
    when that matters for the question being asked.
    """
    arr = as_returns_1d(returns, min_obs=3)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    if sd <= SHARPE_REL_TOL * abs(mean):
        raise ValueError("returns have zero standard deviation or are nearly constant")
    return mean / sd


def moments(returns: Any) -> Moments:
    """Per-period Sharpe ratio, sample skewness and Pearson kurtosis of ``returns``.

    Skewness and kurtosis use the plain (biased) sample moments, as in Bailey and
    Lopez de Prado; they match ``scipy.stats.skew(x)`` and
    ``scipy.stats.kurtosis(x, fisher=False)``.
    """
    arr = as_returns_1d(returns, min_obs=3)
    sr = sharpe_ratio(arr)
    dev = arr - arr.mean()
    m2 = float(np.mean(dev**2))
    m3 = float(np.mean(dev**3))
    m4 = float(np.mean(dev**4))
    return Moments(sharpe=sr, skew=m3 / m2**1.5, kurtosis=m4 / m2**2, n_obs=int(arr.size))


def sharpe_variance_term(sr: float, skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """The term ``1 - skew*sr + (kurtosis - 1)/4 * sr**2`` of the Sharpe ratio's variance.

    The asymptotic variance of the estimated Sharpe ratio is this term divided by
    ``n - 1``. For a valid distribution (``kurtosis >= skew**2 + 1``) the term is
    never negative: it is ``(1 - skew*sr/2)**2`` plus a non-negative part. It is
    exactly 0 only for degenerate two-point samples with ``skew*sr == 2``; values
    within rounding error of 0 are returned as 0. A clearly negative value means
    the moments passed in are inconsistent and raises ``ValueError``.
    """
    sr = _finite("sr", sr)
    skew = _finite("skew", skew)
    kurtosis = _finite("kurtosis", kurtosis)
    a = skew * sr
    b = (kurtosis - 1.0) / 4.0 * sr * sr
    term = 1.0 - a + b
    tol = 1e-10 * max(1.0, abs(a), abs(b))
    if -tol <= term <= tol:
        return 0.0
    if term < 0.0:
        raise ValueError(
            f"inconsistent moments: 1 - skew*sr + (kurtosis-1)/4*sr^2 = {term:.6g} <= 0 "
            f"(sr={sr}, skew={skew}, kurtosis={kurtosis}); kurtosis must be Pearson "
            "(normal = 3), not excess"
        )
    return term


def sharpe_std_error(sr: float, n_obs: float, skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """Standard error of a per-period Sharpe ratio estimated from ``n_obs`` returns."""
    n_obs = _finite("n_obs", n_obs)
    if n_obs <= 1:
        raise ValueError("n_obs must be greater than 1")
    return math.sqrt(sharpe_variance_term(sr, skew, kurtosis) / (n_obs - 1.0))


def psr_from_stats(
    sr: float,
    n_obs: float,
    sr_benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Probabilistic Sharpe ratio from summary statistics.

    ``PSR = Phi((sr - sr_benchmark) * sqrt(n_obs - 1) / sqrt(1 - skew*sr + (kurtosis-1)/4*sr^2))``

    Returns the probability that the true per-period Sharpe ratio exceeds
    ``sr_benchmark``. ``n_obs`` may be fractional (used by
    :func:`min_track_record_length` round trips). For a degenerate sample whose
    standard error is 0 the result is 1, 0 or 0.5 (``sr`` above, below or equal
    to ``sr_benchmark``).
    """
    sr_benchmark = _finite("sr_benchmark", sr_benchmark)
    se = sharpe_std_error(sr, n_obs, skew, kurtosis)
    if se == 0.0:
        return 1.0 if sr > sr_benchmark else (0.0 if sr < sr_benchmark else 0.5)
    return float(special.ndtr((sr - sr_benchmark) / se))


def probabilistic_sharpe_ratio(returns: Any, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio of a return series against a per-period benchmark Sharpe."""
    m = moments(returns)
    return psr_from_stats(m.sharpe, m.n_obs, sr_benchmark, m.skew, m.kurtosis)


def min_track_record_length(
    sr: float,
    sr_benchmark: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    alpha: float = 0.05,
) -> float:
    """Minimum number of observations for ``PSR(sr_benchmark) >= 1 - alpha``.

    ``MinTRL = 1 + (1 - skew*sr + (kurtosis-1)/4*sr^2) * (z_{1-alpha} / (sr - sr_benchmark))^2``

    Returns ``math.inf`` when ``sr <= sr_benchmark`` (no track record is long
    enough). The result is a real number; round up for a count of periods.
    ``alpha`` must be below 0.5: the formula squares ``z_{1-alpha}``, so it has no
    meaning for confidence levels of 50 % or less.
    """
    sr = _finite("sr", sr)
    sr_benchmark = _finite("sr_benchmark", sr_benchmark)
    if not 0.0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    if sr <= sr_benchmark:
        return math.inf
    z = float(special.ndtri(1.0 - alpha))
    return 1.0 + sharpe_variance_term(sr, skew, kurtosis) * (z / (sr - sr_benchmark)) ** 2


def _expected_max_exact(n: float) -> float:
    """E[max of n iid N(0,1)] for real n >= 1 by numerical integration.

    Uses E = integral of x * n * phi(x) * Phi(x)**(n-1) dx, evaluated in log space.
    """
    if n == 1.0:
        return 0.0
    log_n = math.log(n)

    def integrand(x: float) -> float:
        log_pdf = -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)
        return x * math.exp(log_n + log_pdf + (n - 1.0) * float(special.log_ndtr(x)))

    # Phi^-1(1 - 1/n) written as -Phi^-1(1/n): 1 - 1/n rounds to 1 for n > ~1e16.
    mode = -float(special.ndtri(1.0 / n))
    lo, hi = min(-12.0, mode - 12.0), max(12.0, mode + 12.0)
    value, _ = integrate.quad(
        integrand, lo, hi, points=[mode], limit=200, epsabs=1e-12, epsrel=1e-10
    )
    return float(value)


def _expected_max_approx(n: float) -> float:
    """Bailey-Lopez de Prado approximation of E[max of n iid N(0,1)] (accurate for large n)."""
    if n == 1.0:
        return 0.0
    # Phi^-1(1 - p) computed as -Phi^-1(p), which stays finite for very large n.
    return float(
        -(1.0 - EULER_GAMMA) * special.ndtri(1.0 / n)
        - EULER_GAMMA * special.ndtri(1.0 / (n * math.e))
    )


def expected_max_standard_normal(
    n_trials: float, method: Literal["exact", "approx"] = "exact"
) -> float:
    """Expected maximum of ``n_trials`` independent standard normal variables.

    ``method="exact"`` integrates numerically and is correct for any real
    ``n_trials >= 1`` (it is 0 at 1, 1/sqrt(pi) at 2). ``method="approx"`` is the
    closed form used in the deflated Sharpe ratio paper; it is within about 1 %
    for ``n_trials >= 100`` but poor for small counts (it is negative just above 1).
    """
    n = float(n_trials)
    if not math.isfinite(n) or n < 1.0:
        raise ValueError(f"n_trials must be a finite number >= 1, got {n_trials!r}")
    if method == "exact":
        return _expected_max_exact(n)
    if method == "approx":
        return _expected_max_approx(n)
    raise ValueError(f"method must be 'exact' or 'approx', got {method!r}")


def expected_max_sharpe(
    n_trials: float,
    sr_variance: float,
    sr_mean: float = 0.0,
    method: Literal["exact", "approx"] = "exact",
) -> float:
    """Sharpe ratio expected from the best of ``n_trials`` trials with no skill (``SR_0``).

    ``SR_0 = sr_mean + sqrt(sr_variance) * E[max of n_trials standard normals]``

    ``sr_variance`` is the variance, across trials, of the per-period Sharpe
    ratio estimates. ``n_trials`` may be an effective (fractional) count, for
    example from :mod:`overfit_audit.trials`. ``sr_mean`` is 0 under the usual
    null hypothesis that no trial has skill.
    """
    sr_mean = _finite("sr_mean", sr_mean)
    if not math.isfinite(sr_variance) or sr_variance < 0.0:
        raise ValueError("sr_variance must be a finite number >= 0")
    return float(sr_mean) + math.sqrt(sr_variance) * expected_max_standard_normal(
        n_trials, method
    )


def dsr_from_stats(
    sr: float,
    n_obs: float,
    n_trials: float,
    sr_variance: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    method: Literal["exact", "approx"] = "exact",
) -> float:
    """Deflated Sharpe ratio from summary statistics: ``PSR(SR_0)`` with ``SR_0`` from
    :func:`expected_max_sharpe`."""
    sr0 = expected_max_sharpe(n_trials, sr_variance, 0.0, method)
    return psr_from_stats(sr, n_obs, sr0, skew, kurtosis)


def deflated_sharpe_ratio(
    returns: Any,
    n_trials: float,
    sr_variance: float | None = None,
    *,
    trial_sharpes: Any = None,
    method: Literal["exact", "approx"] = "exact",
) -> DeflatedSharpe:
    """Deflated Sharpe ratio of the selected strategy's returns.

    Parameters
    ----------
    returns
        Per-period returns of the strategy that was selected (the best trial).
    n_trials
        Number of trials tried before selecting it, or an effective number of
        independent trials. Count every variant that was evaluated, including the
        ones discarded early; an undercount inflates the result. A ``bool`` is
        refused with ``ValueError``.
    sr_variance
        Variance across trials of their per-period Sharpe ratios. Give either this
        or ``trial_sharpes``.
    trial_sharpes
        Per-period Sharpe ratios of all trials; their sample variance (``ddof=1``)
        is used as ``sr_variance``.
    method
        How to compute the expected maximum; see :func:`expected_max_standard_normal`.
        Use ``"approx"`` to reproduce numbers from the original paper.
    """
    if isinstance(n_trials, (bool, np.bool_)):
        raise ValueError(f"n_trials must be a number of trials, not a bool ({n_trials!r})")
    if (sr_variance is None) == (trial_sharpes is None):
        raise ValueError("give exactly one of sr_variance or trial_sharpes")
    if trial_sharpes is not None:
        ts = as_returns_1d(trial_sharpes, name="trial_sharpes", min_obs=2)
        sr_variance = float(np.var(ts, ddof=1))
    assert sr_variance is not None
    m = moments(returns)
    sr0 = expected_max_sharpe(n_trials, sr_variance, 0.0, method)
    prob = psr_from_stats(m.sharpe, m.n_obs, sr0, m.skew, m.kurtosis)
    return DeflatedSharpe(
        probability=prob,
        sharpe=m.sharpe,
        sr0=sr0,
        n_trials=float(n_trials),
        sr_variance=float(sr_variance),
        n_obs=m.n_obs,
        skew=m.skew,
        kurtosis=m.kurtosis,
        method=method,
    )


@dataclass(frozen=True)
class SharpeDifference:
    """Result of :func:`sharpe_difference`.

    ``difference`` is ``sharpe - sharpe_benchmark`` per period, ``statistic`` is
    ``difference / std_error`` and ``p_value`` is two-sided. ``hac_lags`` is the
    number of autocovariances used, ``None`` for ``method="memmel"``.
    """

    sharpe: float
    sharpe_benchmark: float
    difference: float
    std_error: float
    statistic: float
    p_value: float
    correlation: float
    n_obs: int
    method: str
    hac_lags: int | None

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a JSON-safe dictionary."""
        return asdict(self)


def _bartlett_lags(hac_lags: int | None, n_obs: int) -> int:
    """Check ``hac_lags`` or choose ``floor(4 * (n_obs / 100)**(2/9))``."""
    if hac_lags is None:
        return int(4.0 * (n_obs / 100.0) ** (2.0 / 9.0))
    if (
        isinstance(hac_lags, (bool, np.bool_))
        or not isinstance(hac_lags, (int, np.integer))
        or not 0 <= hac_lags < n_obs
    ):
        raise ValueError(
            f"hac_lags must be an integer between 0 and n_obs - 1 ({n_obs - 1}), got {hac_lags!r}"
        )
    return int(hac_lags)


def sharpe_difference(
    returns: Any,
    benchmark: Any,
    *,
    method: Literal["hac", "memmel"] = "hac",
    hac_lags: int | None = None,
) -> SharpeDifference:
    """Test whether two return series have the same per-period Sharpe ratio.

    Use it for **one** comparison that was named before looking at the results,
    for example a finished strategy against the index it should replace. It does
    not correct for a search: to ask whether the best of many variants beats a
    benchmark, use :func:`overfit_audit.bootstrap.spa` on all of them.

    Parameters
    ----------
    returns, benchmark : array-like or pandas.Series
        Per-period returns of the two series over the same periods, at least five.
        Two pandas inputs are aligned by index, and labels that do not match are
        refused. Anything else is compared row by row.
    method : {"hac", "memmel"}, default "hac"
        ``"hac"`` allows for fat tails, skewness, changing volatility and
        autocorrelation. ``"memmel"`` is the Jobson-Korkie test with Memmel's
        correction, which assumes normal returns that are independent over time.
    hac_lags : int, optional
        Number of autocovariances for ``method="hac"``, with Bartlett weights.
        Defaults to ``floor(4 * (T / 100)**(2/9))``, which is 4 for 250 periods.
        0 allows for non-normal returns but not for autocorrelation.

    Returns
    -------
    SharpeDifference
        Both Sharpe ratios, their difference, its standard error and the
        two-sided p-value from the normal distribution.

    Raises
    ------
    ValueError
        If the series are invalid, nearly constant, of different length or not on
        the same index, if an option is invalid, or if the standard error is 0
        although the Sharpe ratios differ.

    Notes
    -----
    With standardised returns ``z``, one period contributes
    ``z - SR * (z**2 - 1) / 2`` to the estimation error of a Sharpe ratio.
    ``"hac"`` takes the Newey-West long-run variance ``V`` of the difference
    between the two contributions, which is the delta method of Ledoit and Wolf
    (2008), and their small-sample factor: ``std_error = sqrt(V / (T - 4))``.
    ``"memmel"`` uses
    ``V = 2 - 2*rho + (SR_1**2 + SR_2**2 - 2*SR_1*SR_2*rho**2) / 2`` and
    ``std_error = sqrt(V / (T - 1))`` as elsewhere in this module; the paper
    divides by ``T``.

    Both are large-sample tests. ``docs/sharpe.md`` shows how often they reject
    two equal Sharpe ratios in short and in autocorrelated samples.

    When one series is a positive multiple of the other, the Sharpe ratios are
    equal, the standard error is 0 and the p-value is 1.

    References
    ----------
    Jobson, J. D. and Korkie, B. M. (1981). Performance hypothesis testing with
    the Sharpe and Treynor measures. Journal of Finance 36(4), 889-908.

    Memmel, C. (2003). Performance hypothesis testing with the Sharpe ratio.
    Finance Letters 1(1), 21-23.

    Ledoit, O. and Wolf, M. (2008). Robust performance hypothesis testing with
    the Sharpe ratio. Journal of Empirical Finance 15(5), 850-859.

    Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite,
    heteroskedasticity and autocorrelation consistent covariance matrix.
    Econometrica 55(3), 703-708.
    """
    if method not in ("hac", "memmel"):
        raise ValueError(f"method must be 'hac' or 'memmel', got {method!r}")
    if method == "memmel" and hac_lags is not None:
        raise ValueError("hac_lags is only used by method='hac'")

    benchmark = _align_benchmark(returns, benchmark)
    x = as_returns_1d(returns, min_obs=5)
    y = as_returns_1d(benchmark, name="benchmark", min_obs=5)
    n = int(x.size)
    if y.size != n:
        raise ValueError(f"returns and benchmark must have the same length, got {n} and {y.size}")
    sr_x = sharpe_ratio(x)
    try:
        sr_y = sharpe_ratio(y)
    except ValueError:
        raise ValueError(
            "benchmark has zero standard deviation or is nearly constant, so it has no Sharpe "
            "ratio; use probabilistic_sharpe_ratio on the excess returns instead"
        ) from None

    z_x = (x - x.mean()) / x.std()
    z_y = (y - y.mean()) / y.std()
    gap = sr_x - sr_y
    # 1 - rho without the cancellation that makes it inexact for nearly equal series.
    one_minus_rho = float(np.mean((z_x - z_y) ** 2)) / 2.0

    lags: int | None = None
    if method == "memmel":
        variance = (
            2.0 * one_minus_rho
            + gap**2 / 2.0
            + sr_x * sr_y * one_minus_rho * (2.0 - one_minus_rho)
        )
        std_error = math.sqrt(max(variance, 0.0) / (n - 1.0))
    else:
        lags = _bartlett_lags(hac_lags, n)
        error = z_x - z_y - (sr_x * (z_x**2 - 1.0) - sr_y * (z_y**2 - 1.0)) / 2.0
        variance = float(error @ error) / n
        for lag in range(1, lags + 1):
            weight = 1.0 - lag / (lags + 1.0)
            variance += 2.0 * weight * float(error[lag:] @ error[:-lag]) / n
        std_error = math.sqrt(max(variance, 0.0) / (n - 4.0))

    # Differences this small come from rounding, not from the returns.
    rounding = SHARPE_REL_TOL * math.sqrt(1.0 + sr_x**2 + sr_y**2)
    exact = std_error <= rounding
    if exact:
        std_error = 0.0
    if abs(gap) <= rounding:
        gap, statistic, p_value = 0.0, 0.0, 1.0
    elif exact:
        raise ValueError(
            "the standard error of the Sharpe difference is 0 although the Sharpe ratios differ; "
            "the sample is too short or too regular to test"
        )
    else:
        statistic = gap / std_error
        p_value = float(2.0 * special.ndtr(-abs(statistic)))
    return SharpeDifference(
        sharpe=sr_x,
        sharpe_benchmark=sr_y,
        difference=gap,
        std_error=std_error,
        statistic=statistic,
        p_value=p_value,
        correlation=min(1.0, max(-1.0, 1.0 - one_minus_rho)),
        n_obs=n,
        method=method,
        hac_lags=lags,
    )



@dataclass(frozen=True)
class HaircutSharpe:
    """Result of :func:`haircut_sharpe_from_stats` and :func:`haircut_sharpe_ratios`.

    ``haircut_sharpe`` is the per-period Sharpe ratio that a single test would
    have needed to show the same significance as ``sharpe`` shows after the
    multiple-testing adjustment; ``haircut`` is the fraction removed,
    ``1 - haircut_sharpe / sharpe`` (0 when ``sharpe`` is 0). ``p_value`` is the
    two-sided single-test p-value of ``sharpe`` and ``adjusted_p_value`` the
    same after the adjustment. ``float(result)`` returns ``haircut_sharpe``.
    """

    sharpe: float
    haircut_sharpe: float
    haircut: float
    p_value: float
    adjusted_p_value: float
    n_trials: float
    n_obs: float
    method: str

    def __float__(self) -> float:
        return self.haircut_sharpe


def _adjust_p_values(p_values: np.ndarray, method: str) -> np.ndarray:
    """Bonferroni, Holm or BHY adjusted p-values, in the input order.

    With ordered p-values ``p(1) <= ... <= p(M)``: Bonferroni is
    ``min(M * p(i), 1)``; Holm is ``min(max_{j <= i} (M - j + 1) * p(j), 1)``;
    BHY (Benjamini, Hochberg and Yekutieli) is ``p(M)`` at the top and
    ``min(p_BHY(i + 1), M * c(M) / i * p(i))`` below it, with
    ``c(M) = 1 + 1/2 + ... + 1/M``, capped at 1. The running maximum and
    minimum give tied p-values the same adjusted value.
    """
    order = np.argsort(p_values, kind="stable")
    ordered = p_values[order]
    m = ordered.size
    ranks = np.arange(1, m + 1)
    if method == "bonferroni":
        adjusted_ordered = m * ordered
    elif method == "holm":
        adjusted_ordered = np.maximum.accumulate((m - ranks + 1) * ordered)
    elif method == "bhy":
        c_m = float(np.sum(1.0 / ranks))
        scaled = m * c_m * ordered / ranks
        adjusted_ordered = np.minimum.accumulate(scaled[::-1])[::-1]
        # The largest p-value keeps its own value, even when c(M) > 1 would
        # scale it up: the recursion starts there.
        adjusted_ordered[-1] = ordered[-1]
        adjusted_ordered = np.minimum.accumulate(adjusted_ordered[::-1])[::-1]
    else:
        raise ValueError(f"method must be 'bonferroni', 'holm' or 'bhy', got {method!r}")
    adjusted = np.empty_like(ordered)
    adjusted[order] = np.minimum(1.0, adjusted_ordered)
    return adjusted


def _haircut_result(
    sr: float, n_obs: float, n_trials: float, method: str, p_value: float, adjusted: float
) -> HaircutSharpe:
    if adjusted >= 1.0:
        haircut_sharpe = 0.0
    elif adjusted == p_value:
        # No adjustment (one trial, or the largest p-value under BHY): keep the
        # Sharpe ratio exactly instead of round-tripping it through the
        # inverse t distribution, which leaves a haircut of about 1e-11.
        haircut_sharpe = sr
    elif adjusted <= 0.0:
        # The p-value underflowed to 0: no haircut is measurable in float64.
        haircut_sharpe = sr
    else:
        # Lower-tail quantile, negated: forming 1 - adjusted / 2 loses the
        # tail entirely once the adjusted p-value is below about 2e-16.
        t_adjusted = -float(special.stdtrit(n_obs - 1.0, adjusted / 2.0))
        haircut_sharpe = math.copysign(t_adjusted / math.sqrt(n_obs), sr)
    haircut = 1.0 - haircut_sharpe / sr if sr != 0.0 else 0.0
    return HaircutSharpe(
        sharpe=sr,
        haircut_sharpe=haircut_sharpe,
        haircut=haircut,
        p_value=p_value,
        adjusted_p_value=adjusted,
        n_trials=n_trials,
        n_obs=n_obs,
        method=method,
    )


def _check_haircut_inputs(n_obs: float, method: str) -> float:
    n_obs = _finite("n_obs", n_obs)
    if n_obs <= 1:
        raise ValueError("n_obs must be greater than 1")
    if method not in ("bonferroni", "holm", "bhy"):
        raise ValueError(f"method must be 'bonferroni', 'holm' or 'bhy', got {method!r}")
    return n_obs


def haircut_sharpe_from_stats(
    sr: float,
    n_obs: float,
    n_trials: float,
    method: Literal["bonferroni", "holm", "bhy"] = "bonferroni",
) -> HaircutSharpe:
    """Harvey and Liu (2015) haircut Sharpe ratio from summary statistics.

    The per-period Sharpe ratio ``sr`` over ``n_obs`` periods is a t-ratio,
    ``t = sr * sqrt(n_obs)``, with a two-sided p-value from the t distribution
    with ``n_obs - 1`` degrees of freedom. The p-value is adjusted for
    ``n_trials`` trials and converted back: the result is the Sharpe ratio a
    single test would have needed for the same significance. Marginal Sharpe
    ratios are cut heavily, large ones only a little; there is no flat
    percentage.

    Only the best trial can be adjusted from its count alone. For it, Holm's
    first step is Bonferroni, so ``method="holm"`` gives the same number as
    ``"bonferroni"`` here. BHY needs the p-values of the other trials, so it
    raises ``ValueError``; pass every trial to :func:`haircut_sharpe_ratios`
    for BHY, or for a trial that is not the best. ``n_trials`` may be an
    effective (fractional) count, for example from :mod:`overfit_audit.trials`.
    A ``bool`` is refused with ``ValueError``.

    The method assumes independent, roughly normal period returns and says
    nothing about skewness or kurtosis; for those, and for the variance of the
    Sharpe ratios across trials, see :func:`deflated_sharpe_ratio`.

    References
    ----------
    Harvey, C. R. and Liu, Y. (2015). Backtesting. Journal of Portfolio
    Management 42(1), 13-28.
    """
    sr = _finite("sr", sr)
    n_obs = _check_haircut_inputs(n_obs, method)
    if isinstance(n_trials, (bool, np.bool_)):
        raise ValueError(f"n_trials must be a number of trials, not a bool ({n_trials!r})")
    n_trials = _finite("n_trials", n_trials)
    if n_trials < 1.0:
        raise ValueError(f"n_trials must be a finite number >= 1, got {n_trials!r}")
    if method == "bhy":
        raise ValueError(
            "BHY needs the p-values of all trials, not only the count; "
            "pass every trial's Sharpe ratio to haircut_sharpe_ratios"
        )
    p_value = float(2.0 * special.stdtr(n_obs - 1.0, -abs(sr) * math.sqrt(n_obs)))
    adjusted = min(1.0, n_trials * p_value)
    return _haircut_result(sr, n_obs, n_trials, method, p_value, adjusted)


def haircut_sharpe_ratios(
    trial_sharpes: Any,
    n_obs: float,
    method: Literal["bonferroni", "holm", "bhy"] = "bonferroni",
) -> tuple[HaircutSharpe, ...]:
    """Haircut Sharpe ratio of every trial, adjusted as one family.

    ``trial_sharpes`` holds the per-period Sharpe ratio of each trial tried,
    all over the same ``n_obs`` periods; the results come back in the same
    order. This is the form that supports all three adjustments of Harvey and
    Liu (2015): Bonferroni and Holm control the chance of even one false
    discovery, BHY controls the share of false discoveries among the
    discoveries and stays valid under arbitrary dependence between trials.
    Count every variant that was evaluated, including the ones discarded
    early; a family that leaves trials out understates the haircut.

    References
    ----------
    Harvey, C. R. and Liu, Y. (2015). Backtesting. Journal of Portfolio
    Management 42(1), 13-28.
    """
    n_obs = _check_haircut_inputs(n_obs, method)
    sharpes = as_returns_1d(trial_sharpes, name="trial_sharpes", min_obs=1)
    p_values = 2.0 * special.stdtr(n_obs - 1.0, -np.abs(sharpes) * math.sqrt(n_obs))
    adjusted = _adjust_p_values(np.asarray(p_values, dtype=np.float64), method)
    return tuple(
        _haircut_result(float(sr), n_obs, float(sharpes.size), method, float(p), float(a))
        for sr, p, a in zip(sharpes, p_values, adjusted, strict=True)
    )
