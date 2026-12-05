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
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import integrate, special

from overfit_audit._validation import as_returns_1d

__all__ = [
    "EULER_GAMMA",
    "Moments",
    "DeflatedSharpe",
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


def annualise(sr: float, periods_per_year: float) -> float:
    """Convert a per-period Sharpe ratio to annual units (multiply by sqrt(periods))."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(sr) * math.sqrt(periods_per_year)


def deannualise(sr: float, periods_per_year: float) -> float:
    """Convert an annual Sharpe ratio to per-period units (divide by sqrt(periods))."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(sr) / math.sqrt(periods_per_year)


def sharpe_ratio(returns: Any) -> float:
    """Per-period Sharpe ratio: mean / sample standard deviation (``ddof=1``).

    ``returns`` should be excess returns (over the risk-free rate or a benchmark)
    when that matters for the question being asked.
    """
    arr = as_returns_1d(returns)
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        raise ValueError("returns have zero standard deviation; the Sharpe ratio is undefined")
    return float(np.mean(arr)) / sd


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
        ones discarded early; an undercount inflates the result.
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

