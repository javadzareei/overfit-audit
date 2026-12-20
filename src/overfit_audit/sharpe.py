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

from overfit_audit._validation import SHARPE_REL_TOL, as_returns_1d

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
    "min_track_record_length_from_returns",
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
    return _probability(sr, sr_benchmark, se)


def _probability(sr: float, sr_benchmark: float, se: float) -> float:
    if se == 0.0:
        return 1.0 if sr > sr_benchmark else (0.0 if sr < sr_benchmark else 0.5)
    return float(special.ndtr((sr - sr_benchmark) / se))


def _variance_term(returns: Any, m: Moments, hac_lags: int) -> float:
    """Bartlett long-run variance of the Sharpe influence function (Newey-West, 1987)."""
    if (
        isinstance(hac_lags, (bool, np.bool_))
        or not isinstance(hac_lags, (int, np.integer))
        or not 0 <= hac_lags < m.n_obs
    ):
        raise ValueError("hac_lags must be an integer between 0 and n_obs - 1")
    if hac_lags == 0:
        return sharpe_variance_term(m.sharpe, m.skew, m.kurtosis)

    x = as_returns_1d(returns, min_obs=3)
    z = (x - x.mean()) / x.std()
    # At lag zero the mean squared score is exactly the Mertens variance term.
    score = z - 0.5 * m.sharpe * (z**2 - 1.0)
    # Each pair at lag k occurs in width - k windows. Include partial
    # windows at both ends to recover the Bartlett weights in linear time.
    width = int(hac_lags) + 1
    prefix = np.cumsum(np.pad(score, (width, width - 1)))
    sums = prefix[width:] - prefix[:-width]
    return float(sums @ sums) / (width * m.n_obs)


def _series_psr(returns: Any, m: Moments, benchmark: float, hac_lags: int) -> float:
    se = math.sqrt(_variance_term(returns, m, hac_lags) / (m.n_obs - 1))
    return _probability(m.sharpe, _finite("sr_benchmark", benchmark), se)


def probabilistic_sharpe_ratio(
    returns: Any, sr_benchmark: float = 0.0, *, hac_lags: int = 0
) -> float:
    """Per-period PSR against a benchmark (Bailey and Lopez de Prado, 2012).

    Parameters
    ----------
    returns
        Ordered per-period excess returns.
    sr_benchmark
        Per-period Sharpe ratio to exceed.
    hac_lags
        Bartlett lag count for Newey-West (1987), from zero to one less than
        the number of observations. Zero retains the IID formula.
    """
    return _series_psr(returns, moments(returns), sr_benchmark, hac_lags)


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
    factor = _length_factor(sr - sr_benchmark, alpha)
    if math.isinf(factor):
        return math.inf
    return 1.0 + sharpe_variance_term(sr, skew, kurtosis) * factor


def _length_factor(excess: float, alpha: float) -> float:
    if not 0.0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    if excess <= 0:
        return math.inf
    return (float(special.ndtri(1.0 - alpha)) / excess) ** 2


def min_track_record_length_from_returns(
    returns: Any, sr_benchmark: float = 0.0, alpha: float = 0.05, *, hac_lags: int = 0
) -> float:
    """Estimate MinTRL in periods from ordered returns (Bailey and Lopez de Prado, 2012).

    Hold the estimated variance fixed when inverting PSR at confidence ``1 - alpha``.

    Parameters
    ----------
    returns
        Ordered per-period excess returns.
    sr_benchmark
        Per-period Sharpe ratio to exceed. Return infinity if it is not exceeded.
    alpha
        One-sided significance level in (0, 0.5).
    hac_lags
        Bartlett lag count as in :func:`probabilistic_sharpe_ratio`. Positive
        values use Newey-West (1987). Zero retains the IID formula.
    """
    m = moments(returns)
    variance = _variance_term(returns, m, hac_lags)
    factor = _length_factor(m.sharpe - _finite("sr_benchmark", sr_benchmark), alpha)
    return math.inf if math.isinf(factor) else 1.0 + variance * factor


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
    hac_lags: int = 0,
) -> DeflatedSharpe:
    """Deflated Sharpe ratio of the selected strategy (Bailey and Lopez de Prado, 2014).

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
    hac_lags
        Positive lags use Newey-West (1987) for the selected series. Zero uses
        the IID standard error. The expected maximum is unchanged.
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
    prob = _series_psr(returns, m, sr0, hac_lags)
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

