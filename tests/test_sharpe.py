"""Tests for overfit_audit.sharpe.

Reference values come from closed forms (expected maxima of 2 and 3 normals),
published order-statistics tables, an independent published implementation of
the deflated Sharpe ratio, and Monte Carlo checks of the stated probabilities.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from arch.covariance.kernel import Bartlett
from scipy import stats

from overfit_audit import sharpe as S


# ---------------------------------------------------------------- expected maximum
def test_expected_max_closed_forms() -> None:
    assert S.expected_max_standard_normal(1) == 0.0
    assert S.expected_max_standard_normal(2) == pytest.approx(1 / math.sqrt(math.pi), rel=1e-10)
    assert S.expected_max_standard_normal(3) == pytest.approx(1.5 / math.sqrt(math.pi), rel=1e-10)


def test_expected_max_order_statistics_table() -> None:
    # Expected largest of n standard normals (Harter 1961 tables).
    assert S.expected_max_standard_normal(10) == pytest.approx(1.538753, abs=1e-6)
    assert S.expected_max_standard_normal(100) == pytest.approx(2.507594, abs=1e-6)


def test_expected_max_monte_carlo() -> None:
    rng = np.random.default_rng(20261205)
    n, reps = 50, 20_000
    sample = rng.standard_normal((reps, n)).max(axis=1)
    se = sample.std(ddof=1) / math.sqrt(reps)
    assert abs(S.expected_max_standard_normal(n) - sample.mean()) < 4 * se


def test_expected_max_approx_close_for_large_n() -> None:
    for n in (100, 1_000, 100_000):
        exact = S.expected_max_standard_normal(n)
        approx = S.expected_max_standard_normal(n, method="approx")
        assert abs(approx - exact) / exact < 0.01


def test_expected_max_monotone_in_fractional_n() -> None:
    values = [S.expected_max_standard_normal(n) for n in (1, 1.5, 2, 2.5, 7.3, 40)]
    assert all(b > a for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize("bad", [0.5, 0, -3, math.inf, math.nan])
def test_expected_max_rejects_bad_n(bad: float) -> None:
    with pytest.raises(ValueError):
        S.expected_max_standard_normal(bad)


def test_expected_max_sharpe_scales_with_std() -> None:
    e = S.expected_max_standard_normal(20)
    assert S.expected_max_sharpe(20, 0.04) == pytest.approx(0.2 * e)
    assert S.expected_max_sharpe(20, 0.04, sr_mean=0.1) == pytest.approx(0.1 + 0.2 * e)
    with pytest.raises(ValueError):
        S.expected_max_sharpe(20, -1.0)


# ---------------------------------------------------------------- PSR / DSR
def test_dsr_matches_reference_implementation() -> None:
    # Example from Bailey and Lopez de Prado (2014) as reproduced by an independent
    # open-source implementation: annual SR 2.5, 1250 daily returns, 100 trials,
    # annual variance of trial Sharpe ratios 0.5, skew -3, Pearson kurtosis 10.
    # That implementation reports DSR = 0.89967234849777633.
    sr = S.deannualise(2.5, 252)
    value = S.dsr_from_stats(sr, 1250, 100, 0.5 / 252, skew=-3, kurtosis=10, method="approx")
    assert value == pytest.approx(0.8996723484977763, rel=1e-9)
    # The exact expected maximum is lower than the approximation at N=100,
    # so the exact DSR is a little higher.
    exact = S.dsr_from_stats(sr, 1250, 100, 0.5 / 252, skew=-3, kurtosis=10)
    assert value < exact < value + 0.01


def test_psr_is_half_at_benchmark() -> None:
    assert S.psr_from_stats(0.1, 500, sr_benchmark=0.1, skew=-1, kurtosis=6) == pytest.approx(0.5)


def test_psr_formula_by_hand() -> None:
    sr, n, g3, g4, bench = 0.08, 730, -0.7, 7.5, 0.02
    z = (sr - bench) * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    assert S.psr_from_stats(sr, n, bench, g3, g4) == pytest.approx(stats.norm.cdf(z), rel=1e-12)


def test_negative_skew_and_fat_tails_lower_psr() -> None:
    base = S.psr_from_stats(0.08, 500)
    assert S.psr_from_stats(0.08, 500, skew=-2.0) < base
    assert S.psr_from_stats(0.08, 500, kurtosis=12.0) < base


def test_min_track_record_length_round_trip() -> None:
    sr, bench, g3, g4 = 0.07, 0.01, -1.2, 9.0
    mintrl = S.min_track_record_length(sr, bench, g3, g4, alpha=0.05)
    assert S.psr_from_stats(sr, mintrl, bench, g3, g4) == pytest.approx(0.95, abs=1e-12)
    assert S.min_track_record_length(0.01, 0.02) == math.inf
    with pytest.raises(ValueError):
        S.min_track_record_length(0.1, alpha=1.5)


def test_min_track_record_length_normal_closed_form() -> None:
    # Normal returns: MinTRL = 1 + (1 + sr^2/2) * (z / sr)^2.
    sr, z = 0.1, stats.norm.ppf(0.95)
    expected = 1 + (1 + sr**2 / 2) * (z / sr) ** 2
    assert S.min_track_record_length(sr) == pytest.approx(expected, rel=1e-12)


def test_sharpe_std_error_monte_carlo() -> None:
    rng = np.random.default_rng(7)
    true_sr, n, reps = 0.1, 400, 8_000
    x = rng.normal(true_sr, 1.0, size=(reps, n))
    est = x.mean(axis=1) / x.std(axis=1, ddof=1)
    expected = S.sharpe_std_error(true_sr, n)
    assert est.std(ddof=1) == pytest.approx(expected, rel=0.05)


@pytest.mark.slow
def test_psr_false_positive_rate_under_null() -> None:
    # Zero true Sharpe, Student-t(5) returns: PSR(0) > 0.95 should happen about 5 % of the time.
    rng = np.random.default_rng(11)
    n, reps = 750, 4_000
    hits = 0
    for _ in range(reps):
        r = rng.standard_t(5, size=n) * 0.01
        hits += S.probabilistic_sharpe_ratio(r) > 0.95
    rate = hits / reps
    se = math.sqrt(0.05 * 0.95 / reps)
    assert abs(rate - 0.05) < 4 * se


def test_deflated_sharpe_ratio_from_returns() -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.01, size=1000)
    trial_srs = rng.normal(0.0, 0.03, size=200)
    a = S.deflated_sharpe_ratio(r, n_trials=200, trial_sharpes=trial_srs)
    b = S.deflated_sharpe_ratio(r, n_trials=200, sr_variance=float(np.var(trial_srs, ddof=1)))
    assert a == b
    assert float(a) == a.probability
    m = S.moments(r)
    assert a.sharpe == pytest.approx(m.sharpe)
    assert a.probability == pytest.approx(
        S.dsr_from_stats(m.sharpe, m.n_obs, 200, a.sr_variance, m.skew, m.kurtosis)
    )


def test_dsr_with_one_trial_is_psr_against_zero() -> None:
    rng = np.random.default_rng(5)
    r = rng.normal(0.0005, 0.01, size=500)
    d = S.deflated_sharpe_ratio(r, n_trials=1, sr_variance=0.01)
    assert d.sr0 == 0.0
    assert d.probability == pytest.approx(S.probabilistic_sharpe_ratio(r))


def test_dsr_falls_as_trials_grow() -> None:
    values = [S.dsr_from_stats(0.06, 1000, n, 0.001) for n in (1, 10, 100, 1000)]
    assert all(b < a for a, b in zip(values, values[1:], strict=False))


def test_deflated_sharpe_ratio_needs_one_variance_source() -> None:
    r = np.random.default_rng(0).normal(size=100)
    with pytest.raises(ValueError):
        S.deflated_sharpe_ratio(r, 10)
    with pytest.raises(ValueError):
        S.deflated_sharpe_ratio(r, 10, 0.01, trial_sharpes=[0.1, 0.2])


# ---------------------------------------------------------------- moments and input
def test_moments_match_scipy() -> None:
    x = np.random.default_rng(1).standard_t(4, size=2000)
    m = S.moments(pd.Series(x))
    assert m.skew == pytest.approx(stats.skew(x), rel=1e-10)
    assert m.kurtosis == pytest.approx(stats.kurtosis(x, fisher=False), rel=1e-10)
    assert m.sharpe == pytest.approx(x.mean() / x.std(ddof=1), rel=1e-12)
    assert m.n_obs == 2000


def test_annualise_round_trip() -> None:
    assert S.deannualise(S.annualise(0.05, 365), 365) == pytest.approx(0.05)
    assert S.annualise(0.1, 252) == pytest.approx(0.1 * math.sqrt(252))
    with pytest.raises(ValueError):
        S.annualise(0.1, 0)


@pytest.mark.parametrize(
    "bad",
    [[0.01, float("nan"), 0.02], [0.01], [0.0, 0.0, 0.0], np.ones((3, 3))],
)
def test_bad_returns_are_refused(bad: object) -> None:
    with pytest.raises(ValueError):
        S.probabilistic_sharpe_ratio(bad)


def test_inconsistent_moments_are_refused() -> None:
    # Excess kurtosis passed by mistake for a normal series (0 instead of 3).
    with pytest.raises(ValueError, match="Pearson"):
        S.psr_from_stats(2.5, 100, skew=0.0, kurtosis=-1.0)


# ---------------------------------------------------------------- edge cases
def test_dsr_reproduces_paper_value_with_250_periods() -> None:
    # Bailey and Lopez de Prado (2014) report DSR = 0.9004 for this example, which
    # uses 250 periods per year (the 0.8997 above uses 252).
    sr = S.deannualise(2.5, 250)
    value = S.dsr_from_stats(sr, 1250, 100, 0.5 / 250, skew=-3, kurtosis=10, method="approx")
    assert round(value, 4) == 0.9004


@pytest.mark.parametrize("n", [1e12, 1e16, 1e17, 1e50, 1e300])
def test_expected_max_stays_finite_for_huge_n(n: float) -> None:
    exact = S.expected_max_standard_normal(n)
    approx = S.expected_max_standard_normal(n, method="approx")
    assert math.isfinite(exact) and math.isfinite(approx)
    assert abs(approx - exact) / exact < 0.002


def test_expected_max_huge_n_reference() -> None:
    # Reference values from an independent high-precision (mpmath) integration.
    assert S.expected_max_standard_normal(1e16) == pytest.approx(8.289668842965, abs=1e-9)
    assert S.expected_max_standard_normal(1e100) == pytest.approx(21.300425915226, abs=1e-8)


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (S.psr_from_stats, (0.1, math.inf)),
        (S.psr_from_stats, (0.1, math.nan)),
        (S.psr_from_stats, (0.1, 100, math.nan)),
        (S.psr_from_stats, (math.nan, 100)),
        (S.sharpe_std_error, (0.1, math.inf)),
        (S.min_track_record_length, (0.1, math.nan)),
        (S.min_track_record_length, (math.inf, 0.0)),
        (S.sharpe_variance_term, (0.1, 0.0, math.inf)),
        (S.expected_max_sharpe, (10, 0.01, math.nan)),
    ],
)
def test_non_finite_statistics_are_refused(fn: object, args: tuple) -> None:
    with pytest.raises(ValueError):
        fn(*args)  # type: ignore[operator]


@pytest.mark.parametrize("alpha", [0.5, 0.6, 0.95])
def test_min_track_record_length_refuses_alpha_at_or_above_half(alpha: float) -> None:
    with pytest.raises(ValueError):
        S.min_track_record_length(0.1, alpha=alpha)


def test_degenerate_two_point_moments() -> None:
    # kurtosis = skew**2 + 1 (two-point law) and skew*sr = 2 make the variance term 0.
    assert S.sharpe_variance_term(1.0, 2.0, 5.0) == 0.0
    assert S.sharpe_variance_term(1 / 3, 6.0, 37.0) == 0.0  # zero up to rounding
    assert S.psr_from_stats(1.0, 50, 0.0, 2.0, 5.0) == 1.0
    assert S.psr_from_stats(1.0, 50, 1.5, 2.0, 5.0) == 0.0
    assert S.min_track_record_length(1.0, 0.0, 2.0, 5.0) == 1.0


@pytest.mark.parametrize("lags", [1, 2, 11])
def test_hac_inference_matches_bartlett_covariance(lags: int) -> None:
    # Newey and West (1987), using arch as an independent kernel implementation.
    x = np.array([2, 3, 2, 1, -1, -3, -2, 1, 2, 4, 3, -1], dtype=float)
    sr = S.sharpe_ratio(x)
    z = (x - x.mean()) / x.std()
    scores = np.column_stack((z, z**2))
    cov = Bartlett(scores, bandwidth=lags).cov.long_run
    gradient = np.array([1.0, -sr / 2])
    variance = gradient @ cov @ gradient
    se = math.sqrt(variance / (len(x) - 1))
    assert S.probabilistic_sharpe_ratio(x, hac_lags=lags) == pytest.approx(stats.norm.cdf(sr / se))
    dsr = S.deflated_sharpe_ratio(x, 2, sr_variance=0.1, hac_lags=lags)
    assert dsr.probability == pytest.approx(stats.norm.cdf((sr - dsr.sr0) / se))
    length = S.min_track_record_length_from_returns(x, hac_lags=lags)
    assert length == pytest.approx(1 + variance * (stats.norm.ppf(0.95) / sr) ** 2)


def test_zero_lags_recovers_iid() -> None:
    x = [1, 2, -1, 4, -2]
    m = S.moments(x)
    assert S.probabilistic_sharpe_ratio(x, hac_lags=0) == S.psr_from_stats(
        m.sharpe, m.n_obs, skew=m.skew, kurtosis=m.kurtosis
    )
    assert S.min_track_record_length_from_returns(x, hac_lags=0) == S.min_track_record_length(
        m.sharpe, skew=m.skew, kurtosis=m.kurtosis
    )


@pytest.mark.parametrize("lags", [-1, 3, True, 1.5])
def test_hac_lags_must_be_valid(lags: int) -> None:
    with pytest.raises(ValueError, match="hac_lags"):
        S.probabilistic_sharpe_ratio([1, 2, 3], hac_lags=lags)


@pytest.mark.parametrize(("rho", "scale"), [(-0.2, 4.17), (0.2, 2.88)])
def test_bartlett_weights_match_lo_table_2(rho: float, scale: float) -> None:
    # At zero SR the score is the standardized return. Lo (2002), Table 2
    # uses exactly the Bartlett weights at 11 lags for a 12-month horizon.
    # Two opposite impulse responses give zero mean and autocorrelations
    # rho**k to rounding precision. The gap prevents overlap through lag 11.
    impulse = rho ** np.arange(32)
    x = np.concatenate((impulse, np.zeros(11), -impulse))
    benchmark = -1 / math.sqrt(len(x) - 1)
    psr = S.probabilistic_sharpe_ratio(x, benchmark, hac_lags=11)
    assert math.sqrt(12) * stats.norm.ppf(psr) == pytest.approx(scale, abs=0.005)
