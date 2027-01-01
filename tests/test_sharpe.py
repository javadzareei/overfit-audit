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
    assert a.n_obs == len(r)
    assert a.skew == pytest.approx(stats.skew(r))
    assert a.kurtosis == pytest.approx(stats.kurtosis(r, fisher=False))
    assert a.method == "exact"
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


def test_normal_moment_defaults() -> None:
    normal = {"skew": 0.0, "kurtosis": 3.0}
    assert S.sharpe_variance_term(0.5) == S.sharpe_variance_term(0.5, **normal)
    assert S.sharpe_std_error(0.5, 10) == S.sharpe_std_error(0.5, 10, **normal)
    assert S.psr_from_stats(0.5, 10) == S.psr_from_stats(0.5, 10, **normal)
    assert S.dsr_from_stats(0.5, 10, 4, 0.04) == S.dsr_from_stats(0.5, 10, 4, 0.04, **normal)



# ---------------------------------------------------------------- haircut Sharpe
def test_haircut_paper_example() -> None:
    # Harvey and Liu (2015), section 2.2: 20 years of monthly returns
    # (T = 240), annual Sharpe ratio 0.75, N = 200 tests. The paper reports a
    # single-test p-value of 0.0008, a multiple-testing p-value of 0.15 and an
    # adjusted annual Sharpe ratio of 0.32, a cut of about 60 %. Its p-value
    # is the normal one and its adjustment is the independent-tests formula
    # 1 - (1 - p_S)^N; this module uses the t distribution of the paper's
    # equation (3) and the Bonferroni adjustment, so the numbers differ a
    # little: p = 0.00093, adjusted p = 0.185, adjusted annual Sharpe 0.30.
    sr_monthly = S.deannualise(0.75, 12)
    result = S.haircut_sharpe_from_stats(sr_monthly, 240, 200)
    assert result.p_value == pytest.approx(0.000926, abs=1e-6)
    assert result.adjusted_p_value == pytest.approx(0.185, abs=1e-3)
    assert S.annualise(result.haircut_sharpe, 12) == pytest.approx(0.297, abs=1e-3)
    assert result.haircut == pytest.approx(0.604, abs=1e-3)
    assert float(result) == result.haircut_sharpe


def test_haircut_six_strategies_example() -> None:
    # Harvey and Liu (2015), section 3: six strategies with ordered p-values
    # (0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06). Bonferroni adjusts them to
    # (0.03, 0.054, 0.0768, 0.081, 0.270, 0.36), Holm to
    # (0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09) and BHY, with c(6) = 2.45, to
    # (0.0496, 0.0496, 0.0496, 0.0496, 0.06, 0.06). Feed Sharpe ratios whose
    # two-sided t p-values at T = 240 are those numbers, shuffled, and check
    # the adjusted p-values come back in the input order.
    p_values = np.array([0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06])
    sharpes = stats.t.isf(p_values / 2, 239) / math.sqrt(240)
    order = [2, 0, 5, 1, 4, 3]
    shuffled = sharpes[order]
    expected = {
        "bonferroni": [0.03, 0.054, 0.0768, 0.081, 0.270, 0.36],
        "holm": [0.03, 0.045, 0.0512, 0.0512, 0.09, 0.09],
        "bhy": [0.0496125, 0.0496125, 0.0496125, 0.0496125, 0.06, 0.06],
    }
    for method, adjusted in expected.items():
        results = S.haircut_sharpe_ratios(shuffled, 240, method=method)  # type: ignore[arg-type]
        got = [r.adjusted_p_value for r in results]
        want = [adjusted[i] for i in order]
        assert got == pytest.approx(want, abs=1e-9), method
        assert [r.sharpe for r in results] == pytest.approx(list(shuffled))


def test_haircut_no_trials_no_cut() -> None:
    result = S.haircut_sharpe_from_stats(0.2, 240, 1)
    assert result.haircut_sharpe == pytest.approx(0.2)
    assert result.haircut == pytest.approx(0.0, abs=1e-12)
    (only,) = S.haircut_sharpe_ratios([0.2], 240, method="bhy")
    assert only.haircut_sharpe == pytest.approx(0.2)


def test_haircut_marginal_cut_heavier_than_large() -> None:
    # The point of the paper: the haircut is not a flat percentage.
    small = S.haircut_sharpe_from_stats(S.deannualise(0.4, 12), 240, 50)
    large = S.haircut_sharpe_from_stats(S.deannualise(1.5, 12), 240, 50)
    assert small.haircut > 0.5
    assert large.haircut < 0.25
    assert small.haircut > large.haircut


def test_haircut_holm_best_equals_bonferroni_and_bhy_needs_family() -> None:
    bonferroni = S.haircut_sharpe_from_stats(0.2, 240, 50, method="bonferroni")
    holm = S.haircut_sharpe_from_stats(0.2, 240, 50, method="holm")
    assert holm.adjusted_p_value == bonferroni.adjusted_p_value
    assert holm.haircut_sharpe == bonferroni.haircut_sharpe
    with pytest.raises(ValueError, match="haircut_sharpe_ratios"):
        S.haircut_sharpe_from_stats(0.2, 240, 50, method="bhy")


def test_haircut_family_ordering() -> None:
    # Holm never cuts more than Bonferroni, trial by trial. BHY is not
    # ordered against either: with the c(M) factor it can cut the best trial
    # more than Holm does (as in the paper's six-strategy example, where BHY
    # adjusts the smallest p-value to 0.0496 against Holm's 0.03).
    sharpes = [0.30, 0.25, 0.20, 0.10, 0.05, 0.0, -0.10]
    bonferroni = S.haircut_sharpe_ratios(sharpes, 240, method="bonferroni")
    holm = S.haircut_sharpe_ratios(sharpes, 240, method="holm")
    for bonf, holm_result in zip(bonferroni, holm, strict=True):
        assert bonf.adjusted_p_value >= holm_result.adjusted_p_value
        assert abs(bonf.haircut_sharpe) <= abs(holm_result.haircut_sharpe)


def test_haircut_sign_and_zero() -> None:
    negative = S.haircut_sharpe_from_stats(-0.2, 240, 50)
    positive = S.haircut_sharpe_from_stats(0.2, 240, 50)
    assert negative.haircut_sharpe == pytest.approx(-positive.haircut_sharpe)
    assert negative.haircut == pytest.approx(positive.haircut)
    zero = S.haircut_sharpe_from_stats(0.0, 240, 50)
    assert zero.haircut_sharpe == 0.0
    assert zero.haircut == 0.0
    assert zero.adjusted_p_value == 1.0
    # An adjusted p-value of 1 cuts the Sharpe ratio to exactly 0.
    weak = S.haircut_sharpe_from_stats(0.01, 60, 10_000)
    assert weak.adjusted_p_value == 1.0
    assert weak.haircut_sharpe == 0.0
    assert weak.haircut == 1.0


def test_haircut_ties_get_same_adjustment() -> None:
    for method in ("bonferroni", "holm", "bhy"):
        results = S.haircut_sharpe_ratios(  # type: ignore[arg-type]
            [0.2, 0.2, 0.1], 240, method=method
        )
        assert results[0].adjusted_p_value == results[1].adjusted_p_value, method


@pytest.mark.parametrize(
    "call",
    [
        lambda: S.haircut_sharpe_from_stats(0.2, 1, 10),
        lambda: S.haircut_sharpe_from_stats(0.2, 240, 0),
        lambda: S.haircut_sharpe_from_stats(0.2, 240, True),
        lambda: S.haircut_sharpe_from_stats(math.inf, 240, 10),
        lambda: S.haircut_sharpe_from_stats(0.2, 240, 10, method="bh"),  # type: ignore[arg-type]
        lambda: S.haircut_sharpe_ratios([], 240),
        lambda: S.haircut_sharpe_ratios([0.2, math.nan], 240),
        lambda: S.haircut_sharpe_ratios([0.2], 1),
    ],
)
def test_haircut_rejects_bad_inputs(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        call()


def test_haircut_tiny_p_value_stays_finite() -> None:
    # Adjusted p-value below about 2e-16: 1 - p / 2 rounds to 1 in float64,
    # so the inverse t must be taken in the lower tail, not the upper.
    result = S.haircut_sharpe_from_stats(0.6, 240, 10)
    assert 0.0 < result.adjusted_p_value < 2e-16
    assert math.isfinite(result.haircut_sharpe)
    assert 0.0 < result.haircut_sharpe < 0.6
    assert 0.0 < result.haircut < 1.0


def test_haircut_p_value_one_is_full_haircut() -> None:
    # A Sharpe ratio so small that its p-value rounds to 1 (within a float
    # ulp) stays that small after the adjustment, on either side of the
    # rounding: exactly 0, or the unadjusted value itself.
    result = S.haircut_sharpe_from_stats(1e-17, 100, 1)
    assert result.p_value == pytest.approx(1.0)
    assert abs(result.haircut_sharpe) <= 1e-17
