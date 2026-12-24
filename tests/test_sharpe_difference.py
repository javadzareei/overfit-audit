"""Tests for overfit_audit.sharpe.sharpe_difference and its place in the audit report.

The robust standard error is checked against a second derivation of the same
quantity: the delta method on raw moments as Ledoit and Wolf (2008) write it, with
the long-run covariance from the ``arch`` package. Series that are exact multiples
or shifts of each other have closed-form answers, and Monte Carlo runs check how
often two equal Sharpe ratios are called different.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from arch.covariance.kernel import Bartlett
from scipy import signal, stats

from overfit_audit import audit
from overfit_audit.sharpe import moments, sharpe_difference, sharpe_ratio


def _pair(n: int = 300, seed: int = 0, ar: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Two correlated, skewed and fat-tailed return series."""
    rng = np.random.default_rng(seed)
    common = rng.standard_t(5, n)
    x = 0.002 + 0.01 * (common + 0.8 * rng.standard_t(6, n))
    y = 0.001 + 0.02 * (common + 0.5 * rng.exponential(1.0, n))
    if ar:
        x, y = (signal.lfilter([1.0], [1.0, -ar], s) for s in (x, y))
    return x, y


@pytest.mark.parametrize("lags", [0, 1, 4, 11])
@pytest.mark.parametrize("ar", [0.0, 0.4])
def test_hac_matches_the_raw_moment_delta_method(lags: int, ar: float) -> None:
    x, y = _pair(ar=ar)
    n = x.size
    result = sharpe_difference(x, y, hac_lags=lags)

    # Ledoit and Wolf (2008), section 3: v = (mean_x, mean_y, raw second moments).
    raw = np.column_stack([x, y, x**2, y**2])
    mean_x, mean_y, square_x, square_y = raw.mean(axis=0)
    # The gradient uses the Sharpe ratios of this module (ddof=1), as sharpe_std_error does.
    ddof = math.sqrt((n - 1) / n)
    sd_x, sd_y = math.sqrt(square_x - mean_x**2), math.sqrt(square_y - mean_y**2)
    gradient = np.array(
        [
            1 / sd_x + mean_x / sd_x**2 * (mean_x / sd_x * ddof),
            -1 / sd_y - mean_y / sd_y**2 * (mean_y / sd_y * ddof),
            -0.5 * (mean_x / sd_x * ddof) / sd_x**2,
            0.5 * (mean_y / sd_y * ddof) / sd_y**2,
        ]
    )
    long_run = np.asarray(Bartlett(raw, bandwidth=lags, center=True).cov.long_run)
    expected = math.sqrt(gradient @ long_run @ gradient / (n - 4))

    assert result.difference == pytest.approx(sharpe_ratio(x) - sharpe_ratio(y), rel=1e-12)
    assert result.std_error == pytest.approx(expected, rel=1e-9)
    assert result.statistic == pytest.approx(result.difference / expected, rel=1e-9)
    assert result.p_value == pytest.approx(2 * stats.norm.sf(abs(result.statistic)), rel=1e-9)
    assert result.hac_lags == lags
    assert result.method == "hac"


def test_memmel_matches_the_published_formula() -> None:
    x, y = _pair()
    n, sr_x, sr_y = x.size, sharpe_ratio(x), sharpe_ratio(y)
    rho = float(np.corrcoef(x, y)[0, 1])
    # Memmel (2003); this module divides by n - 1 where the paper divides by n.
    variance = 2 - 2 * rho + (sr_x**2 + sr_y**2 - 2 * sr_x * sr_y * rho**2) / 2
    result = sharpe_difference(x, y, method="memmel")
    assert result.std_error == pytest.approx(math.sqrt(variance / (n - 1)), rel=1e-12)
    assert result.correlation == pytest.approx(rho, rel=1e-12)
    assert result.hac_lags is None
    assert result.method == "memmel"


@pytest.mark.parametrize("method", ["hac", "memmel"])
@pytest.mark.parametrize("scale", [1.0, 2.5, 1e-3])
def test_identical_and_scaled_series_have_no_gap(method: str, scale: float) -> None:
    x, _ = _pair()
    result = sharpe_difference(x, scale * x, method=method)
    assert (result.difference, result.statistic, result.p_value) == (0.0, 0.0, 1.0)
    assert result.std_error == 0.0
    assert result.correlation == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("cost", [1e-6, 0.01, -0.01])
def test_perfectly_correlated_series_with_another_mean(cost: float) -> None:
    # Only the common volatility is uncertain, so the statistic does not depend on the cost.
    x, _ = _pair()
    n, sign = x.size, math.copysign(1.0, cost)
    memmel = sharpe_difference(x, x - cost, method="memmel")
    assert memmel.statistic == pytest.approx(sign * math.sqrt(2 * (n - 1)), rel=1e-6)
    robust = sharpe_difference(x, x - cost, hac_lags=0)
    expected = 2 * math.sqrt((n - 4) / (moments(x).kurtosis - 1))
    assert robust.statistic == pytest.approx(sign * expected, rel=1e-6)
    assert robust.p_value < 1e-6


def test_negative_correlation_widens_the_error() -> None:
    x = np.random.default_rng(3).standard_normal(500)
    opposite = sharpe_difference(x + 0.1, -x + 0.1)
    assert opposite.correlation == pytest.approx(-1.0, abs=1e-12)
    assert opposite.std_error == pytest.approx(2 / math.sqrt(500), rel=0.15)


@pytest.mark.parametrize("method", ["hac", "memmel"])
def test_swapping_and_rescaling(method: str) -> None:
    x, y = _pair(ar=0.2)
    one = sharpe_difference(x, y, method=method)
    other = sharpe_difference(100 * y, 7 * x, method=method)
    assert other.difference == pytest.approx(-one.difference, rel=1e-9)
    assert other.std_error == pytest.approx(one.std_error, rel=1e-9)
    assert other.p_value == pytest.approx(one.p_value, rel=1e-9)


@pytest.mark.parametrize(("n", "lags"), [(5, 2), (30, 3), (100, 4), (250, 4), (1000, 6)])
def test_default_lags(n: int, lags: int) -> None:
    x, y = _pair(n)
    result = sharpe_difference(x, y)
    assert (result.hac_lags, result.n_obs) == (lags, n)
    assert result == sharpe_difference(x, y, hac_lags=lags)
    assert 0.0 < result.p_value <= 1.0


def test_autocorrelation_widens_the_error() -> None:
    x, y = _pair(1000, ar=0.5)
    assert sharpe_difference(x, y).std_error > 1.2 * sharpe_difference(x, y, hac_lags=0).std_error


@pytest.mark.parametrize("method", ["hac", "memmel"])
def test_too_short_samples_are_refused(method: str) -> None:
    with pytest.raises(ValueError, match="returns needs at least 5"):
        sharpe_difference([1, 2, 3, 5], [2, 1, 4, 3], method=method)


def test_zero_standard_error_is_refused() -> None:
    signs = np.tile([1.0, -1.0], 20)
    with pytest.raises(ValueError, match="standard error"):
        sharpe_difference(signs + 0.1, signs + 0.2)


def test_pandas_series_are_aligned() -> None:
    x, y = _pair(60)
    index = pd.date_range("2024-01-01", periods=60)
    a, b = pd.Series(x, index=index), pd.Series(y, index=index)
    assert sharpe_difference(a, b.iloc[::-1]) == sharpe_difference(x, y)
    with pytest.raises(ValueError, match="benchmark index does not match"):
        sharpe_difference(a, b.shift(1, freq="D"))


def test_invalid_input() -> None:
    x, y = _pair(50)
    with pytest.raises(ValueError, match="same length"):
        sharpe_difference(x, y[1:])
    with pytest.raises(ValueError, match="benchmark contains 1 NaN"):
        sharpe_difference(x, np.where(np.arange(50) == 3, np.nan, y))
    with pytest.raises(ValueError, match="returns contains 1 NaN"):
        sharpe_difference(np.where(np.arange(50) == 3, np.nan, x), y)
    with pytest.raises(ValueError, match="benchmark has zero standard deviation"):
        sharpe_difference(x, np.full(50, 0.01))
    with pytest.raises(ValueError, match="returns have zero standard deviation"):
        sharpe_difference(np.full(50, 0.01), y)
    with pytest.raises(ValueError, match="method"):
        sharpe_difference(x, y, method="jk")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="only used by"):
        sharpe_difference(x, y, method="memmel", hac_lags=2)
    for lags in (-1, 50, True, 1.5):
        with pytest.raises(ValueError, match="hac_lags"):
            sharpe_difference(x, y, hac_lags=lags)  # type: ignore[arg-type]


def test_rejection_rate_when_the_sharpe_ratios_are_equal() -> None:
    rng = np.random.default_rng(20261222)
    reps, n = 2000, 250
    rejected = {("hac", 0.0): 0, ("memmel", 0.0): 0, ("hac", 0.3): 0, ("memmel", 0.3): 0}
    for ar in (0.0, 0.3):
        noise = rng.standard_normal((reps, 2, n + 50))
        noise[:, 1] = 0.5 * noise[:, 0] + math.sqrt(0.75) * noise[:, 1]
        series = signal.lfilter([math.sqrt(1 - ar**2)], [1.0, -ar], noise, axis=-1)[..., 50:]
        for x, y in series + 0.1:
            for method in ("hac", "memmel"):
                result = sharpe_difference(x, 2 * y, method=method)  # type: ignore[arg-type]
                rejected[method, ar] += result.p_value < 0.05
    # Independent returns: both are close to 5 %.
    assert 0.035 < rejected["hac", 0.0] / reps < 0.075
    assert 0.035 < rejected["memmel", 0.0] / reps < 0.065
    # Autocorrelated returns: Memmel's version goes wrong, the robust one much less.
    assert rejected["memmel", 0.3] / reps > 0.12
    assert rejected["hac", 0.3] / reps < 0.10


# ---------------------------------------------------------------- audit()
def test_audit_leaves_the_comparison_out_without_a_benchmark_series() -> None:
    returns = np.random.default_rng(0).normal(0.0, 0.01, (120, 3))
    for benchmark in (0.0, 0.001, np.float64(0.001)):
        report = audit(returns, benchmark=benchmark, n_boot=50, pbo_blocks=4)
        assert report.sharpe_vs_benchmark is None
        assert report.to_dict()["sharpe_vs_benchmark"] is None
        assert "enchmark Sharpe" not in report.to_markdown()


def test_audit_compares_the_selected_trial_with_a_benchmark_series() -> None:
    rng = np.random.default_rng(1)
    index = pd.date_range("2024-01-01", periods=200)
    market = pd.Series(rng.normal(0.0005, 0.01, 200), index=index)
    returns = pd.DataFrame(
        {name: 0.5 * market + rng.normal(0.0, 0.01, 200) for name in ("a", "b", "c")}
    )
    # The benchmark in another row order is aligned, as for the bootstrap tests.
    report = audit(returns, "b", market.iloc[::-1], n_boot=50, pbo_blocks=4)
    expected = sharpe_difference(returns["b"], market)
    assert report.sharpe_vs_benchmark == expected
    assert report.sharpe == expected.sharpe
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["sharpe_vs_benchmark"] == expected.to_dict()

    row = f"| Sharpe minus benchmark Sharpe | {expected.difference:.4f} | "
    assert row + f"p = {expected.p_value:.4f}" in report.to_markdown()
    (note,) = [n for n in report.notes if "equal Sharpe" in n]
    assert "above" in note if expected.difference > 0 else "below" in note
    assert "does not count the search over 3" in note

    alone = audit(returns["b"], benchmark=market, n_boot=50)
    assert alone.sharpe_vs_benchmark == expected
    assert not any("does not count the search" in n for n in alone.notes)


def test_audit_says_why_a_comparison_was_skipped() -> None:
    returns = np.random.default_rng(2).normal(0.001, 0.01, (120, 2))
    constant = audit(returns, benchmark=np.full(120, 0.0001), n_boot=50, pbo_blocks=4)
    assert constant.sharpe_vs_benchmark is None
    (note,) = [n for n in constant.notes if "skipped" in n]
    assert "nearly constant" in note

    short = audit(returns[:4], benchmark=returns[4:8, 1], n_boot=50)
    assert short.sharpe_vs_benchmark is None
    assert any("at least 5" in n for n in short.notes)
    assert short.notes[-1] == short.small_sample_warning
