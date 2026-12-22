from __future__ import annotations

import dataclasses
import json
import time

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest, chisquare, ttest_1samp

from overfit_audit._resample import stationary_bootstrap_indices
from overfit_audit.nulls import (
    TradeNull,
    block_bootstrap,
    draw_entries,
    false_positive_rate,
    garch11,
    gbm,
    random_trade_null,
    simulate_trades,
)
from overfit_audit.sharpe import probabilistic_sharpe_ratio


def test_gbm_simple_return_moments_and_log_innovation_correlation() -> None:
    mu, sigma = 0.003, 0.02
    corr = [[1.0, 0.65], [0.65, 1.0]]
    returns = gbm(100_000, n_assets=2, mu=mu, sigma=sigma, corr=corr, seed=32)

    assert returns.shape == (100_000, 2)
    np.testing.assert_allclose(returns.mean(axis=0), np.expm1(mu), rtol=0, atol=0.00025)
    expected_variance = np.exp(2 * mu) * np.expm1(sigma**2)
    np.testing.assert_allclose(returns.var(axis=0), expected_variance, rtol=0.025)
    np.testing.assert_allclose(np.corrcoef(np.log1p(returns), rowvar=False), corr, atol=0.015)


def test_gbm_reproducibility_shape_and_singular_correlation() -> None:
    samples = gbm(11, seed=532)
    assert samples.shape == (11,)
    np.testing.assert_array_equal(samples, gbm(11, seed=np.random.default_rng(532)))
    np.testing.assert_allclose(gbm(3, mu=0.1, sigma=0, seed=2), np.expm1(0.1))

    correlated = gbm(11, n_assets=2, corr=[[1.0, 1.0], [1.0, 1.0]], seed=532)
    np.testing.assert_allclose(correlated[:, 0], correlated[:, 1], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_obs": 0}, "n_obs"),
        ({"n_assets": 1.5}, "n_assets"),
        ({"mu": np.nan}, "mu"),
        ({"sigma": -0.1}, "sigma"),
        ({"n_assets": 2, "corr": [[1.0]]}, "shape"),
        ({"n_assets": 2, "corr": [[1.0, 0.2], [0.1, 1.0]]}, "symmetric"),
        ({"n_assets": 2, "corr": [[1.0, 1.1], [1.1, 1.0]]}, "positive semidefinite"),
    ],
)
def test_gbm_rejects_invalid_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gbm(**{"n_obs": 10, **kwargs})


def test_garch11_matches_scalar_recursion() -> None:
    n_obs, seed = 17, 9
    omega, alpha, beta, df = 1e-6, 0.12, 0.82, 5.0
    innovations = np.random.default_rng(seed).standard_t(df, n_obs) * np.sqrt((df - 2) / df)
    expected = np.empty(n_obs)
    variance = omega / (1 - (alpha + beta))
    for idx, innovation in enumerate(innovations):
        expected[idx] = np.sqrt(variance) * innovation
        variance = omega + alpha * expected[idx] ** 2 + beta * variance

    expected = np.expm1(expected)
    actual = garch11(n_obs, omega, alpha, beta, df, seed=np.random.default_rng(seed))
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    np.testing.assert_allclose(garch11(1, omega, alpha, beta, df, seed), expected[:1])


def test_garch11_simple_returns_stay_above_minus_one() -> None:
    # Crypto-like volatility with heavy tails used to give returns below -1.
    returns = garch11(20_000, omega=5e-4, alpha=0.2, beta=0.75, df=2.5, seed=3)
    assert np.isfinite(returns).all()
    assert returns.min() > -1.0
    assert (np.cumprod(1.0 + returns) > 0).all()


def test_garch11_moments_and_volatility_persistence() -> None:
    omega, alpha, beta, df = 3e-6, 0.14, 0.78, 8.0
    returns = garch11(100_000, omega, alpha, beta, df, seed=50)
    expected_variance = omega / (1 - alpha - beta)

    log_returns = np.log1p(returns)
    assert log_returns.mean() == pytest.approx(0.0, abs=0.0001)
    assert log_returns.var() == pytest.approx(expected_variance, rel=0.07)
    squared = log_returns**2
    assert np.corrcoef(squared[1:], squared[:-1])[0, 1] > 0.12
    assert np.corrcoef(squared[8:], squared[:-8])[0, 1] > 0.05


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_obs": False}, "n_obs"),
        ({"omega": 0.0}, "omega"),
        ({"alpha": -0.1}, "alpha"),
        ({"beta": 0.93}, "sum to less than one"),
        ({"df": 2.0}, "df"),
    ],
)
def test_garch11_rejects_invalid_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        garch11(**{"n_obs": 10, **kwargs})


def test_block_bootstrap_uses_shared_indices_and_preserves_rows() -> None:
    source = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) ** 2})
    idx = stationary_bootstrap_indices(len(source), 1, 4.0, seed=24)[0]
    sample = block_bootstrap(source, mean_block=4.0, demean=False, seed=24)
    np.testing.assert_array_equal(sample, source.to_numpy()[idx])
    single = block_bootstrap(source[["a"]], mean_block=4.0, demean=False, seed=24)
    assert single.shape == (10,)
    np.testing.assert_array_equal(single, sample[:, 0])


@pytest.mark.parametrize("n_obs", [1, 4, 8, 17, 31])
def test_block_bootstrap_uses_source_wraparound_for_any_output_length(n_obs: int) -> None:
    source = pd.Series(np.arange(8.0))
    sample = block_bootstrap(source, n_obs, mean_block=1e20, demean=False, seed=34)
    np.testing.assert_array_equal(sample, (sample[0] + np.arange(n_obs)) % len(source))


@pytest.mark.parametrize("n_obs", [1, 5, 8, 13, 40])
def test_block_bootstrap_draws_only_the_indices_it_returns(n_obs: int) -> None:
    source = pd.Series(np.arange(8.0))
    sample = block_bootstrap(source, n_obs, mean_block=3.0, demean=False, seed=51)
    assert sample.shape == (n_obs,)
    assert set(sample) <= set(source)
    steps = (sample[1:] - sample[:-1]) % len(source)
    # Each step continues the block (+1 with wraparound) or restarts at any row.
    assert np.any(steps == 1) or n_obs == 1

    rng = np.random.default_rng(51)
    block_bootstrap(source, n_obs, mean_block=3.0, demean=False, seed=rng)
    expected = np.random.default_rng(51)
    expected.integers(0, len(source), size=(1, n_obs))
    expected.random((1, n_obs))
    # Exactly n_obs starts and n_obs block decisions are drawn, whatever the source length.
    assert rng.random() == expected.random()


def test_block_bootstrap_demeans_source_before_joint_sampling() -> None:
    first = np.random.default_rng(37).normal(0.01, 0.02, 180)
    source = np.column_stack([first, 5 * first + 3])
    sample = block_bootstrap(source, 20_000, mean_block=3.0, seed=48)

    np.testing.assert_allclose(sample.mean(axis=0), 0, rtol=0, atol=0.002)
    np.testing.assert_allclose(sample[:, 1], 5 * sample[:, 0], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(
        sample, block_bootstrap(source, 20_000, mean_block=3.0, seed=np.random.default_rng(48))
    )


@pytest.mark.parametrize(
    ("source", "kwargs", "message"),
    [
        ([1.0], {}, "at least 2 periods"),
        ([1.0, 1.0], {}, "constant series"),
        ([1.0, np.nan], {}, "NaN or infinite"),
        ([1.0, 2.0], {"mean_block": 0.9}, "mean_block"),
        ([1.0, 2.0], {"n_obs": 0}, "n_obs"),
    ],
)
def test_block_bootstrap_rejects_invalid_inputs(
    source: list[float], kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        block_bootstrap(source, **kwargs)


@pytest.mark.parametrize("n_hits", [0, 4, 10])
def test_false_positive_rate_counts_and_exact_interval(n_hits: int) -> None:
    n_series = 10
    rng = np.random.default_rng(44)
    reference = np.random.default_rng(44)
    draws = iter(np.r_[np.ones(n_hits), np.zeros(n_series - n_hits)])

    def generate(rng_arg: np.random.Generator) -> np.ndarray:
        assert rng_arg is rng
        return np.array([next(draws), rng_arg.random()])

    def pipeline(sample: np.ndarray) -> bool:
        assert sample[1] == reference.random()
        return bool(sample[0])

    result = false_positive_rate(pipeline, generate, n_series, seed=rng)
    expected = binomtest(n_hits, n_series).proportion_ci(method="exact")
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == {
        "rate": n_hits / n_series,
        "n_hits": n_hits,
        "n_series": n_series,
        "ci_low": expected.low,
        "ci_high": expected.high,
    }


def test_false_positive_rate_psr_calibration() -> None:
    def pipeline(sample: np.ndarray) -> bool:
        return probabilistic_sharpe_ratio(sample) > 0.95

    def generate(rng: np.random.Generator) -> np.ndarray:
        return gbm(240, seed=rng)

    result = false_positive_rate(pipeline, generate, seed=73)
    assert result.ci_low < 0.05 < result.ci_high
    assert result == false_positive_rate(pipeline, generate, seed=73)
    with pytest.raises(ValueError, match="n_series"):
        false_positive_rate(pipeline, generate, n_series=0)


def _gbm_ohlc(
    n_obs: int,
    *,
    mu: float = 0.0,
    sigma: float = 0.01,
    spread: float = 0.005,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    returns = gbm(n_obs, mu=mu, sigma=sigma, seed=rng)
    close = 100.0 * np.cumprod(1.0 + returns)
    up = np.abs(rng.normal(0.0, spread, size=n_obs))
    down = np.minimum(np.abs(rng.normal(0.0, spread, size=n_obs)), 0.5)
    high = close * (1.0 + up)
    low = close * (1.0 - down)
    return high, low, close


def test_simulate_trades_hand_built_paths_and_cost() -> None:
    # Bar 0: entry price 100.0 for all single-path checks via dedicated segments.
    # Segment A (bars 0..3): long target hit on bar 2 (+4% target vs 2% stop -> R = +2.0)
    # Segment B (bars 4..7): long stop hit on bar 6 (-2% stop -> R = -1.0)
    # Segment C (bars 8..11): long stop & target both hit on bar 9 -> stop wins (R = -1.0)
    # Segment D (bars 12..15): long time exit at bar 15 (close 101.0 -> R = +0.5)
    # Segment E (bars 16..19): short target hit on bar 18 (-4% target vs 2% stop -> R = +2.0)
    # Segment F (bars 20..23): short stop hit on bar 22 (+2% stop -> R = -1.0)
    # Segment G (bars 24..27): short stop & target both hit on bar 25 -> stop wins (R = -1.0)
    # Segment H (bars 28..31): short time exit at bar 31 (close 99.0 -> R = +0.5)
    close = np.array(
        [
            100.0, 101.0, 103.0, 102.0,  # A: 0..3
            100.0, 99.0, 98.5, 99.0,     # B: 4..7
            100.0, 102.0, 101.0, 101.0,  # C: 8..11
            100.0, 100.5, 100.8, 101.0,  # D: 12..15
            100.0, 99.0, 97.0, 98.0,     # E: 16..19
            100.0, 101.0, 101.5, 101.0,  # F: 20..23
            100.0, 98.0, 99.0, 99.0,     # G: 24..27
            100.0, 99.5, 99.2, 99.0,     # H: 28..31
        ],
        dtype=np.float64,
    )
    high = close.copy()
    low = close.copy()
    high[2] = 104.0  # A: reaches long target 104.0
    low[6] = 98.0    # B: reaches long stop 98.0
    high[9] = 105.0  # C: reaches both target 104.0 and stop 98.0 on same bar
    low[9] = 97.5
    low[18] = 96.0   # E: reaches short target 96.0
    high[22] = 102.0  # F: reaches short stop 102.0
    high[25] = 102.5  # G: reaches both stop 102.0 and target 96.0 on same bar
    low[25] = 95.0

    trades = pd.DataFrame(
        {
            "entry": [0, 4, 8, 12, 12, 16, 20, 24, 28, 28],
            "side": [1, "long", 1, "long", 1, -1, "short", -1, "short", -1],
            "stop": [0.02] * 10,
            "target": [0.04, 0.04, 0.04, 0.04, np.nan, 0.04, 0.04, 0.04, 0.04, np.nan],
            "max_bars": [3] * 10,
        }
    )
    expected = np.array([2.0, -1.0, -1.0, 0.5, 0.5, 2.0, -1.0, -1.0, 0.5, 0.5])

    gross = simulate_trades(trades, high, low, close, cost=0.0)
    np.testing.assert_allclose(gross, expected, rtol=0, atol=1e-12)

    cost = 0.003
    net = simulate_trades(trades, high, low, close, cost=cost)
    np.testing.assert_allclose(net, expected - cost / 0.02, rtol=0, atol=1e-12)

    # Verify timestamp entries work identically on pandas Series with a DatetimeIndex.
    dates = pd.date_range("2024-01-01", periods=len(close), freq="D")
    ts_trades = trades.copy()
    ts_trades["entry"] = dates[trades["entry"].to_numpy()]
    ts_net = simulate_trades(
        ts_trades,
        pd.Series(high, index=dates),
        pd.Series(low, index=dates),
        pd.Series(close, index=dates),
        cost=cost,
    )
    np.testing.assert_allclose(ts_net, net, rtol=0, atol=1e-15)


def test_simulate_trades_matches_scalar_bar_loop_oracle() -> None:
    rng = np.random.default_rng(123)
    high, low, close = _gbm_ohlc(300, mu=0.0, sigma=0.015, spread=0.01, rng=rng)
    horizons = [1, 2, 3, 4, 5, 16, 33]
    rows = []
    for k in range(60):
        max_b = horizons[k % len(horizons)]
        rows.append(
            {
                "entry": int(rng.integers(0, len(close) - max_b)),
                "side": 1 if k % 2 == 0 else -1,
                "stop": float(rng.choice([0.01, 0.025, 0.05])),
                "target": np.nan if k % 5 == 0 else float(rng.choice([0.02, 0.04, 0.08])),
                "max_bars": max_b,
            }
        )
    trades = pd.DataFrame(rows)
    cost = 0.0015

    actual = simulate_trades(trades, high, low, close, cost=cost)

    expected = np.empty(len(trades), dtype=np.float64)
    for idx, row in trades.iterrows():
        i = int(row["entry"])
        side = int(row["side"])
        stop = float(row["stop"])
        target = float(row["target"])
        max_b = int(row["max_bars"])
        e = close[i]
        stop_lvl = e * (1.0 - stop) if side == 1 else e * (1.0 + stop)
        has_target = not np.isnan(target)
        if has_target:
            target_lvl = e * (1.0 + target) if side == 1 else e * (1.0 - target)
        else:
            target_lvl = 0.0
        r_val = None
        for bar in range(i + 1, i + max_b + 1):
            hit_stop = low[bar] <= stop_lvl if side == 1 else high[bar] >= stop_lvl
            if hit_stop:
                r_val = -1.0
                break
            if has_target:
                hit_target = high[bar] >= target_lvl if side == 1 else low[bar] <= target_lvl
                if hit_target:
                    r_val = target / stop
                    break
        if r_val is None:
            r_val = side * (close[i + max_b] / e - 1.0) / stop
        expected[idx] = r_val - cost / stop

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("statistic", ["mean_r", "total_r", "sharpe_r"])
def test_random_trade_null_observed_matches_simulate_trades(statistic: str) -> None:
    rng = np.random.default_rng(77)
    high, low, close = _gbm_ohlc(200, mu=0.0005, sigma=0.015, spread=0.008, rng=rng)
    dates = pd.date_range("2023-01-01", periods=len(close), freq="D")
    trades = pd.DataFrame(
        {
            "entry": dates[[5, 18, 42, 75, 110, 145, 170]],
            "side": [1, -1, "long", "short", 1, -1, 1],
            "stop": [0.02, 0.02, 0.03, 0.03, 0.02, 0.02, 0.03],
            "target": [0.04, 0.04, np.nan, 0.06, 0.04, 0.04, np.nan],
            "max_bars": [10, 10, 12, 12, 10, 10, 12],
        }
    )
    h_s = pd.Series(high, index=dates)
    l_s = pd.Series(low, index=dates)
    c_s = pd.Series(close, index=dates)
    cost = 0.001

    sim_r = simulate_trades(trades, h_s, l_s, c_s, cost=cost)
    if statistic == "mean_r":
        expected_obs = float(np.mean(sim_r))
    elif statistic == "total_r":
        expected_obs = float(np.sum(sim_r))
    else:
        expected_obs = float(np.mean(sim_r) / np.std(sim_r, ddof=1))

    result = random_trade_null(
        trades,
        h_s,
        l_s,
        c_s,
        window="month",
        statistic=statistic,
        n_sims=100,
        cost=cost,
        seed=11,
    )
    assert result.observed == pytest.approx(expected_obs, rel=0, abs=1e-15)
    assert result.statistic == statistic
    assert result.window == "month"
    assert result.n_sims == 100
    assert result.n_trades == len(trades)
    assert result.null_values.shape == (100,)


def test_random_trade_null_sharpe_r_zero_deviation_is_zero() -> None:
    # Constant price path: every trade has identical time-exit R = 0.0 -> sharpe_r = 0.0.
    close = np.full(30, 100.0)
    trades = pd.DataFrame(
        {
            "entry": [0, 5, 10, 15],
            "side": [1, 1, 1, 1],
            "stop": [0.05] * 4,
            "target": [0.10] * 4,
            "max_bars": [5] * 4,
        }
    )
    result = random_trade_null(
        trades,
        close,
        close,
        close,
        window="all",
        statistic="sharpe_r",
        n_sims=50,
        cost=0.001,
        seed=0,
    )
    assert result.observed == 0.0
    assert np.all(result.null_values == 0.0)
    assert result.null_std == 0.0
    assert result.p_value == 1.0
    assert result.share_better == 0.0


def test_random_trade_null_reproducibility_and_seed_variation() -> None:
    rng = np.random.default_rng(19)
    high, low, close = _gbm_ohlc(180, mu=0.0, sigma=0.02, spread=0.01, rng=rng)
    trades = pd.DataFrame(
        {
            "entry": [10, 35, 70, 115, 150],
            "side": [1, -1, 1, -1, 1],
            "stop": [0.02] * 5,
            "target": [0.04] * 5,
            "max_bars": [10] * 5,
        }
    )
    first = random_trade_null(trades, high, low, close, window=30, n_sims=200, seed=42)
    second = random_trade_null(trades, high, low, close, window=30, n_sims=200, seed=42)
    from_gen = random_trade_null(
        trades, high, low, close, window=30, n_sims=200, seed=np.random.default_rng(42)
    )
    other = random_trade_null(trades, high, low, close, window=30, n_sims=200, seed=99)

    assert first.to_dict() == second.to_dict()
    assert first.to_dict() == from_gen.to_dict()
    np.testing.assert_array_equal(first.null_values, second.null_values)
    np.testing.assert_array_equal(first.null_values, from_gen.null_values)
    assert not np.array_equal(first.null_values, other.null_values)

    with pytest.raises(dataclasses.FrozenInstanceError):
        first.p_value = 0.5  # type: ignore[misc]


def test_draw_entries_respects_month_integer_and_all_windows() -> None:
    # Multi-month tz-aware DatetimeIndex across year boundary.
    dates = pd.date_range("2023-11-15", periods=95, freq="D", tz="UTC")
    trades = pd.DataFrame(
        {
            "entry": [dates[3], dates[25], dates[60], dates[82]],
            "max_bars": [5, 8, 6, 10],
        }
    )
    drawn_month = draw_entries(trades, dates, window="month", n_sims=300, seed=7)
    assert drawn_month.shape == (300, 4)

    real_pos = dates.get_indexer(trades["entry"])
    for col, (orig_pos, max_b) in enumerate(zip(real_pos, trades["max_bars"], strict=True)):
        col_draws = drawn_month[:, col]
        assert np.all(col_draws >= 0)
        assert np.all(col_draws + max_b <= len(dates) - 1)
        drawn_dates = dates[col_draws]
        assert np.all(drawn_dates.year == dates[orig_pos].year)
        assert np.all(drawn_dates.month == dates[orig_pos].month)

    # Integer block window: entry // w preserved and room respected.
    int_trades = pd.DataFrame({"entry": [2, 17, 44, 83], "max_bars": [4, 7, 5, 10]})
    w = 15
    drawn_int = draw_entries(int_trades, pd.RangeIndex(95), window=w, n_sims=300, seed=8)
    assert drawn_int.shape == (300, 4)
    for col, (orig_pos, max_b) in enumerate(
        zip(int_trades["entry"], int_trades["max_bars"], strict=True)
    ):
        col_draws = drawn_int[:, col]
        assert np.all(col_draws // w == orig_pos // w)
        assert np.all(col_draws + max_b <= 94)

    # "all" window: any bar with max_bars room.
    drawn_all = draw_entries(int_trades, np.arange(95), window="all", n_sims=300, seed=9)
    assert drawn_all.shape == (300, 4)
    for col, max_b in enumerate(int_trades["max_bars"]):
        col_draws = drawn_all[:, col]
        assert np.all((col_draws >= 0) & (col_draws + max_b <= 94))


@pytest.mark.slow
def test_random_trade_null_calibration_under_zero_drift_gbm() -> None:
    n_series = 200
    n_bars = 240
    n_trades = 20
    max_bars = 10
    rng = np.random.default_rng(2026)

    hits = 0
    for _ in range(n_series):
        high, low, close = _gbm_ohlc(n_bars, mu=0.0, sigma=0.015, spread=0.008, rng=rng)
        # Place real trades uniformly within each 60-bar block (4 blocks x 5 trades).
        entries = np.concatenate(
            [
                rng.integers(b * 60, min((b + 1) * 60, n_bars - max_bars), size=5)
                for b in range(4)
            ]
        )
        trades = pd.DataFrame(
            {
                "entry": entries,
                "side": np.where(np.arange(n_trades) % 2 == 0, 1, -1),
                "stop": np.full(n_trades, 0.025),
                "target": np.full(n_trades, 0.05),
                "max_bars": np.full(n_trades, max_bars, dtype=np.int64),
            }
        )
        res = random_trade_null(
            trades, high, low, close, window=60, statistic="mean_r", n_sims=200, seed=rng
        )
        if res.p_value < 0.05:
            hits += 1

    ci = binomtest(hits, n_series).proportion_ci(confidence_level=0.95, method="exact")
    assert ci.low <= 0.05 <= ci.high


def test_random_trade_null_avoids_drift_trap() -> None:
    n_series = 120
    n_bars = 400
    n_trades = 40
    max_bars = 10
    rng = np.random.default_rng(31415)

    ttest_hits = 0
    null_hits = 0
    for _ in range(n_series):
        high, low, close = _gbm_ohlc(n_bars, mu=0.005, sigma=0.01, spread=0.004, rng=rng)
        entries = rng.integers(0, n_bars - max_bars, size=n_trades)
        trades = pd.DataFrame(
            {
                "entry": entries,
                "side": np.ones(n_trades, dtype=np.int64),
                "stop": np.full(n_trades, 0.03),
                "target": np.full(n_trades, 0.06),
                "max_bars": np.full(n_trades, max_bars, dtype=np.int64),
            }
        )
        r_vals = simulate_trades(trades, high, low, close)
        if ttest_1samp(r_vals, 0.0, alternative="greater").pvalue < 0.05:
            ttest_hits += 1
        res = random_trade_null(
            trades, high, low, close, window="all", statistic="mean_r", n_sims=200, seed=rng
        )
        if res.p_value < 0.05:
            null_hits += 1

    assert ttest_hits / n_series > 0.75
    ci = binomtest(null_hits, n_series).proportion_ci(confidence_level=0.95, method="exact")
    assert ci.low <= 0.05 <= ci.high


def test_random_trade_null_detects_planted_edge() -> None:
    rng = np.random.default_rng(2718)
    n_bars = 500
    returns = gbm(n_bars, mu=0.0, sigma=0.01, seed=rng)
    real_entries = np.arange(15, 480, 25)
    # Plant a strong upward jump right after each real entry.
    for entry in real_entries:
        returns[entry + 1] = 0.05
    close = 100.0 * np.cumprod(1.0 + returns)
    high = close * 1.003
    low = close * 0.997

    trades = pd.DataFrame(
        {
            "entry": real_entries,
            "side": np.ones(len(real_entries), dtype=np.int64),
            "stop": np.full(len(real_entries), 0.02),
            "target": np.full(len(real_entries), 0.04),
            "max_bars": np.full(len(real_entries), 5, dtype=np.int64),
        }
    )
    res = random_trade_null(
        trades, high, low, close, window=50, statistic="mean_r", n_sims=500, seed=0
    )
    assert res.p_value < 0.01
    assert res.share_better < 0.01
    assert res.observed > res.null_q95


def test_random_trade_null_validation_errors() -> None:
    close = np.linspace(100.0, 110.0, 40)
    high = close * 1.02
    low = close * 0.98
    valid_trades = pd.DataFrame(
        {
            "entry": [2, 10, 20],
            "side": [1, -1, "long"],
            "stop": [0.02, 0.02, 0.02],
            "target": [0.04, np.nan, 0.04],
            "max_bars": [5, 5, 5],
        }
    )

    # Price validation
    bad_nan = close.copy()
    bad_nan[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        simulate_trades(valid_trades, high, low, bad_nan)

    bad_inf = high.copy()
    bad_inf[2] = np.inf
    with pytest.raises(ValueError, match="finite"):
        simulate_trades(valid_trades, bad_inf, low, close)

    bad_nonpos = low.copy()
    bad_nonpos[1] = 0.0
    with pytest.raises(ValueError, match="positive"):
        simulate_trades(valid_trades, high, bad_nonpos, close)

    with pytest.raises(ValueError, match="equal length"):
        simulate_trades(valid_trades, high[:-1], low, close)

    with pytest.raises(ValueError, match="low <= high"):
        simulate_trades(valid_trades, low, high, close)

    bad_close = close.copy()
    bad_close[4] = high[4] + 1.0
    with pytest.raises(ValueError, match="low <= close <= high"):
        simulate_trades(valid_trades, high, low, bad_close)

    with pytest.raises(ValueError, match="1-D"):
        simulate_trades(valid_trades, high.reshape(2, 20), low, close)

    with pytest.raises(ValueError, match="empty"):
        simulate_trades(valid_trades, np.array([]), np.array([]), np.array([]))

    d1 = pd.date_range("2024-01-01", periods=40, freq="D")
    d2 = pd.date_range("2024-01-02", periods=40, freq="D")
    with pytest.raises(ValueError, match="same index"):
        simulate_trades(
            valid_trades,
            pd.Series(high, index=d1),
            pd.Series(low, index=d2),
            pd.Series(close, index=d1),
        )

    # Trades frame and column validation
    with pytest.raises(ValueError, match="DataFrame"):
        simulate_trades([{"entry": 0}], high, low, close)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="missing required columns"):
        simulate_trades(valid_trades.drop(columns=["stop"]), high, low, close)

    with pytest.raises(ValueError, match="at least one row"):
        simulate_trades(valid_trades.iloc[:0], high, low, close)

    bad_entry_oob = valid_trades.copy()
    bad_entry_oob.loc[1, "entry"] = 40
    with pytest.raises(ValueError, match="row 1"):
        simulate_trades(bad_entry_oob, high, low, close)

    bad_room = valid_trades.copy()
    bad_room.loc[2, "entry"] = 36
    with pytest.raises(ValueError, match="row 2"):
        simulate_trades(bad_room, high, low, close)

    bad_ts_no_dt = valid_trades.copy()
    bad_ts_no_dt["entry"] = d1[[2, 10, 20]]
    with pytest.raises(ValueError, match="DatetimeIndex"):
        simulate_trades(bad_ts_no_dt, high, low, close)

    bad_ts_missing = valid_trades.copy()
    bad_ts_missing["entry"] = [d1[2], pd.Timestamp("2025-01-01"), d1[20]]
    with pytest.raises(ValueError, match="row 1"):
        simulate_trades(
            bad_ts_missing,
            pd.Series(high, index=d1),
            pd.Series(low, index=d1),
            pd.Series(close, index=d1),
        )

    dup_idx = pd.DatetimeIndex([d1[0]] * 2 + list(d1[2:]))
    with pytest.raises(ValueError, match="duplicate"):
        simulate_trades(
            bad_ts_no_dt,
            pd.Series(high, index=dup_idx),
            pd.Series(low, index=dup_idx),
            pd.Series(close, index=dup_idx),
        )

    bad_side = valid_trades.copy()
    bad_side["side"] = [1, "flat", 1]
    with pytest.raises(ValueError, match="side"):
        simulate_trades(bad_side, high, low, close)

    bad_stop = valid_trades.copy()
    bad_stop.loc[0, "stop"] = 0.0
    with pytest.raises(ValueError, match="stop"):
        simulate_trades(bad_stop, high, low, close)

    bad_target = valid_trades.copy()
    bad_target.loc[1, "target"] = -0.01
    with pytest.raises(ValueError, match="target"):
        simulate_trades(bad_target, high, low, close)

    bad_max_bars = valid_trades.copy()
    bad_max_bars.loc[0, "max_bars"] = 0
    with pytest.raises(ValueError, match="max_bars"):
        simulate_trades(bad_max_bars, high, low, close)

    # Cost, window, candidates, statistic, n_sims validation
    with pytest.raises(ValueError, match="cost"):
        simulate_trades(valid_trades, high, low, close, cost=-0.001)

    with pytest.raises(ValueError, match="DatetimeIndex"):
        draw_entries(valid_trades, pd.RangeIndex(40), window="month")

    with pytest.raises(ValueError, match="window"):
        draw_entries(valid_trades, pd.RangeIndex(40), window="week")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="window"):
        draw_entries(valid_trades, pd.RangeIndex(40), window=0)

    with pytest.raises(ValueError, match="window"):
        draw_entries(valid_trades, pd.RangeIndex(40), window=True)

    # Last block has bars 30..39; max_bars=10 needs j <= 29 -> zero candidates in block 3.
    no_cand_trades = pd.DataFrame({"entry": [5, 32], "max_bars": [3, 10]})
    with pytest.raises(ValueError, match="row 1"):
        draw_entries(no_cand_trades, pd.RangeIndex(40), window=10, n_sims=10, seed=0)

    with pytest.raises(ValueError, match="statistic"):
        random_trade_null(
            valid_trades,
            high,
            low,
            close,
            window="all",
            statistic="median_r",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="at least 2 trades"):
        random_trade_null(
            valid_trades.iloc[:1],
            high,
            low,
            close,
            window="all",
            statistic="sharpe_r",
            n_sims=10,
            seed=0,
        )

    with pytest.raises(ValueError, match="n_sims"):
        random_trade_null(valid_trades, high, low, close, window="all", n_sims=0)


def test_trade_null_to_dict_json_round_trip() -> None:
    rng = np.random.default_rng(55)
    high, low, close = _gbm_ohlc(120, mu=0.0, sigma=0.015, spread=0.008, rng=rng)
    trades = pd.DataFrame(
        {
            "entry": [5, 25, 50, 80, 100],
            "side": [1, -1, 1, -1, 1],
            "stop": [0.02] * 5,
            "target": [0.04] * 5,
            "max_bars": [8] * 5,
        }
    )
    result = random_trade_null(
        trades, high, low, close, window=np.int64(25), n_sims=100, cost=0.001, seed=3
    )
    assert isinstance(result, TradeNull)
    payload = result.to_dict()
    assert "null_values" not in payload
    assert set(payload) == {
        "statistic",
        "window",
        "observed",
        "null_mean",
        "null_std",
        "null_q05",
        "null_q50",
        "null_q95",
        "p_value",
        "share_better",
        "n_sims",
        "n_trades",
        "min_candidates",
    }
    round_tripped = json.loads(json.dumps(payload, allow_nan=False))
    assert round_tripped == payload
    assert round_tripped["window"] == 25


def test_random_trade_null_speed_benchmark() -> None:
    rng = np.random.default_rng(2025)
    n_bars = 50_000
    n_trades = 2_000
    n_sims = 1_000
    high, low, close = _gbm_ohlc(n_bars, mu=0.0, sigma=0.01, spread=0.005, rng=rng)
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="h")

    # 10 distinct (side, stop, target, max_bars) shapes.
    shapes = [
        (1, 0.01, 0.02, 12),
        (-1, 0.01, 0.02, 12),
        (1, 0.015, 0.03, 24),
        (-1, 0.015, 0.03, 24),
        (1, 0.02, 0.04, 48),
        (-1, 0.02, 0.04, 48),
        (1, 0.02, np.nan, 36),
        (-1, 0.02, np.nan, 36),
        (1, 0.025, 0.05, 72),
        (-1, 0.025, 0.05, 72),
    ]
    shape_idx = np.arange(n_trades) % len(shapes)
    entries = rng.integers(0, n_bars - 100, size=n_trades)
    trades = pd.DataFrame(
        {
            "entry": entries,
            "side": [shapes[i][0] for i in shape_idx],
            "stop": [shapes[i][1] for i in shape_idx],
            "target": [shapes[i][2] for i in shape_idx],
            "max_bars": [shapes[i][3] for i in shape_idx],
        }
    )

    h_s = pd.Series(high, index=dates)
    l_s = pd.Series(low, index=dates)
    c_s = pd.Series(close, index=dates)

    start = time.perf_counter()
    res = random_trade_null(
        trades,
        h_s,
        l_s,
        c_s,
        window="month",
        statistic="mean_r",
        n_sims=n_sims,
        cost=0.0005,
        seed=0,
    )
    elapsed = time.perf_counter() - start

    assert res.null_values.shape == (n_sims,)
    assert res.n_trades == n_trades
    assert np.isfinite(res.observed)
    assert elapsed < 10.0, f"random_trade_null benchmark took {elapsed:.2f}s (limit: 10.0s)"


def test_random_trade_null_edge_cases() -> None:
    close = np.linspace(100.0, 110.0, 40)
    high = close * 1.02
    low = close * 0.98
    dates = pd.date_range("2024-01-20", periods=40, freq="D")

    # Custom DataFrame index label is included in row-naming error messages.
    labeled = pd.DataFrame(
        {
            "entry": [5, 36],
            "side": [1, -1],
            "stop": [0.02, 0.02],
            "target": [0.04, 0.04],
            "max_bars": [5, 5],
        },
        index=["alpha", "beta"],
    )
    with pytest.raises(ValueError, match="beta"):
        simulate_trades(labeled, high, low, close)

    # Month with no candidate bars having max_bars room raises ValueError naming the row.
    # Dates span Jan 20..31 (12 bars) and Feb 1..28 (28 bars); bar 35 with max_bars=30 has no room
    # in Feb (earliest Feb bar is 12; 12 + 30 = 42 > 39).
    month_no_cand = pd.DataFrame({"entry": [2, 35], "max_bars": [3, 30]}, index=["ok", "late"])
    with pytest.raises(ValueError, match="late"):
        draw_entries(month_no_cand, dates, window="month", n_sims=5, seed=0)

    # n_sims=1 yields finite null_std == 0.0 and valid JSON output.
    trades = pd.DataFrame(
        {
            "entry": [2, 10],
            "side": [1, -1],
            "stop": [0.02, 0.02],
            "target": [0.04, 0.04],
            "max_bars": [5, 5],
        }
    )
    one_sim = random_trade_null(trades, high, low, close, window="all", n_sims=1, seed=0)
    assert one_sim.null_std == 0.0
    assert json.loads(json.dumps(one_sim.to_dict(), allow_nan=False))["n_sims"] == 1

    # Boolean values and infinite targets are rejected cleanly.
    bad_inf_target = trades.copy()
    bad_inf_target.loc[0, "target"] = np.inf
    with pytest.raises(ValueError, match="target"):
        simulate_trades(bad_inf_target, high, low, close)

    bad_bool_cost = True
    with pytest.raises(ValueError, match="cost"):
        simulate_trades(trades, high, low, close, cost=bad_bool_cost)  # type: ignore[arg-type]

    bad_bool_side = trades.copy()
    bad_bool_side["side"] = [True, False]
    with pytest.raises(ValueError, match="side"):
        simulate_trades(bad_bool_side, high, low, close)


# ---------------------------------------------------------------------------
# Row-order ties, strictly increasing price index and missing trade values
# ---------------------------------------------------------------------------


def _two_value_case() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    # Every trade ends at the stop (R = -1) or at the target (R = 7/3), so the
    # mean R of any trade history is one of a few values and floating-point
    # rounding decides ties.
    rng = np.random.default_rng(1)
    n = 600
    idx = pd.date_range("2022-01-03", periods=n, freq="B")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=idx)
    high = close * 1.01
    low = close * 0.99
    trades = pd.DataFrame(
        {
            "entry": np.arange(5, 5 + 25 * 20, 20),
            "side": 1,
            "stop": 0.03,
            "target": 0.07,
            "max_bars": 60,
        }
    )
    return trades, high, low, close


def test_row_order_does_not_change_ties() -> None:
    trades, high, low, close = _two_value_case()
    r = simulate_trades(trades, high, low, close)
    assert np.unique(np.round(r, 12)).size == 2

    ref = random_trade_null(trades, high, low, close, window="all", n_sims=2000, seed=0)
    for s in range(12):
        shuffled = trades.sample(frac=1, random_state=s).reset_index(drop=True)
        res = random_trade_null(shuffled, high, low, close, window="all", n_sims=2000, seed=0)
        assert abs(res.observed - ref.observed) <= 1e-12
        assert abs(res.p_value - ref.p_value) <= 1e-12
        assert abs(res.share_better - ref.share_better) <= 1e-12


def test_near_equal_null_counts_as_tie() -> None:
    trades, high, low, close = _two_value_case()
    res = random_trade_null(trades, high, low, close, window="all", n_sims=2000, seed=0)
    null = res.null_values
    tie = np.isclose(null, res.observed, rtol=1e-9, atol=1e-12)
    assert tie.any()
    above = (null > res.observed) & ~tie
    assert res.p_value == pytest.approx((1 + int(np.count_nonzero(above | tie))) / 2001)
    assert res.share_better == pytest.approx(int(np.count_nonzero(above)) / 2000)


def _prices(index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(index)))), index=index)
    return close * 1.01, close * 0.99, close


_DATES = pd.date_range("2022-01-03", periods=300, freq="B")
_BAD_INDEXES = {
    "descending": _DATES[::-1],
    "unsorted": _DATES[np.r_[0:100, 150:200, 100:150, 200:300]],
    "duplicate": pd.DatetimeIndex(
        list(_DATES[:100]) + [_DATES[99]] + list(_DATES[101:])
    ),
}


@pytest.mark.parametrize("kind", sorted(_BAD_INDEXES))
@pytest.mark.parametrize("entry_kind", ["positions", "timestamps"])
def test_price_index_must_be_strictly_increasing(kind: str, entry_kind: str) -> None:
    index = _BAD_INDEXES[kind]
    high, low, close = _prices(index)
    positions = [10, 50, 90]
    entries = positions if entry_kind == "positions" else index[positions]
    trades = pd.DataFrame(
        {"entry": entries, "side": 1, "stop": 0.02, "target": 0.04, "max_bars": 5}
    )
    pattern = "duplicate" if kind == "duplicate" else "strictly increasing"
    with pytest.raises(ValueError, match=pattern):
        simulate_trades(trades, high, low, close)
    for window in ("month", "all", 20):
        with pytest.raises(ValueError, match=pattern):
            random_trade_null(trades, high, low, close, window=window, n_sims=50, seed=0)
        with pytest.raises(ValueError, match=pattern):
            draw_entries(trades, index, window=window, n_sims=50, seed=0)


def test_trade_null_reports_smallest_entry_window_at_series_end() -> None:
    dates = pd.date_range("2022-01-01", "2022-02-06")
    high, low, close = _prices(dates)
    trades = pd.DataFrame(
        {"entry": dates[[5, 31]], "side": 1, "stop": 0.02, "target": 0.04, "max_bars": 5}
    )
    result = random_trade_null(trades, high, low, close, n_sims=50, seed=0)
    assert result.min_candidates == 1
    assert result.to_dict()["min_candidates"] == 1
    wider = random_trade_null(trades, high, low, close, window="all", n_sims=50, seed=0)
    assert wider.min_candidates == len(dates) - 5


def test_increasing_index_still_accepted() -> None:
    high, low, close = _prices(_DATES)
    trades = pd.DataFrame(
        {"entry": _DATES[[10, 50, 90]], "side": 1, "stop": 0.02, "target": 0.04, "max_bars": 5}
    )
    res = random_trade_null(trades, high, low, close, window="month", n_sims=50, seed=0)
    assert 0.0 < res.p_value <= 1.0


def _with_missing(column: str, kind: str) -> pd.DataFrame:
    trades = pd.DataFrame(
        {"entry": [10, 50, 90], "side": [1, 1, 1], "stop": 0.02, "target": 0.04, "max_bars": 5}
    )
    values = list(trades[column])
    if kind == "pd.NA":
        trades[column] = pd.Series([values[0], pd.NA, values[2]], dtype=object)
    elif kind == "None":
        trades[column] = pd.Series([values[0], None, values[2]], dtype=object)
    elif kind == "NaN":
        trades[column] = pd.Series([float(values[0]), np.nan, float(values[2])])
    else:  # nullable extension dtype holding pd.NA
        dtype = "Float64" if column in ("stop", "target") else "Int64"
        trades[column] = pd.array([values[0], pd.NA, values[2]], dtype=dtype)
    return trades


@pytest.mark.parametrize("kind", ["pd.NA", "None", "NaN", "nullable"])
@pytest.mark.parametrize("column", ["entry", "side", "stop", "max_bars"])
def test_missing_values_give_value_error(column: str, kind: str) -> None:
    high, low, close = _prices(_DATES)
    trades = _with_missing(column, kind)
    pattern = rf"trades\['{column}'\] is missing at row 1"
    with pytest.raises(ValueError, match=pattern):
        simulate_trades(trades, high, low, close)
    with pytest.raises(ValueError, match=pattern):
        random_trade_null(trades, high, low, close, window="all", n_sims=20, seed=0)
    if column in ("entry", "max_bars"):
        with pytest.raises(ValueError, match=pattern):
            draw_entries(trades, _DATES, window="all", n_sims=20, seed=0)


def test_missing_side_in_string_column() -> None:
    high, low, close = _prices(_DATES)
    trades = pd.DataFrame(
        {
            "entry": [10, 50, 90],
            "side": pd.array(["long", pd.NA, "short"], dtype="string"),
            "stop": 0.02,
            "target": 0.04,
            "max_bars": 5,
        }
    )
    with pytest.raises(ValueError, match=r"trades\['side'\] is missing at row 1"):
        simulate_trades(trades, high, low, close)


@pytest.mark.parametrize("kind", ["NaN", "NaN object"])
def test_nan_target_means_no_target(kind: str) -> None:
    high, low, close = _prices(_DATES)
    trades = _with_missing("target", "NaN")
    if kind == "NaN object":
        trades["target"] = pd.Series([0.04, np.nan, 0.04], dtype=object)
    no_target_row = pd.DataFrame(
        {"entry": [50], "side": [1], "stop": [0.02], "target": [np.nan], "max_bars": [5]}
    )
    r = simulate_trades(trades, high, low, close)
    assert r[1] == simulate_trades(no_target_row, high, low, close)[0]


@pytest.mark.parametrize("kind", ["pd.NA", "None", "nullable"])
def test_none_or_na_target_gives_value_error(kind: str) -> None:
    high, low, close = _prices(_DATES)
    trades = _with_missing("target", kind)
    pattern = r"trades\['target'\] is missing at row 1"
    with pytest.raises(ValueError, match=pattern):
        simulate_trades(trades, high, low, close)
    with pytest.raises(ValueError, match=pattern):
        random_trade_null(trades, high, low, close, window="all", n_sims=20, seed=0)


def _mixed_trades() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    dates = pd.date_range("2021-01-04", periods=520, freq="B")
    high, low, close = _prices(dates)
    rng = np.random.default_rng(7)
    n = 30
    trades = pd.DataFrame(
        {
            "entry": np.sort(rng.choice(np.arange(5, 480), n, replace=False)),
            "side": rng.choice([1, -1], n),
            "stop": rng.choice([0.02, 0.03], n),
            "target": rng.choice([0.04, 0.06, np.nan], n),
            "max_bars": rng.choice([5, 10], n),
        }
    )
    # Two identical trades on the same bar and one that differs only in side.
    extra = trades.iloc[[3, 3, 3]].copy()
    extra.iloc[2, extra.columns.get_loc("side")] *= -1
    return pd.concat([trades, extra], ignore_index=True), high, low, close


@pytest.mark.parametrize("statistic", ["mean_r", "total_r", "sharpe_r"])
@pytest.mark.parametrize("window", ["month", 20, "all"])
def test_row_order_does_not_change_the_null(window: str | int, statistic: str) -> None:
    trades, high, low, close = _mixed_trades()
    kwargs = {"window": window, "statistic": statistic, "n_sims": 500, "seed": 3}
    ref = random_trade_null(trades, high, low, close, **kwargs)
    for s in range(6):
        shuffled = trades.sample(frac=1, random_state=s).reset_index(drop=True)
        res = random_trade_null(shuffled, high, low, close, **kwargs)
        assert res.observed == ref.observed
        assert res.p_value == ref.p_value
        assert res.share_better == ref.share_better
        np.testing.assert_array_equal(res.null_values, ref.null_values)


@pytest.mark.parametrize("window", ["month", 20, "all"])
def test_draw_entries_draws_follow_the_trade_not_the_row(window: str | int) -> None:
    trades, _, _, close = _mixed_trades()
    trades = trades.drop_duplicates(subset=["entry", "max_bars"]).reset_index(drop=True)
    ref = draw_entries(trades, close.index, window=window, n_sims=200, seed=11)
    perm = np.random.default_rng(5).permutation(len(trades))
    shuffled = draw_entries(trades.iloc[perm], close.index, window=window, n_sims=200, seed=11)
    np.testing.assert_array_equal(shuffled, ref[:, perm])


@pytest.mark.parametrize("window", ["month", "all", 25])
def test_draw_entries_is_uniform_over_candidates(window: str | int) -> None:
    dates = pd.date_range("2023-01-02", periods=160, freq="B")
    max_bars = 4
    trades = pd.DataFrame({"entry": [3, 40, 70, 150], "max_bars": max_bars})
    n_sims = 40_000
    drawn = draw_entries(trades, dates, window=window, n_sims=n_sims, seed=12345)
    n_bars = len(dates)
    month_key = dates.year * 12 + dates.month
    for col, entry in enumerate(trades["entry"]):
        if window == "all":
            candidates = np.arange(0, n_bars - max_bars)
        elif window == "month":
            candidates = np.flatnonzero(month_key == month_key[entry])
            candidates = candidates[candidates + max_bars <= n_bars - 1]
        else:
            block = entry // window
            candidates = np.arange(block * window, min((block + 1) * window, n_bars - max_bars))
        counts = np.array([np.count_nonzero(drawn[:, col] == c) for c in candidates])
        assert counts.sum() == n_sims  # every draw is an admissible candidate
        assert counts.min() > 0
        assert chisquare(counts).pvalue > 1e-6


def _rebuilt_total_r(trades, high, low, close, drawn):
    """Total R of each simulated history, rebuilt from ``draw_entries`` output."""
    out = []
    for row in drawn:
        moved = trades.assign(entry=row)
        out.append(float(np.sum(simulate_trades(moved, high, low, close))))
    return np.array(out)


def test_trade_null_and_draw_entries_share_draws_only_without_entry_ties() -> None:
    # Pins the documented contract: both functions order draws by (entry, max_bars);
    # random_trade_null also breaks ties by side, stop and target, draw_entries does not.
    rng = np.random.default_rng(23)
    high, low, close = _gbm_ohlc(160, mu=0.0, sigma=0.02, spread=0.01, rng=rng)
    distinct = pd.DataFrame(
        {
            "entry": [40, 10, 90],
            "side": [1, -1, 1],
            "stop": [0.02, 0.03, 0.02],
            "target": [0.04, 0.05, 0.04],
            "max_bars": [8, 8, 12],
        }
    )
    null = random_trade_null(
        distinct, high, low, close, window="all", statistic="total_r", n_sims=40, seed=42
    )
    drawn = draw_entries(distinct, np.arange(len(close)), window="all", n_sims=40, seed=42)
    np.testing.assert_allclose(
        null.null_values, _rebuilt_total_r(distinct, high, low, close, drawn), rtol=0, atol=1e-12
    )

    # Same entry and max_bars, row order opposite to the side order.
    tied = pd.DataFrame(
        {
            "entry": [30, 30],
            "side": [1, -1],
            "stop": [0.02, 0.02],
            "target": [0.04, 0.04],
            "max_bars": [8, 8],
        }
    )
    first = random_trade_null(
        tied, high, low, close, window="all", statistic="total_r", n_sims=40, seed=42
    )
    swapped = random_trade_null(
        tied.iloc[::-1].reset_index(drop=True),
        high,
        low,
        close,
        window="all",
        statistic="total_r",
        n_sims=40,
        seed=42,
    )
    np.testing.assert_array_equal(first.null_values, swapped.null_values)
    drawn_tied = draw_entries(tied, np.arange(len(close)), window="all", n_sims=40, seed=42)
    rebuilt = _rebuilt_total_r(tied, high, low, close, drawn_tied)
    assert not np.allclose(first.null_values, rebuilt, rtol=0, atol=1e-12)
