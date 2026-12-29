"""Deterministic checks for the stationary-bootstrap data-snooping tests."""

from __future__ import annotations

import json
import math
import sys
import warnings
from collections.abc import Callable
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest
from arch.bootstrap import SPA, StepM
from arch.bootstrap import optimal_block_length as arch_optimal_block_length
from scipy.signal import lfilter

from overfit_audit import _resample
from overfit_audit import bootstrap as bootstrap_mod
from overfit_audit.bootstrap import (
    RealityCheckResult,
    SPAResult,
    StepMResult,
    optimal_block_length,
    reality_check,
    spa,
    stationary_bootstrap_indices,
    stepm,
)


def test_stationary_bootstrap_indices_is_the_shared_generator() -> None:
    assert stationary_bootstrap_indices is _resample.stationary_bootstrap_indices
    indices = stationary_bootstrap_indices(19, 5, 2.5, np.random.default_rng(42))
    assert indices.shape == (5, 19)
    np.testing.assert_array_equal(indices, stationary_bootstrap_indices(19, 5, 2.5, 42))


@pytest.mark.parametrize("coefficient", [-0.65, 0.0, 0.7])
def test_optimal_stationary_block_length_matches_arch(coefficient: float) -> None:
    innovations = np.random.default_rng(462).normal(size=1800)
    series = lfilter([1], [1, -coefficient], innovations)
    expected = arch_optimal_block_length(series)["stationary"].iloc[0]

    assert expected > 0
    assert optimal_block_length(pd.Series(series)) == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize(("size", "cap"), [(38, 13), (104, 31)])
def test_optimal_block_length_reaches_both_caps(size: int, cap: int) -> None:
    # Alternating signs give lag-k cross products (-1)**k * (size - k).
    # The uncapped estimates exceed 31 and 95 respectively. The smaller
    # bound switches from ceil(38 / 3) to ceil(3 * sqrt(104)).
    series = np.tile([-1.0, 1.0], size // 2)
    assert optimal_block_length(series) == cap


@pytest.mark.parametrize("series", [[1.0], [2.0] * 4, [0.0, np.nan], [0.0, np.inf]])
def test_optimal_stationary_block_length_rejects_invalid_series(series: list[float]) -> None:
    with pytest.raises(ValueError):
        optimal_block_length(np.array(series))


def test_reality_check_matches_the_recentered_maximum_by_construction() -> None:
    returns = np.array(
        [[0.1, 0.7], [0.4, -0.4], [-0.2, 0.1], [-0.3, -0.2], [0.5, 0.3], [0.6, -0.5], [0.13, 0.26]]
    )
    benchmark = np.array([0.07, -0.02, 0.03, 0.03, -0.07, 0.01, 0.06])
    differences = returns - benchmark[:, None]
    n_obs, n_boot, mean_block, seed = len(returns), 31, 2.5, 72
    draws = stationary_bootstrap_indices(n_obs, n_boot, mean_block, seed)
    means = differences.mean(axis=0)
    expected_statistic = np.sqrt(n_obs) * means.max()
    exceeds = 0
    for draw in draws:
        resampled_means = differences[draw].mean(axis=0)
        boot_statistic = np.sqrt(n_obs) * (resampled_means - means).max()
        exceeds += boot_statistic > expected_statistic

    result = reality_check(returns, benchmark, n_boot, mean_block, seed)

    assert 0 < exceeds < n_boot
    assert result.statistic == pytest.approx(expected_statistic)
    assert result.p_value == pytest.approx(exceeds / n_boot)
    assert result.trial_names == ["trial_0", "trial_1"]


@pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")
def test_bootstrap_ties_and_empirical_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exhaust all four resamples at block length one. Their means are -1, 0, 0, 1.
    indices = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    monkeypatch.setattr(bootstrap_mod, "_index_batches", lambda *_args: [indices])
    returns = np.array([[-1.0], [1.0]])
    rc = reality_check(returns, n_boot=4, mean_block=1.0)
    result = stepm(returns, alpha=0.25, n_boot=4, mean_block=1.0)

    # Both ties count. The third ordered statistic is zero even after scaling.
    assert rc.p_value == 3 / 4
    assert result.adjusted_p_values == [3 / 4]
    assert result.critical_values == [0.0]
    assert result.superior_trials == []


def test_spa_consistent_shift_only_below_hansen_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    # At T=100 the boundary is about -1.75, between the two negative statistics.
    returns = np.tile([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], (50, 1))
    observed = np.array([1.0, -1.5, -2.0])
    draws = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0], [0, 0, 0]])
    monkeypatch.setattr(bootstrap_mod, "_studentized", lambda *_args: (observed, draws, 1.0))

    result = spa(returns, n_boot=4, mean_block=1.0)

    # The first draw always beats 1. The second survives the consistent shift,
    # and the third only beats 1 when no negative statistics are shifted.
    assert result.p_lower == 1 / 4
    assert result.p_consistent == 2 / 4
    assert result.p_upper == 3 / 4


def test_spa_studentizes_the_single_trial_at_block_length_one() -> None:
    returns = pd.Series([-1.2, 0.3, 1.1, -0.4, 0.8, -0.7, 1.6], name="series")
    result = spa(returns, benchmark=0.1, n_boot=79, mean_block=1.0, seed=10)
    expected = np.sqrt(len(returns)) * (returns.mean() - 0.1) / returns.std(ddof=0)

    assert result.statistic == pytest.approx(expected)
    assert result.p_lower == result.p_consistent == result.p_upper
    assert result.trial_names == ["trial_0"]


@pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")
def test_strong_edge_has_small_p_values_and_is_discovered() -> None:
    returns = np.random.default_rng(403).normal(-0.15, 1.0, size=(320, 5))
    returns[:, 2] += 0.95
    frame = pd.DataFrame(returns, columns=["first", "second", "edge", "fourth", "fifth"])
    options = {"n_boot": 499, "mean_block": 4, "seed": 61}

    white = reality_check(frame, **options)
    hansen = spa(frame, **options)
    romano_wolf = stepm(frame, **options)

    assert 0 <= white.p_value < 0.01
    assert 0 <= hansen.p_lower <= hansen.p_consistent <= hansen.p_upper < 0.01
    assert romano_wolf.superior_trials == ["edge"]
    assert 0 <= romano_wolf.adjusted_p_values[2] < 0.01


@pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")
def test_null_p_values_are_large_on_average_over_seeds() -> None:
    p_values = []
    for seed in range(12):
        returns = np.random.default_rng(seed).normal(size=(128, 5))
        white = reality_check(returns, n_boot=399, mean_block=4, seed=100 + seed)
        hansen = spa(returns, n_boot=399, mean_block=4, seed=100 + seed)
        romano_wolf = stepm(returns, n_boot=399, mean_block=4, seed=100 + seed)
        p_values.append(
            [
                white.p_value,
                hansen.p_lower,
                hansen.p_consistent,
                hansen.p_upper,
                min(romano_wolf.adjusted_p_values),
            ]
        )

    assert np.all(np.mean(p_values, axis=0) > 0.1)


def _matched_variance_trials(means: list[float]) -> np.ndarray:
    innovations = np.random.default_rng(31).normal(size=512)
    series = lfilter([1], [1, -0.15], innovations)
    centered = series - series.mean()
    # Circular shifts preserve the long-run variance while giving distinct trial histories.
    shifts = [np.roll(centered, shift) for shift in (0, 53, 139, 271, 365)]
    return np.column_stack(shifts) + means


def test_spa_p_values_match_arch_on_moderate_signals() -> None:
    differences = _matched_variance_trials([0.077, 0.036, -0.2, 0.01, -0.025])
    benchmark = np.linspace(-0.03, 0.05, len(differences))
    returns = differences + benchmark[:, None]
    n_boot, mean_block, seed = 5000, 4, 123
    reference = SPA(-benchmark, -returns, reps=n_boot, block_size=mean_block, seed=seed)
    reference.compute()

    result = spa(returns, benchmark, n_boot, mean_block, seed)

    assert 0.1 < result.p_lower < result.p_consistent < result.p_upper < 0.5
    assert result.p_lower == pytest.approx(reference.pvalues["lower"], abs=0.03)
    assert result.p_consistent == pytest.approx(reference.pvalues["consistent"], abs=0.03)
    assert result.p_upper == pytest.approx(reference.pvalues["upper"], abs=0.03)


@pytest.mark.slow
def test_stepm_agrees_with_arch_on_stepwise_discoveries() -> None:
    returns = pd.DataFrame(
        _matched_variance_trials([0.15, 0.16, 0.097, 0.14, -0.01]),
        columns=["second", "first", "fourth", "third", "ordinary"],
    )
    alpha, n_boot, mean_block, seed = 0.1, 5000, 4, 123
    reference = StepM(
        np.zeros(len(returns)), -returns, size=alpha, reps=n_boot, block_size=mean_block, seed=seed
    )
    reference.compute()

    result = stepm(returns, alpha=alpha, n_boot=n_boot, mean_block=mean_block, seed=seed)

    assert set(result.superior_trials) == set(reference.superior_models)
    assert set(result.superior_trials[:3]) == {"first", "second", "third"}
    assert result.superior_trials[3:] == ["fourth"]
    first_critical, second_critical, stopping_critical = result.critical_values
    assert first_critical > second_critical > stopping_critical
    assert first_critical > result.statistics[2] > second_critical
    assert stopping_critical > result.statistics[4]

    # The reference StepM exposes discoveries. Its SPA tests supply the
    # p-values for the active trial sets at each step.
    active_sets = [[True] * 5, [False, False, True, False, True], [False] * 4 + [True]]
    for strongest_trial, active in zip([1, 2, 4], active_sets, strict=True):
        reference.spa.subset(np.array(active))
        reference.spa.compute()
        assert result.adjusted_p_values[strongest_trial] == pytest.approx(
            reference.spa.pvalues["consistent"], abs=0.03
        )


@pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")
def test_stepm_critical_values_follow_step_order(monkeypatch: pytest.MonkeyPatch) -> None:
    returns = pd.DataFrame(
        [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]],
        columns=["first", "second", "third"],
    )
    observed = np.array([6.0, 4.0, 1.0])
    draws = np.tile([5.0, 3.0, 2.0], (4, 1))
    monkeypatch.setattr(bootstrap_mod, "_studentized", lambda *_args: (observed, draws, 1.0))

    result = stepm(returns, alpha=0.25, n_boot=4, mean_block=1.0)

    assert result.superior_trials == ["first", "second"]
    assert result.critical_values == [5.0, 3.0, 2.0]
    assert result.statistics == [6.0, 4.0, 1.0]


BootstrapTest = Callable[..., RealityCheckResult | SPAResult | StepMResult]


@pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")
@pytest.mark.parametrize("test", [reality_check, spa, stepm])
def test_bootstrap_benchmark_labels_defaults_and_reproducibility(test: BootstrapTest) -> None:
    rng = np.random.default_rng(143)
    differences = rng.normal(size=(80, 2))
    benchmark = pd.Series(rng.normal(size=80))
    returns = pd.DataFrame(differences + benchmark.to_numpy()[:, None], columns=[10, "trial"])
    expected_block = max(1.0, np.mean([optimal_block_length(col) for col in differences.T]))

    result = test(returns, benchmark=benchmark, n_boot=52, seed=np.random.default_rng(17))
    rerun = test(returns, benchmark=benchmark, n_boot=52, seed=17)

    assert result == rerun
    assert result.n_boot == 52
    assert result.mean_block == pytest.approx(expected_block)
    assert result.trial_names == [10, "trial"]
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["trial_names"] == [10, "trial"]
    with pytest.raises(FrozenInstanceError):
        result.n_boot = 3


@pytest.mark.parametrize("test", [reality_check, spa, stepm])
def test_bootstrap_rejects_invalid_input(test: BootstrapTest) -> None:
    valid = np.array([0.1, -0.2, 0.3])
    with pytest.raises(ValueError, match="constant"):
        test(np.ones(3))
    with pytest.raises(ValueError, match="NaN|infinite"):
        test(np.array([0.1, np.nan, 0.3]))
    with pytest.raises(ValueError, match="periods|observations"):
        test(np.array([0.1]))
    with pytest.raises(ValueError, match="benchmark"):
        test(valid, benchmark=np.zeros(2))
    with pytest.raises(ValueError, match="benchmark"):
        test(valid, benchmark=np.inf)
    with pytest.raises(ValueError, match="n_boot"):
        test(valid, n_boot=0)
    with pytest.raises(ValueError, match="mean_block"):
        test(valid, mean_block=0.5)


@pytest.mark.parametrize("alpha", [0, 1, np.nan])
def test_stepm_rejects_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        stepm(np.array([0.1, -0.2, 0.3]), alpha=alpha)


@pytest.mark.parametrize("test", [reality_check, spa, stepm])
def test_constant_differential_among_real_trials_is_refused(test: BootstrapTest) -> None:
    # A never-trading variant (all zeros) against a cash benchmark has a constant
    # differential. Some implementations only warn and then return p-values near 0
    # for the whole family; this library refuses the input instead.
    rng = np.random.default_rng(42)
    losing = rng.normal(-0.001, 0.01, size=(500, 2))
    with_cash = np.column_stack([losing, np.zeros(500)])
    with pytest.raises(ValueError, match="never trades"):
        test(with_cash)
    bench = rng.normal(0.0, 0.01, size=500)
    with_copy = np.column_stack([losing, bench])
    with pytest.raises(ValueError, match="identical to the benchmark"):
        test(with_copy, benchmark=bench)


def test_stepm_warns_when_bootstrap_count_is_low() -> None:
    data = np.random.default_rng(42).normal(size=(60, 2))

    with pytest.warns(UserWarning, match="n_boot") as caught:
        lineno = sys._getframe().f_lineno + 1
        result = stepm(data, n_boot=100, mean_block=4, seed=42)

    assert result.n_boot == 100
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert caught[0].lineno == lineno


def test_stepm_does_not_warn_at_bootstrap_count_threshold() -> None:
    data = np.random.default_rng(42).normal(size=(60, 2))

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r".*n_boot.*", category=UserWarning)
        result = stepm(data, n_boot=1000, mean_block=4, seed=42)

    assert result.n_boot == 1000


@pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")
@pytest.mark.parametrize("test", [reality_check, spa, stepm])
def test_pandas_benchmark_is_aligned_by_index(test: BootstrapTest) -> None:
    rng = np.random.default_rng(147)
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    benchmark = pd.Series(rng.normal(size=60), index=dates)
    returns = pd.DataFrame(rng.normal(size=(60, 2)), index=dates, columns=["a", "b"])

    in_order = test(returns, benchmark=benchmark, n_boot=40, seed=5)
    shuffled_benchmark = benchmark.sample(frac=1.0, random_state=3)
    shuffled = test(returns, benchmark=shuffled_benchmark, n_boot=40, seed=5)
    assert shuffled == in_order
    table = shuffled_benchmark.to_frame("benchmark")
    assert test(returns, benchmark=table, n_boot=40, seed=5) == in_order

    for shifted in (benchmark.shift(1, freq="D"), benchmark.to_frame().shift(1, freq="D")):
        with pytest.raises(ValueError, match="benchmark index does not match"):
            test(returns, benchmark=shifted, n_boot=40, seed=5)
    # Without an index on both sides, values are matched by position.
    positional = test(returns.to_numpy(), benchmark=benchmark.to_numpy(), n_boot=40, seed=5)
    assert positional.mean_block == in_order.mean_block


def test_spa_long_run_variance_equals_hansens_non_circular_form() -> None:
    rng = np.random.default_rng(151)
    noise = rng.normal(size=120)
    differential = 0.4 + lfilter([1], [1, -0.5], noise)
    mean_block = 4.0
    n_obs = differential.size
    centered = differential - differential.mean()
    gammas = np.array([centered[: n_obs - h] @ centered[h:] / n_obs for h in range(n_obs)])
    lags = np.arange(1, n_obs)
    q = 1.0 - 1.0 / mean_block
    weights = (1.0 - lags / n_obs) * q**lags + (lags / n_obs) * q ** (n_obs - lags)
    variance = gammas[0] + 2.0 * np.sum(weights * gammas[1:])

    result = spa(differential, n_boot=20, mean_block=mean_block, seed=0)
    expected = np.sqrt(n_obs) * differential.mean() / np.sqrt(variance)
    assert result.statistic == pytest.approx(expected)


def _draws_studentized_again(x: np.ndarray, n_boot: int, mean_block: float, seed: int) -> tuple:
    """Repeat the resampling with the formulas written out, one lag and one draw at a time."""
    n_obs = len(x)

    def deviation(sample: np.ndarray) -> np.ndarray:
        centered = sample - sample.mean(axis=0)
        total = np.mean(centered**2, axis=0)
        for h in range(1, n_obs):
            weight = (1 - h / n_obs) * (1 - 1 / mean_block) ** h
            total = total + 2 * weight * np.mean(centered * np.roll(centered, -h, axis=0), axis=0)
        return np.sqrt(total)

    statistics = math.sqrt(n_obs) * x.mean(axis=0) / deviation(x)
    draws = [
        (math.sqrt(n_obs) * (x[rows].mean(axis=0) - x.mean(axis=0)), deviation(x[rows]))
        for rows in stationary_bootstrap_indices(n_obs, n_boot, mean_block, seed)
    ]
    return statistics, deviation(x), draws


@pytest.mark.parametrize("n_obs", [24, 25])
@pytest.mark.parametrize("mean_block", [1.0, 3.5])
def test_studentize_resample_matches_the_written_out_formulas(
    n_obs: int, mean_block: float
) -> None:
    x = np.random.default_rng(2).normal(size=(n_obs, 4)) * [1.0, 1e-3, 50.0, 1.0]
    x[:, 3] -= 2.0  # poor enough to keep its mean in the consistent version
    options = {"n_boot": 60, "mean_block": mean_block, "seed": 5}
    result = spa(x, studentize="resample", **options)
    statistics, _, draws = _draws_studentized_again(x, 60, mean_block, 5)
    statistic = max(0.0, statistics.max())
    assert result.statistic == pytest.approx(statistic)

    shift = np.sqrt(n_obs) * x.mean(axis=0)
    poor = statistics < -math.sqrt(2 * math.log(math.log(n_obs)))
    assert poor[3]
    for kept, p_value in (
        (np.minimum(shift, 0.0), result.p_lower),
        (np.where(poor, shift, 0.0), result.p_consistent),
        (np.zeros(4), result.p_upper),
    ):
        maxima = [max(0.0, ((mean + kept) / again).max()) for mean, again in draws]
        assert p_value == np.mean(np.array(maxima) >= statistic)

    with pytest.warns(UserWarning, match="n_boot"):
        found = stepm(x, studentize="resample", **options)
    best = int(np.argmax(statistics))
    maxima = [(mean / again).max() for mean, again in draws]
    assert found.adjusted_p_values[best] == np.mean(np.array(maxima) >= statistics[best])


def test_studentize_resample_holds_the_level_in_short_wide_searches() -> None:
    def rejections(studentize: str) -> int:
        return sum(
            spa(
                np.random.default_rng([4, sample]).normal(size=(30, 50)),
                n_boot=200,
                seed=sample,
                studentize=studentize,  # type: ignore[arg-type]
            ).p_consistent
            < 0.05
            for sample in range(120)
        )

    assert rejections("sample") >= 18  # 22 % in docs/false-alarms.md, 5 % would be 6
    assert rejections("resample") <= 12


def test_studentize_resample_keeps_finding_an_edge_and_the_same_statistics() -> None:
    x = np.random.default_rng(1).normal(size=(250, 20))
    x[:, 7] += 0.4
    first, again = (spa(x, seed=3, studentize=kind) for kind in ("sample", "resample"))
    assert again.statistic == first.statistic
    assert again.p_consistent < 0.01
    found = stepm(x, seed=3, studentize="resample")
    assert found.superior_trials == ["trial_7"]
    assert found.statistics == stepm(x, seed=3).statistics


def test_studentize_resample_with_a_trial_that_hardly_ever_trades() -> None:
    x = np.random.default_rng(6).normal(size=(40, 3))
    x[:, 2] = 0.0
    x[11, 2] = 1.0  # about a third of the resamples miss this period
    result = spa(x, n_boot=300, seed=0, studentize="resample")
    assert all(0.0 <= p <= 1.0 for p in (result.p_lower, result.p_consistent, result.p_upper))
    assert np.all(np.isfinite(stepm(x, n_boot=1000, seed=0, studentize="resample").critical_values))


def test_studentize_resample_keeps_an_edge_beside_a_trial_that_hardly_ever_trades() -> None:
    x = np.random.default_rng(0).normal(size=(250, 5))
    x[:, 0] += 0.4
    x[:, 4] = 0.0
    x[30, 4] = -1.0  # a single losing trade
    assert spa(x, seed=1, studentize="resample").p_consistent < 0.01
    assert stepm(x, seed=1, studentize="resample").superior_trials == ["trial_0"]


@pytest.mark.parametrize("test", [spa, stepm])
def test_studentize_rejects_other_names(test: BootstrapTest) -> None:
    with pytest.raises(ValueError, match="studentize must be"):
        test(np.random.default_rng(0).normal(size=(30, 2)), studentize="both")


@pytest.mark.parametrize("method", [reality_check, spa, stepm])
def test_default_bootstrap_count(method: Callable) -> None:
    returns = np.random.default_rng(42).normal(size=(30, 2))
    assert method(returns, mean_block=3, seed=7).n_boot == 2000


@pytest.mark.parametrize("shape", [(700, 1000), (50, 4)])
def test_resamples_are_the_same_in_any_batch_size(shape: tuple[int, int]) -> None:
    centered = np.random.default_rng(0).normal(size=shape)
    rng, reference = np.random.default_rng(1), np.random.default_rng(1)
    parts = list(bootstrap_mod._resamples(centered, 7, 5.0, rng))
    indices = _resample.stationary_bootstrap_indices(shape[0], 7, 5.0, reference)
    np.testing.assert_array_equal(np.concatenate([table for _, table in parts]), centered[indices])
    assert [i for rows, _ in parts for i in range(rows.start, rows.stop)] == list(range(7))
    np.testing.assert_array_equal(rng.random(5), reference.random(5))
