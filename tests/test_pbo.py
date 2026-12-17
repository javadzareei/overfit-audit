"""Deterministic checks for combinatorially symmetric cross-validation."""

import json
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from overfit_audit.pbo import MAX_CSCV_BLOCKS, cscv


def _mean(sample: np.ndarray) -> np.ndarray:
    return sample.mean(axis=0)


def _sharpe(sample: np.ndarray) -> np.ndarray:
    return sample.mean(axis=0) / sample.std(axis=0, ddof=1)


def test_cscv_hand_checked_splits_drop_oldest_and_break_is_ties() -> None:
    returns = pd.DataFrame(
        [[100, 200, 300], [4, 4, 0], [2, 2, -2], [-2, 1, 3], [-4, -1, 1]],
        columns=["first", "second", "third"],
    )
    result = cscv(returns, n_blocks=4, metric=_mean)
    assert result.n_blocks == 4
    assert result.n_splits == 6
    assert result.rows_dropped == 1
    assert result.trial_names == ["first", "second", "third"]

    # IS choices are AB, AC, AD, BC, BD and CD in chronological block order.
    np.testing.assert_array_equal(result.is_best, [0, 1, 1, 1, 1, 2])
    np.testing.assert_array_equal(result.is_perf, [3, 2.5, 1.5, 1.5, 0.5, 2])
    np.testing.assert_array_equal(result.oos_perf, [-3, 0.5, 1.5, 1.5, 2.5, -1])
    np.testing.assert_allclose(result.logits, np.log([1 / 3, 3, 3, 3, 3, 1 / 3]))
    assert result.pbo == pytest.approx(1 / 3)
    assert result.prob_oos_loss == pytest.approx(1 / 3)
    assert result.degradation_slope == pytest.approx(-2)
    assert result.degradation_intercept == pytest.approx(4)

    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert data["is_best"] == [0, 1, 1, 1, 1, 2]
    assert data["trial_names"] == ["first", "second", "third"]
    assert data["pbo"] == result.pbo


def test_cscv_degradation_fit_with_large_finite_scores() -> None:
    returns = np.array([[4, 4, 0], [2, 2, -2], [-2, 1, 3], [-4, -1, 1]])

    def scaled_mean(sample: np.ndarray) -> np.ndarray:
        return (sample.mean(axis=0) / 4) * 1e308

    result = cscv(returns, n_blocks=4, metric=scaled_mean)
    assert result.degradation_slope == pytest.approx(-2)
    assert result.degradation_intercept == pytest.approx(1e308)


def test_cscv_oos_ties_use_average_rank() -> None:
    returns = np.array([[4, 3, 2], [3, 2, 1], [-1, -1, 2], [1, 1, 4]])
    result = cscv(returns, n_blocks=4, metric=_mean)
    assert result.is_best[0] == 0
    # IS winner's equal scores of zero are tied for ranks 1 and 2 out of sample.
    assert result.logits[0] == pytest.approx(np.log(1.5 / 2.5))


def test_cscv_all_metric_scores_tied() -> None:
    returns = np.arange(12).reshape(4, 3)
    result = cscv(returns, n_blocks=4, metric=lambda sample: np.full(sample.shape[1], 0.1))
    np.testing.assert_array_equal(result.is_best, np.zeros(6, dtype=int))
    np.testing.assert_array_equal(result.logits, np.zeros(6))
    assert result.pbo == 1
    assert result.degradation_slope == 0
    assert result.degradation_intercept == pytest.approx(0.1)


@pytest.mark.parametrize("returns", [pd.Series([1, 2, 3, 4]), np.arange(4).reshape(4, 1)])
def test_cscv_rejects_one_trial(returns: pd.Series | np.ndarray) -> None:
    with pytest.raises(ValueError, match="at least two trials"):
        cscv(returns, n_blocks=4)


def test_cscv_preserves_numeric_labels() -> None:
    frame = pd.DataFrame([[1, 4], [2, 3], [3, 2], [4, 1]], columns=[7, pd.Timestamp("2025-01-01")])
    result = cscv(frame, n_blocks=4)
    assert result.trial_names == [7, pd.Timestamp("2025-01-01")]
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert data["trial_names"] == [7, "2025-01-01 00:00:00"]


def test_cscv_pure_noise() -> None:
    pbos = [
        cscv(np.random.default_rng(seed).normal(size=(320, 50)), n_blocks=16).pbo
        for seed in range(10)
    ]
    assert 0.35 <= np.mean(pbos) <= 0.65


def test_cscv_one_strong_trial() -> None:
    returns = np.random.default_rng(440).normal(size=(320, 50))
    returns[:, 5] += 1
    result = cscv(returns)
    assert result.pbo < 0.05


def test_cscv_custom_sharpe_matches_builtin() -> None:
    returns = np.random.default_rng(17).normal(size=(129, 9))
    builtin = cscv(returns, n_blocks=8)
    custom = cscv(returns, n_blocks=8, metric=_sharpe)
    assert builtin.pbo == custom.pbo
    assert builtin.prob_oos_loss == custom.prob_oos_loss
    assert builtin.degradation_slope == pytest.approx(custom.degradation_slope)
    assert builtin.degradation_intercept == pytest.approx(custom.degradation_intercept)
    np.testing.assert_array_equal(builtin.is_best, custom.is_best)
    np.testing.assert_allclose(builtin.logits, custom.logits)
    np.testing.assert_allclose(builtin.is_perf, custom.is_perf)
    np.testing.assert_allclose(builtin.oos_perf, custom.oos_perf)


def test_cscv_sharpe_with_large_return_location() -> None:
    location = float(2**40)
    returns = location + np.random.default_rng(532).integers(-128, 129, size=(80, 4))

    def centered_sharpe(sample: np.ndarray) -> np.ndarray:
        return sample.mean(axis=0) / (sample - location).std(axis=0, ddof=1)

    builtin = cscv(returns, n_blocks=8)
    custom = cscv(returns, n_blocks=8, metric=centered_sharpe)
    np.testing.assert_array_equal(builtin.is_best, custom.is_best)
    np.testing.assert_allclose(builtin.is_perf, custom.is_perf, rtol=1e-12)
    np.testing.assert_allclose(builtin.oos_perf, custom.oos_perf, rtol=1e-12)


@pytest.mark.parametrize("n_blocks", [2, 5, 4.0])
def test_cscv_rejects_invalid_block_count(n_blocks: int | float) -> None:
    with pytest.raises(ValueError, match="n_blocks must be an even integer of at least 4"):
        cscv(np.arange(8), n_blocks=n_blocks)


def test_cscv_rejects_too_few_observations() -> None:
    with pytest.raises(ValueError, match="at least 4 periods"):
        cscv(np.arange(3), n_blocks=4)


@pytest.mark.parametrize(
    ("returns", "message"),
    [
        ([np.nan, 1, 2, 3, 4], "NaN or infinite"),
        ([1, 1, 1, 1], "must vary"),
        ([0, 1, 1, 1, 1], "must vary"),
        ([2**40, 2**40, 1, 2], "constant in a CSCV half-sample"),
    ],
)
def test_cscv_rejects_invalid_returns(returns: list[float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cscv(np.column_stack([returns, np.arange(len(returns))]), n_blocks=4)


@pytest.mark.parametrize(
    ("metric", "message"),
    [
        ("median", "must be 'sharpe' or a callable"),
        (lambda sample: np.ones(3), "one per trial"),
        (lambda sample: np.array([np.nan, 0]), "finite real scores"),
    ],
)
def test_cscv_rejects_invalid_metrics(
    metric: str | Callable[[np.ndarray], np.ndarray], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        cscv(np.arange(8).reshape(4, 2), n_blocks=4, metric=metric)


@pytest.mark.parametrize("n_blocks", [18, 30, 1000])
def test_cscv_rejects_too_many_blocks_before_allocating(
    n_blocks: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_allocation(*args: object, **kwargs: object) -> None:
        raise AssertionError("cscv allocated before rejecting n_blocks")

    returns = np.random.default_rng(0).normal(size=(2000, 3))
    monkeypatch.setattr(np, "empty", no_allocation)
    with pytest.raises(ValueError, match=f"n_blocks must be at most {MAX_CSCV_BLOCKS}"):
        cscv(returns, n_blocks=n_blocks)


def test_cscv_accepts_the_largest_supported_block_count() -> None:
    returns = np.random.default_rng(0).normal(size=(64, 3))
    result = cscv(returns, n_blocks=MAX_CSCV_BLOCKS)
    assert MAX_CSCV_BLOCKS == 16
    assert result.n_splits == 12870
