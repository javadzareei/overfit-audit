"""Deterministic checks for combinatorially symmetric cross-validation."""

import json
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from overfit_audit.pbo import (
    ConstantHalfError,
    _ConstantHalf,
    _custom_scores,
    _purged_sample,
    _sample_sharpe,
    cscv,
)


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
        ([0.01, 0.01 + 1e-15, 0.01, 0.01], "must vary"),
        ([0.01, 0.01 + 1e-15, 1, 2], "constant in a CSCV half-sample"),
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


def test_purge_trims_only_boundaries_between_halves() -> None:
    values = np.arange(32.0).reshape(16, 2)
    seen = []

    def capture(sample: np.ndarray) -> np.ndarray:
        seen.append(sample[:, 0].tolist())
        return _mean(sample)

    cscv(values, 4, capture, purge=1)
    assert seen[0] == list(range(0, 14, 2))
    assert seen[1] == [0, 2, 4, 18, 20]
    assert seen[6] == list(range(18, 32, 2))
    assert seen[7] == [10, 12, 26, 28, 30]
    assert cscv(values, 4).to_dict() == cscv(values, 4, purge=0).to_dict()
    np.testing.assert_allclose(
        cscv(values, 4, purge=1).is_perf, cscv(values, 4, _sharpe, purge=1).is_perf
    )


@pytest.mark.parametrize("purge", [-1, 1.5, True, 4])
def test_invalid_or_excessive_purge(purge: int) -> None:
    with pytest.raises(ValueError, match="purge"):
        cscv(np.arange(32).reshape(16, 2), 4, purge=purge)


@pytest.mark.parametrize("group", [[0, 1, 2], [0, 2, 4], [0, 1, 4], [1, 2, 5]])
@pytest.mark.parametrize("purge", [1, 2])
def test_purged_halves_keep_only_rows_clear_of_the_other_half(group: list[int], purge: int) -> None:
    blocks = np.arange(30).reshape(6, 5, 1)
    selected = set(group)
    for half in (selected, set(range(6)) - selected):
        # Compare each row with every original row in the opposite half.
        other = [row for row in range(30) if row // 5 not in half]
        expected = [row for row in range(30) if all(abs(row - j) > purge for j in other)]
        actual = _purged_sample(blocks, np.array(sorted(half)), purge)
        np.testing.assert_array_equal(actual[:, 0], expected)


def test_cscv_break_even_is_not_an_out_of_sample_loss() -> None:
    # The first trial always wins. Its six held-out pair sums are 1, 1, 0, 0, -1, -1.
    returns = np.array([[1, -3], [0, -2], [0, -2], [-1, -3]], dtype=float)
    result = cscv(returns, n_blocks=4, metric=_mean)
    assert result.prob_oos_loss == 2 / 6


def _late_starter(n_obs: int = 640) -> pd.DataFrame:
    frame = pd.DataFrame(
        np.random.default_rng(0).normal(0, 0.01, (n_obs, 5)), columns=list("abcde")
    )
    frame.loc[: n_obs // 2 + 9, "e"] = 0.0  # e starts to trade after half of the rows
    return frame


@pytest.mark.parametrize("purge", [0, 2])
def test_cscv_names_every_trial_that_is_constant_in_a_half(purge: int) -> None:
    frame = _late_starter()
    frame.loc[:400, "b"] = 0.0
    with pytest.raises(ConstantHalfError, match="constant in a CSCV half-sample") as caught:
        cscv(frame, n_blocks=16, purge=purge)
    assert caught.value.trials == ["b", "e"]
    assert "('b', 'e')" in str(caught.value)
    assert isinstance(caught.value, ValueError)


def test_cscv_names_unlabelled_trials_by_position() -> None:
    with pytest.raises(ConstantHalfError) as caught:
        cscv(_late_starter().to_numpy(), n_blocks=8)
    assert caught.value.trials == ["trial_4"]


def test_purged_scores_name_constant_trials_of_every_group() -> None:
    # Group 0 is constant for trial 0 only, group 1 for trial 1 only.
    values = np.random.default_rng(3).normal(0, 0.01, (4, 5, 3))
    values[0:2, :, 0] = 0.0
    values[2:4, :, 1] = 0.0
    groups = np.array([[0, 1], [2, 3]])
    with pytest.raises(_ConstantHalf) as caught:
        _custom_scores(_sample_sharpe, values, groups, purge=1)
    assert caught.value.positions.tolist() == [0, 1]
