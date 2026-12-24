"""Tests for overfit_audit.concentration.

The counts are checked against a second calculation that takes the best return away one
at a time, and the normal scores against the average of simulated normal samples.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from overfit_audit import audit
from overfit_audit.concentration import (
    ProfitConcentration,
    _normal_returns,
    profit_concentration,
)


def _count_by_removal(returns: np.ndarray) -> int:
    """Take away the best return until the rest no longer makes a profit."""
    left, taken = list(returns), 0
    while sum(left) > 1e-13:
        left.remove(max(left))
        taken += 1
    return taken


def test_hand_computed_case() -> None:
    # The sum is 0.05. Without 0.04 it is 0.01, and without 0.03 as well it is -0.02.
    result = profit_concentration([0.01, 0.04, -0.02, 0.03, -0.01], n_best=1)
    assert result.total == pytest.approx(0.05)
    assert result.total_without_best == pytest.approx(0.01)
    assert result.best_share == pytest.approx(0.8)
    assert (result.n_obs, result.n_active, result.n_best, result.periods_to_zero) == (5, 5, 1, 2)
    # Together the best two earn more than the whole profit.
    assert profit_concentration([0.01, 0.04, -0.02, 0.03, -0.01], n_best=2).best_share == (
        pytest.approx(1.4)
    )


@pytest.mark.parametrize("seed", range(30))
def test_counts_match_taking_the_best_away_one_by_one(seed: int) -> None:
    rng = np.random.default_rng(seed)
    returns = 0.01 * rng.standard_t(3, 60 + 10 * seed)
    returns += 0.0005 * (1 + seed % 4) - returns.mean()
    result = profit_concentration(returns)
    assert result.periods_to_zero == _count_by_removal(returns)
    normal = _normal_returns(returns, returns.size)
    assert result.normal_periods_to_zero == _count_by_removal(normal)

    best = np.sort(returns)[-result.n_best :]
    assert result.best_share == pytest.approx(best.sum() / returns.sum(), rel=1e-9)
    assert result.total_without_best == pytest.approx(returns.sum() - best.sum(), abs=1e-12)


def test_default_is_one_percent_rounded_up() -> None:
    for n_obs, expected in ((3, 1), (100, 1), (101, 2), (252, 3), (1000, 10)):
        assert profit_concentration(np.full(n_obs, 0.001)).n_best == expected


def test_normal_scores() -> None:
    returns = np.random.default_rng(5).exponential(0.01, 200) - 0.008
    scores = _normal_returns(returns, 200)
    assert scores.mean() == pytest.approx(returns.mean(), rel=1e-9)
    assert scores.std(ddof=1) == pytest.approx(returns.std(ddof=1), rel=1e-9)
    assert np.all(np.diff(scores) < 0)
    # The average of the sorted values of real normal samples, scaled in the same way.
    sample = np.random.default_rng(0).standard_normal((20_000, 200))
    sample -= sample.mean(axis=1, keepdims=True)
    sample /= sample.std(axis=1, ddof=1, keepdims=True)
    average = np.sort(sample, axis=1)[:, ::-1].mean(axis=0)
    standard = (scores - returns.mean()) / returns.std(ddof=1)
    np.testing.assert_allclose(standard, average, atol=0.02)


def test_periods_without_a_position_do_not_look_like_concentration() -> None:
    # Normal returns on every tenth day, with a yearly Sharpe ratio of 1 over all 1000 days.
    rng = np.random.default_rng(6)
    counts = []
    for _ in range(200):
        active = rng.standard_normal(100)
        active = (active - active.mean()) / active.std(ddof=1) + 0.2
        result = profit_concentration(rng.permutation(np.concatenate([active, np.zeros(900)])))
        assert (result.n_active, result.normal_periods_to_zero) == (100, 11)
        counts.append(result.periods_to_zero)
    assert np.median(counts) == pytest.approx(11, abs=1)

    # More periods without a position change neither count, and the shares follow n_best.
    short = profit_concentration(active, n_best=5)
    long = profit_concentration(np.concatenate([active, np.zeros(900)]), n_best=5)
    assert (long.periods_to_zero, long.normal_periods_to_zero) == (
        short.periods_to_zero,
        short.normal_periods_to_zero,
    )
    assert long.normal_best_share == pytest.approx(short.normal_best_share)
    # The best 200 periods hold all winners, zeros and no loser.
    most = profit_concentration(np.concatenate([active, np.zeros(900)]), n_best=200)
    assert most.best_share == pytest.approx(active[active > 0].sum() / active.sum())


def test_very_few_active_periods() -> None:
    one = profit_concentration([0.0, 0.0, 0.02, 0.0])
    assert (one.n_active, one.periods_to_zero, one.normal_periods_to_zero) == (1, 1, 1)
    assert one.best_share == one.normal_best_share == pytest.approx(1.0)
    two = profit_concentration([0.0, -0.01, 0.0, 0.02])
    assert (two.n_active, two.periods_to_zero, two.normal_periods_to_zero) == (2, 1, 1)
    assert two.best_share == two.normal_best_share == pytest.approx(2.0)


def test_normal_returns_are_close_to_the_comparison_and_fat_tails_are_below_it() -> None:
    rng = np.random.default_rng(1)

    def median_count(sample: np.ndarray) -> float:
        # The same mean and standard deviation for every row: only the shape differs.
        sample = sample - sample.mean(axis=1, keepdims=True)
        sample = sample / sample.std(axis=1, ddof=1, keepdims=True) + 1 / 252**0.5
        results = [profit_concentration(row) for row in sample]
        assert {result.normal_periods_to_zero for result in results} == {27}
        return float(np.median([result.periods_to_zero for result in results]))

    assert median_count(rng.standard_normal((300, 1000))) == pytest.approx(27, abs=1)
    assert median_count(rng.standard_t(3, (300, 1000))) < 22


def test_no_profit_has_no_concentration() -> None:
    for returns in ([0.01, -0.02, 0.005], [0.01, -0.01, 0.0], [0.0, 0.0, 0.0], [0.1, 0.2, -0.3]):
        result = profit_concentration(returns)
        shares = (result.best_share, result.normal_best_share)
        assert shares + (result.periods_to_zero, result.normal_periods_to_zero) == (None,) * 4
        assert result.total_without_best <= result.total
        assert result.n_obs == len(returns)
        assert result.n_active == np.count_nonzero(returns)
        assert result.n_best == 1  # One percent of these short samples, rounded up.
    # Next to nothing is still a profit, and one period is enough to lose it.
    tiny = profit_concentration([0.01, -0.01, 1e-9])
    assert tiny.periods_to_zero == 1
    assert tiny.best_share is not None and tiny.best_share > 1e6


def test_equal_returns_need_every_period() -> None:
    result = profit_concentration([0.1] * 10, n_best=3)
    assert (result.periods_to_zero, result.normal_periods_to_zero) == (10, 10)
    assert result.best_share == pytest.approx(0.3)
    assert result.normal_best_share == pytest.approx(0.3)
    # Rounding does not add a period: 0.3 already is the sum of 0.3, 0.1 and -0.1.
    assert profit_concentration([0.3, 0.1, -0.1]).periods_to_zero == 1


def test_order_and_units_do_not_matter() -> None:
    returns = np.random.default_rng(2).normal(0.001, 0.01, 500)
    result = profit_concentration(returns)
    assert profit_concentration(pd.Series(returns[::-1])) == result
    percent = profit_concentration(100 * returns)
    assert percent.periods_to_zero == result.periods_to_zero
    assert percent.normal_periods_to_zero == result.normal_periods_to_zero
    assert percent.best_share == pytest.approx(result.best_share, rel=1e-9)


def test_invalid_input() -> None:
    returns = [0.01, 0.02, -0.01, 0.0]
    for bad in (0, 4, -1, 1.0, True, "1"):
        with pytest.raises(ValueError, match="n_best must be an integer from 1 to 3"):
            profit_concentration(returns, n_best=bad)
    with pytest.raises(ValueError, match="at least 3"):
        profit_concentration(returns[:2])
    with pytest.raises(ValueError, match="1 NaN"):
        profit_concentration([0.01, np.nan, 0.02])


def test_audit_shows_the_selected_trial() -> None:
    rng = np.random.default_rng(3)
    trials = pd.DataFrame(rng.normal(0.0, 0.01, (200, 3)), columns=["a", "b", "c"])
    trials["b"] = rng.normal(-0.0005, 0.0001, 200)
    trials.loc[[5, 50], "b"] = [0.4, 0.3]  # two lucky days pay for all the others
    report = audit(trials, selected="b", n_boot=1000)
    expected = profit_concentration(trials["b"])
    assert report.profit_concentration == expected
    assert (expected.periods_to_zero, expected.n_best) == (2, 2)
    assert "| Best periods holding the whole profit | 2 of 200 |" in report.to_markdown()
    note = next(note for note in report.notes if note.startswith("Take away"))
    assert "the best 2 of 200 periods and the selected trial has no profit left" in note
    assert note.endswith(f"standard deviation it takes {expected.normal_periods_to_zero}.")
    assert "active periods" not in note

    trials.loc[3::4, "b"] = 0.0
    note = next(n for n in audit(trials, selected="b", n_boot=1000).notes if n.startswith("Take"))
    assert "standard deviation on the 150 active periods it takes" in note
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert ProfitConcentration(**payload["profit_concentration"]) == expected


def test_audit_of_a_losing_trial() -> None:
    trials = np.random.default_rng(4).normal(-0.002, 0.01, (200, 2))
    report = audit(trials, n_boot=1000)
    assert "| none | The returns do not add up to a profit |" in report.to_markdown()
    assert not any(note.startswith("Take away") for note in report.notes)
    assert report.to_dict()["profit_concentration"]["periods_to_zero"] is None
