"""Tests for overfit_audit.costs.

The Sharpe ratio's cost is checked against the root of a quadratic equation, which the
module does not use, and by computing the Sharpe ratio of the returns after that cost.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from overfit_audit import audit
from overfit_audit.costs import break_even_cost
from overfit_audit.sharpe import sharpe_ratio


def _quadratic_root(returns: np.ndarray, turnover: np.ndarray, target: float) -> float:
    """Smallest cost >= 0 with mean(net) = target * sd(net), from the squared equation."""
    a, b = returns.mean(), turnover.mean()
    (v, k), (_, w) = np.cov(returns, turnover)
    roots = np.roots([b * b - target**2 * w, -2 * (a * b - target**2 * k), a * a - target**2 * v])
    # Squaring adds a root where the mean after costs is negative.
    return min(float(c.real) for c in roots if abs(c.imag) < 1e-12 and 0 <= c.real <= a / b)


def test_hand_computed_case() -> None:
    # Mean return 0.01 with a mean turnover of 0.5: the mean is gone at 0.02 per unit traded.
    returns, turnover = [0.03, -0.01, 0.02, 0.0], [1.0, 0.0, 1.0, 0.0]
    result = break_even_cost(returns, turnover)
    assert result.mean_cost == pytest.approx(0.02, rel=1e-12)
    assert result.sharpe_cost == pytest.approx(0.02, rel=1e-12)
    assert (result.mean_turnover, result.n_obs) == (0.5, 4)
    assert result.mean_return == pytest.approx(0.01, rel=1e-12)
    assert result.sharpe == pytest.approx(np.mean(returns) / np.std(returns, ddof=1))
    # Half of the mean may go: half of the cost.
    mean_target = 0.005
    mean_result = break_even_cost(returns, turnover, target_mean=mean_target)
    assert mean_result.mean_cost == pytest.approx(0.01)
    assert mean_result.target_mean == mean_target

    # Net of 0.01 per unit the returns are 0.02, -0.01, 0.01, 0: mean 0.005, variance 0.0005 / 3.
    target = 0.005 / math.sqrt(0.0005 / 3)
    result = break_even_cost(returns, turnover, target_sharpe=target)
    assert result.sharpe_cost == pytest.approx(0.01, rel=1e-9)
    assert result.target_sharpe == target


@pytest.mark.parametrize("seed", range(20))
def test_sharpe_cost_matches_the_quadratic_equation(seed: int) -> None:
    rng = np.random.default_rng(seed)
    turnover = rng.exponential(0.5, 250) * (rng.random(250) < 0.4)
    # From strongly negative to strongly positive correlation between returns and turnover.
    returns = 0.002 + 0.01 * rng.standard_normal(250) + (seed - 10) / 500 * turnover
    returns += max(0.0, 0.001 - returns.mean())
    for share in (0.1, 0.5, 0.9, 0.999):
        target = share * sharpe_ratio(returns)
        result = break_even_cost(returns, turnover, target_sharpe=target)
        assert result.sharpe_cost == pytest.approx(
            _quadratic_root(returns, turnover, target), rel=1e-6
        )
        assert sharpe_ratio(returns - result.sharpe_cost * turnover) == pytest.approx(
            target, rel=1e-6
        )
        assert 0.0 < result.sharpe_cost < result.mean_cost


def test_a_cost_that_first_raises_the_sharpe_ratio() -> None:
    # The big returns come with the trades, so a small cost takes away more risk than return. At
    # 0.02 every period earns the same and the Sharpe ratio has no value; the search goes past it.
    turnover = np.tile([1.0, 0.0], 50)
    returns = 0.001 + 0.02 * turnover
    assert sharpe_ratio(returns - 0.01 * turnover) > sharpe_ratio(returns) > 0.5
    result = break_even_cost(returns, turnover, target_sharpe=0.5)
    assert 0.02 < result.sharpe_cost < result.mean_cost
    assert sharpe_ratio(returns - result.sharpe_cost * turnover) == pytest.approx(0.5, rel=1e-6)


def test_zero_turnover() -> None:
    returns = [0.03, -0.01, 0.02, 0.0]
    result = break_even_cost(returns, np.zeros(4), target_sharpe=0.1)
    assert (result.mean_cost, result.sharpe_cost) == (math.inf, math.inf)
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert (payload["mean_cost"], payload["sharpe_cost"]) == ("inf", "inf")
    assert payload["n_obs"] == 4
    lost = break_even_cost([-r for r in returns], np.zeros(4))
    assert (lost.mean_cost, lost.sharpe_cost) == (0.0, 0.0)


def test_targets_missed_before_costs() -> None:
    returns, turnover = np.array([0.03, -0.01, 0.02, 0.0]), np.ones(4)
    losing = break_even_cost(-returns, turnover)
    assert (losing.mean_cost, losing.sharpe_cost) == (0.0, 0.0)
    assert losing.mean_return < 0
    high = break_even_cost(returns, turnover, target_mean=0.02, target_sharpe=5.0)
    assert (high.mean_cost, high.sharpe_cost) == (0.0, 0.0)
    exact = break_even_cost(returns, turnover, target_sharpe=sharpe_ratio(returns))
    assert exact.sharpe_cost == 0.0
    just_below = np.nextafter(sharpe_ratio(returns), 0.0)
    assert 0.0 <= break_even_cost(returns, turnover, target_sharpe=just_below).sharpe_cost < 1e-12


def test_rescaling_the_returns_or_the_turnover() -> None:
    rng = np.random.default_rng(1)
    returns, turnover = rng.normal(0.002, 0.01, 100), rng.random(100)
    base = break_even_cost(returns, turnover, target_sharpe=0.05)
    percent = break_even_cost(100 * returns, turnover, target_sharpe=0.05)
    doubled = break_even_cost(returns, 2 * turnover, target_sharpe=0.05)
    assert percent.sharpe_cost == pytest.approx(100 * base.sharpe_cost, rel=1e-9)
    assert percent.mean_cost == pytest.approx(100 * base.mean_cost, rel=1e-9)
    assert doubled.sharpe_cost == pytest.approx(base.sharpe_cost / 2, rel=1e-9)
    assert doubled.mean_cost == pytest.approx(base.mean_cost / 2, rel=1e-9)


def test_pandas_series_are_aligned() -> None:
    rng = np.random.default_rng(2)
    index = pd.date_range("2024-01-01", periods=60)
    returns = pd.Series(rng.normal(0.002, 0.01, 60), index=index)
    turnover = pd.Series(rng.random(60), index=index)
    expected = break_even_cost(returns.to_numpy(), turnover.to_numpy(), target_sharpe=0.01)
    assert break_even_cost(returns, turnover.iloc[::-1], target_sharpe=0.01) == expected
    # A table with one column, such as data[["turnover"]], counts as its series.
    table = turnover.to_frame("turnover").iloc[::-1]
    assert break_even_cost(returns, table, target_sharpe=0.01) == expected
    assert break_even_cost(returns.to_frame(), table, target_sharpe=0.01) == expected
    with pytest.raises(ValueError, match=r"turnover index does not match .* have no turnover"):
        break_even_cost(returns, turnover.shift(1, freq="D"))
    with pytest.raises(ValueError, match="turnover and returns indexes must be unique"):
        break_even_cost(returns, turnover.rename(index={index[1]: index[0]}))


def test_invalid_input() -> None:
    returns, turnover = [0.03, -0.01, 0.02, 0.0], [1.0, 0.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="returns contains 1 NaN"):
        break_even_cost([0.03, math.nan, 0.02, 0.0], turnover)
    with pytest.raises(ValueError, match="turnover contains 1 NaN"):
        break_even_cost(returns, [1.0, math.nan, 1.0, 0.0])
    with pytest.raises(ValueError, match="same length"):
        break_even_cost(returns, turnover[1:])
    with pytest.raises(ValueError, match="must not be negative"):
        break_even_cost(returns, [1.0, -1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="at least 3"):
        break_even_cost(returns[:2], turnover[:2])
    with pytest.raises(ValueError, match="nearly constant"):
        break_even_cost([0.01] * 4, turnover)
    for bad in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError, match="target_sharpe"):
            break_even_cost(returns, turnover, target_sharpe=bad)
    with pytest.raises(ValueError, match="target_mean"):
        break_even_cost(returns, turnover, target_mean=math.nan)


def test_the_luck_hurdle_of_an_audit_as_target() -> None:
    rng = np.random.default_rng(3)
    trials = rng.normal(0.0, 0.01, (500, 5))
    trials[:, 2] += 0.004
    report = audit(trials, n_boot=1000)
    turnover = rng.random(500)
    result = break_even_cost(trials[:, 2], turnover, target_sharpe=report.dsr.sr0)
    assert report.selected == "trial_2"
    assert 0.0 < result.sharpe_cost < result.mean_cost
    assert sharpe_ratio(trials[:, 2] - result.sharpe_cost * turnover) == pytest.approx(
        report.dsr.sr0, rel=1e-6
    )
