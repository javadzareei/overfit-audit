"""Checks against the real backtesting.py and vectorbt, when installed.

The weekly adapter workflow sets OVERFIT_AUDIT_REQUIRE_REAL_ADAPTERS=1, so a
missing library fails that job instead of skipping. Locally, and in the
ordinary test suite, each check skips when its library is absent.
"""

import importlib
import os

import numpy as np
import pandas as pd
import pytest

from overfit_audit.adapters import backtesting_py
from overfit_audit.adapters import vectorbt as vectorbt_adapter

try:
    from backtesting import Strategy
except ImportError:  # backtesting.py is only installed in its adapter job
    Strategy = object


def _require(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError:
        if os.environ.get("OVERFIT_AUDIT_REQUIRE_REAL_ADAPTERS") == "1":
            raise
        pytest.skip(f"{module_name} is not installed")


def _prices(periods=120):
    days = pd.date_range("2024-01-01", periods=periods, freq="D")
    steps = np.arange(periods, dtype=float)
    close = 100.0 + 8.0 * np.sin(steps / 4.0) + 0.05 * steps
    return days, close


class SmaCross(Strategy):
    """Module-level so backtesting.py can pickle it for its workers."""

    n1 = 2
    n2 = 5

    def init(self):
        from backtesting.test import SMA

        self.sma1 = self.I(SMA, self.data.Close, self.n1)
        self.sma2 = self.I(SMA, self.data.Close, self.n2)

    def next(self):
        from backtesting.lib import crossover

        if crossover(self.sma1, self.sma2):
            self.buy()
        elif crossover(self.sma2, self.sma1):
            self.position.close()


@pytest.mark.parametrize("method", ["grid", "sambo"])
def test_backtesting_py_optimize_heatmap(method):
    backtesting = _require("backtesting")
    if method == "sambo":
        _require("sambo")

    days, close = _prices()
    data = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": 1_000,
        },
        index=days,
    )
    backtest = backtesting.Backtest(data, SmaCross, cash=10_000, commission=0)
    extra = {"max_tries": 20, "random_state": 0} if method == "sambo" else {}
    _, heatmap = backtest.optimize(
        n1=[2, 3],
        n2=[5, 8],
        constraint=lambda params: params.n1 < params.n2,
        maximize="Equity Final [$]",
        method=method,
        return_heatmap=True,
        **extra,
    )

    params = backtesting_py.params_from_heatmap(heatmap)
    table = backtesting_py.returns_table(backtest, heatmap)

    assert params
    assert all(set(p) == {"n1", "n2"} and p["n1"] < p["n2"] for p in params)
    assert table.shape == (len(data) - 1, len(params))
    if method == "grid":
        assert {tuple(sorted(p.items())) for p in params} == {
            (("n1", 2), ("n2", 5)),
            (("n1", 2), ("n2", 8)),
            (("n1", 3), ("n2", 5)),
            (("n1", 3), ("n2", 8)),
        }
        assert set(table.columns) == {
            "n1=2|n2=5",
            "n1=2|n2=8",
            "n1=3|n2=5",
            "n1=3|n2=8",
        }
    assert np.isfinite(table.to_numpy()).all()
    assert (table.std() > 0).all()


def test_vectorbt_ma_run_combs():
    vbt = _require("vectorbt")

    days, close = _prices()
    price = pd.Series(close, index=days)
    fast, slow = vbt.MA.run_combs(
        price, window=[2, 3, 5, 8], r=2, short_names=["fast", "slow"]
    )
    portfolio = vbt.Portfolio.from_signals(
        price,
        fast.ma_crossed_above(slow),
        fast.ma_crossed_below(slow),
        freq="D",
    )

    table = vectorbt_adapter.returns_table(portfolio)

    assert table.shape == (len(price), 6)
    assert "fast_window=2|slow_window=3" in table.columns
    assert "fast_window=5|slow_window=8" in table.columns
    assert np.isfinite(table.to_numpy()).all()
    assert (table.std() > 0).all()
