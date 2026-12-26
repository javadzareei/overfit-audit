"""audit(), cscv(), reality_check(), spa() and stepm() refuse a disordered time index."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from overfit_audit import audit
from overfit_audit.bootstrap import reality_check, spa, stepm
from overfit_audit.pbo import cscv

pytestmark = pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")


def _returns() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.01, (500, 20))
    for t in range(1, 500):
        x[t] += 0.3 * x[t - 1]
    return pd.DataFrame(x, index=pd.date_range("2024-01-01", periods=500))


_ALL = [
    audit,
    lambda t, **kw: cscv(t),
    lambda t, **kw: reality_check(t, **kw),
    lambda t, **kw: spa(t, **kw),
    lambda t, **kw: stepm(t, **kw),
]


@pytest.mark.parametrize("run", _ALL)
def test_shuffled_rows_are_refused(run) -> None:
    table = _returns()
    shuffled = table.sample(frac=1, random_state=1)
    with pytest.raises(ValueError, match="time order"):
        run(shuffled, n_boot=40, seed=1)


@pytest.mark.parametrize("run", _ALL)
def test_repeated_dates_are_refused(run) -> None:
    doubled = pd.concat([_returns(), _returns()])
    with pytest.raises(ValueError, match="repeated dates"):
        run(doubled, n_boot=40, seed=1)


@pytest.mark.parametrize("run", _ALL)
def test_newest_first_is_refused(run) -> None:
    reversed_ = _returns().iloc[::-1]
    with pytest.raises(ValueError, match="time order"):
        run(reversed_, n_boot=40, seed=1)


@pytest.mark.parametrize("run", _ALL)
def test_message_says_how_to_fix(run) -> None:
    table = _returns()
    for bad, word in (
        (table.sample(frac=1, random_state=1), "sort_index"),
        (pd.concat([table, table]), "groupby"),
    ):
        with pytest.raises(ValueError, match=word):
            run(bad, n_boot=40, seed=1)


@pytest.mark.parametrize("run", _ALL)
def test_missing_date_is_refused(run) -> None:
    shuffled = _returns().sample(frac=1, random_state=2)
    idx = shuffled.index.to_series()
    idx.iloc[200] = pd.NaT
    shuffled.index = pd.DatetimeIndex(idx)
    with pytest.raises(ValueError, match="missing date"):
        run(shuffled, n_boot=40, seed=1)


@pytest.mark.parametrize("run", _ALL)
def test_repeated_dates_with_one_missing_are_refused(run) -> None:
    doubled = pd.concat([_returns(), _returns()])
    idx = doubled.index.to_series()
    idx.iloc[500] = pd.NaT
    doubled.index = pd.DatetimeIndex(idx)
    with pytest.raises(ValueError, match="missing date"):
        run(doubled, n_boot=40, seed=1)


def test_falling_period_index_is_refused() -> None:
    table = _returns()
    table.index = pd.period_range("2024-01", periods=500, freq="D").to_timestamp().to_period("D")
    with pytest.raises(ValueError, match="time order"):
        cscv(table.iloc[::-1])


def test_other_labels_and_arrays_stay_as_they_are() -> None:
    table = _returns()
    numbers = table.reset_index(drop=True)  # trade numbers, not dates
    audit(numbers, n_boot=40, seed=1)
    cscv(numbers.iloc[::-1])  # order of trade numbers says nothing about time
    audit(table.to_numpy(), n_boot=40, seed=1)
    audit(table, n_boot=40, seed=1)  # in order: accepted
