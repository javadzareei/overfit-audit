"""A table with trials in its rows runs through the tests, so they have to say something."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from overfit_audit import audit
from overfit_audit.bootstrap import reality_check, spa, stepm
from overfit_audit.cli import main

pytestmark = pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")

TESTS = [reality_check, spa, stepm]
ON_ITS_SIDE = "one row per period"


def _matches() -> np.ndarray:
    """636 matches by 12 variants that all lose to the benchmark and share most of their luck."""
    rng = np.random.default_rng(7)
    return -0.01 + rng.normal(0, 0.25, (636, 1)) + rng.normal(0, 0.05, (636, 12))


def test_the_warning_matters_because_the_answer_turns_around() -> None:
    table = _matches()
    assert spa(table, n_boot=200, seed=0).p_consistent > 0.9
    with pytest.warns(UserWarning, match=ON_ITS_SIDE):
        assert spa(table.T, n_boot=200, seed=0).p_consistent < 0.05


@pytest.mark.parametrize("test", [*TESTS, audit])
def test_each_test_warns_once_and_points_at_the_caller(test) -> None:
    options = {"values": "returns"} if test is audit else {}
    with pytest.warns(UserWarning, match="636 columns and only 12 rows") as caught:
        test(_matches().T, n_boot=50, seed=0, **options)
    found = [w for w in caught if ON_ITS_SIDE in str(w.message)]
    assert len(found) == 1
    assert found[0].filename == __file__


def test_audit_says_it_before_it_refuses_columns_that_look_like_prices() -> None:
    with (
        pytest.warns(UserWarning, match=ON_ITS_SIDE),
        pytest.raises(ValueError, match="look like account values"),
    ):
        audit(_matches().T, n_boot=50, seed=0)


@pytest.mark.parametrize("test", TESTS)
def test_dates_as_column_names_are_enough(test) -> None:
    days = pd.date_range("2024-01-01", periods=40)
    values = np.random.default_rng(1).normal(size=(35, 40))
    for columns in (days, days.to_period("D"), [day.date() for day in days]):
        with pytest.warns(UserWarning, match="column names of returns are dates"):
            test(pd.DataFrame(values, columns=columns), n_boot=50, seed=0)


@pytest.mark.parametrize("test", [*TESTS, audit])
@pytest.mark.parametrize("shape", [(636, 12), (30, 50), (60, 599), (12, 12), (40, 1)])
def test_ordinary_shapes_stay_quiet(test, shape: tuple[int, int]) -> None:
    table = np.random.default_rng(2).normal(size=shape)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=f".*{ON_ITS_SIDE}")
        test(table, n_boot=20, seed=0)


@pytest.mark.parametrize("test", [*TESTS, audit])
def test_one_column_named_by_a_date_stays_quiet(test) -> None:
    day = pd.to_datetime(["2024-01-01"])
    values = np.random.default_rng(3).normal(size=(636, 1))
    for columns in (day, day.to_period("D"), [day[0].date()]):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=f".*{ON_ITS_SIDE}")
            test(pd.DataFrame(values, columns=columns), n_boot=50, seed=0)


@pytest.mark.parametrize("shape", [(60, 600), (29, 30)])
def test_the_two_limits(shape: tuple[int, int]) -> None:
    with pytest.warns(UserWarning, match=ON_ITS_SIDE):
        spa(np.random.default_rng(2).normal(size=shape), n_boot=20, seed=0)


@pytest.mark.parametrize("test", [*TESTS, audit])
def test_a_benchmark_series_proves_that_rows_are_periods(test) -> None:
    rng = np.random.default_rng(3)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=f".*{ON_ITS_SIDE}")
        test(rng.normal(size=(20, 60)), benchmark=rng.normal(size=20), n_boot=20, seed=0)


def test_the_command_line_says_it_in_the_answer(tmp_path, capsys) -> None:
    path = tmp_path / "wide.csv"
    values = np.random.default_rng(4).normal(0, 0.01, size=(20, 40)).round(6)
    pd.DataFrame(values, columns=[f"m{i}" for i in range(40)]).to_csv(path, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert main(["audit", str(path), "--n-boot", "1000", "--pbo-blocks", "4"]) == 0
    assert "40 strategies and only 20 rows" in capsys.readouterr().out
