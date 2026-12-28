"""``score_differences``: per-observation losses into the bootstrap table."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from overfit_audit.bootstrap import score_differences

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "probabilistic_forecasts.py"


def test_without_groups_equals_benchmark_minus_losses_by_hand() -> None:
    losses = np.array([[0.5, 0.9], [0.7, 0.1], [0.2, 0.4]])
    benchmark = np.array([1.0, 0.8, 0.6])
    result = score_differences(losses, benchmark=benchmark)
    np.testing.assert_allclose(result, benchmark[:, None] - losses)


def test_dataframe_keeps_variant_names_and_index() -> None:
    losses = pd.DataFrame({"elo-a": [0.5, 0.7], "elo-b": [0.9, 0.1]}, index=["match-1", "match-2"])
    benchmark = pd.Series([1.0, 0.8], index=losses.index)
    result = score_differences(losses, benchmark=benchmark)
    assert list(result.columns) == ["elo-a", "elo-b"]
    assert list(result.index) == ["match-1", "match-2"]
    assert result.loc["match-1", "elo-a"] == pytest.approx(0.5)
    assert result.loc["match-2", "elo-b"] == pytest.approx(0.7)


def test_text_groups_keep_first_appearance_order_not_sorted() -> None:
    # "Matchday 10" sorts right after "Matchday 1" as text; time order is
    # the order the groups first appear in.
    labels = [f"Matchday {day}" for day in range(1, 13) for _ in range(2)]
    losses = pd.DataFrame({"elo": np.arange(24, dtype=float)})
    result = score_differences(
        losses, benchmark=np.zeros(24), groups=pd.Series(labels, name="matchday")
    )
    assert list(result.index) == [f"Matchday {day}" for day in range(1, 13)]
    assert result.index.name == "matchday"
    # Group 1 holds losses 0 and 1, group 12 holds 22 and 23.
    assert result.iloc[0, 0] == pytest.approx(-0.5)
    assert result.iloc[-1, 0] == pytest.approx(-22.5)


def test_groups_of_different_sizes_average_within_each_group() -> None:
    losses = np.array([[0.0], [1.0], [2.0], [4.0], [8.0]])
    result = score_differences(losses, benchmark=np.full(5, 10.0), groups=["a", "a", "a", "b", "b"])
    np.testing.assert_allclose(result, [[9.0], [4.0]])


def test_a_group_that_comes_back_is_refused() -> None:
    with pytest.raises(ValueError, match="group 'Matchday 1' returns"):
        score_differences(
            [[0.1], [0.2], [0.3]],
            benchmark=[1.0, 1.0, 1.0],
            groups=["Matchday 1", "Matchday 2", "Matchday 1"],
        )


def test_pandas_index_must_match_exactly() -> None:
    losses = pd.DataFrame({"elo": [0.5, 0.7]}, index=["match-1", "match-2"])
    # Same labels, other order: refused instead of being lined up silently.
    benchmark = pd.Series([1.0, 0.8], index=["match-2", "match-1"])
    with pytest.raises(ValueError, match="benchmark index does not match"):
        score_differences(losses, benchmark=benchmark)
    groups = pd.Series(["Matchday 1", "Matchday 1"], index=["match-1", "match-3"])
    with pytest.raises(ValueError, match="groups index does not match"):
        score_differences(losses, benchmark=[1.0, 0.8], groups=groups)
    # A one-column DataFrame is refused the same way, not lined up by position.
    benchmark_frame = pd.DataFrame({"bench": [1.0, 0.8]}, index=["match-2", "match-1"])
    with pytest.raises(ValueError, match="benchmark index does not match"):
        score_differences(losses, benchmark=benchmark_frame)
    groups_frame = pd.DataFrame({"day": ["Matchday 1", "Matchday 1"]}, index=["match-2", "match-1"])
    with pytest.raises(ValueError, match="groups index does not match"):
        score_differences(losses, benchmark=[1.0, 0.8], groups=groups_frame)


def test_one_column_dataframe_benchmark_and_groups_with_same_index() -> None:
    losses = pd.DataFrame({"elo": [0.5, 0.7, 0.2]}, index=["m1", "m2", "m3"])
    benchmark = pd.DataFrame({"bench": [1.0, 0.8, 0.6]}, index=losses.index)
    groups = pd.DataFrame({"day": ["a", "a", "b"]}, index=losses.index)
    result = score_differences(losses, benchmark=benchmark, groups=groups)
    assert list(result.index) == ["a", "b"]
    assert result.iloc[0, 0] == pytest.approx(0.3)
    assert result.iloc[1, 0] == pytest.approx(0.4)


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, pd.NaT])
def test_missing_group_label_is_refused(missing: object) -> None:
    with pytest.raises(ValueError, match="missing label at row 'm1'"):
        score_differences(
            pd.DataFrame({"elo": [0.5, 0.7]}, index=["m1", "m2"]),
            benchmark=[1.0, 0.8],
            groups=[missing, "b"],
        )


def test_tuple_group_labels_are_one_label_per_row() -> None:
    result = score_differences(
        [[0.0], [1.0], [2.0]],
        benchmark=[10.0, 10.0, 10.0],
        groups=[("day", 1), ("day", 1), ("day", 2)],
    )
    np.testing.assert_allclose(result, [[9.5], [8.0]])


@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_missing_or_infinite_loss_names_row_and_variant(bad: float) -> None:
    losses = pd.DataFrame({"elo-a": [0.5, 0.7], "elo-b": [0.9, bad]}, index=["match-1", "match-2"])
    with pytest.raises(ValueError, match=r"row 'match-2', variant 'elo-b'"):
        score_differences(losses, benchmark=[1.0, 1.0])


def test_infinite_benchmark_loss_names_its_row() -> None:
    losses = pd.DataFrame({"elo": [0.5, 0.7]}, index=["match-1", "match-2"])
    with pytest.raises(ValueError, match=r"benchmark has an infinite loss at row 'match-2'"):
        score_differences(losses, benchmark=[1.0, np.inf])


def test_example_differences_come_out_the_same() -> None:
    spec = importlib.util.spec_from_file_location("probabilistic_forecasts", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The example builds its table with score_differences now; these are
    # the numbers the hand-built table gave before, so they must not move.
    expected = {
        "Log loss": (
            [0.01531927, 0.01109035, -0.00428439],
            [-0.00261492, -0.00473020, -0.00633029],
        ),
        "Brier": ([0.00990672, 0.00575925, -0.00439383], [-0.00232531, -0.00420298, -0.00562139]),
    }
    for name, differences in module.score_differences().items():
        means, first_row = expected[name]
        assert differences.shape == (64, 3)
        np.testing.assert_allclose(differences.mean(axis=0), means, atol=1e-8)
        np.testing.assert_allclose(differences[0], first_row, atol=1e-8)
