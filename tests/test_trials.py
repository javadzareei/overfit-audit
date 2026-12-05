"""Tests for the trial Sharpe and effective trial count estimators."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from overfit_audit.sharpe import sharpe_ratio
from overfit_audit.trials import EffectiveTrials, effective_n, trial_sharpes


def test_trial_sharpes_preserve_dataframe_labels_and_order() -> None:
    columns = pd.Index(["beta", 2, "beta"], name="variant")
    returns = pd.DataFrame([[1, -2, 0], [2, 1, 1], [4, 2, -2]], columns=columns)
    expected = [sharpe_ratio(returns.iloc[:, i]) for i in range(returns.shape[1])]
    pd.testing.assert_series_equal(trial_sharpes(returns), pd.Series(expected, index=columns))
    pd.testing.assert_series_equal(
        trial_sharpes(returns.to_numpy()),
        pd.Series(expected, index=["trial_0", "trial_1", "trial_2"]),
    )


@pytest.mark.parametrize(
    ("returns", "label"),
    [
        (np.array([1.0, 2.0, 3.0]), "trial_0"),
        (pd.Series([1.0, 2.0, 3.0], name="example"), "trial_0"),
        (pd.DataFrame({"example": [1.0, 2.0, 3.0]}), "example"),
    ],
)
def test_one_trial(returns: np.ndarray | pd.Series | pd.DataFrame, label: str) -> None:
    pd.testing.assert_series_equal(trial_sharpes(returns), pd.Series([2.0], index=[label]))
    assert effective_n(returns) == EffectiveTrials(1.0, 1, "eigen", None)
    assert effective_n(returns, method="clusters") == EffectiveTrials(1.0, 1, "clusters", [1])


def test_trial_sharpe_preserves_small_variation_at_large_offset() -> None:
    first = 1e100
    second = np.nextafter(first, np.inf)
    sample_sd = (second - first) / np.sqrt(2)
    assert trial_sharpes([first, second]).iloc[0] == pytest.approx(first / sample_sd)


def test_identical_trials_have_effective_count_one() -> None:
    returns = np.repeat(np.random.default_rng(10).normal(size=(100, 1)), 8, axis=1)
    assert effective_n(returns).n_eff == 1.0
    result = effective_n(returns, method="clusters", threshold=1.0)
    assert result == EffectiveTrials(1.0, 8, "clusters", [1] * 8)


def test_eigen_count_is_close_to_n_for_independent_trials() -> None:
    returns = np.random.default_rng(11).normal(size=(2_000, 20))
    result = effective_n(returns)
    assert result.n_eff == pytest.approx(20.0, rel=0.1)
    assert result.n_eff <= 20.0
    assert result.labels is None


def test_eigen_count_matches_two_trial_closed_form() -> None:
    # The matrix with off-diagonal rho has eigenvalues 1 +/- rho.
    returns = np.array([[1, 5], [-1, -5], [1, 1], [-1, -1]])
    rho = 3 / np.sqrt(13)
    assert effective_n(returns).n_eff == pytest.approx(2 / (1 + rho**2))


def test_clusters_find_two_correlated_blocks() -> None:
    rng = np.random.default_rng(12)
    factors = rng.normal(size=(500, 2))
    returns = factors[:, [0, 1, 0, 1, 0, 1]] + rng.normal(scale=0.05, size=(500, 6))
    result = effective_n(returns, method="clusters")
    assert result.n_eff == 2.0
    assert result.labels is not None
    first, second = result.labels[:2]
    assert first != second
    assert result.labels == [first, second] * 3


def test_complete_linkage_enforces_correlation_for_every_pair() -> None:
    x = np.array([1.0, 1.0, -1.0, -1.0])
    y = np.array([1.0, -1.0, 1.0, -1.0])
    returns = np.column_stack([0.8 * x + 0.6 * y, x, 0.8 * x - 0.6 * y])
    threshold = 0.75
    result = effective_n(returns, method="clusters", threshold=threshold)
    assert result.n_eff == 2.0
    assert result.labels is not None
    corr = np.corrcoef(returns, rowvar=False)
    same_cluster = np.equal.outer(result.labels, result.labels)
    assert np.all(corr[same_cluster] >= threshold)


@pytest.mark.parametrize("method", ["eigen", "clusters"])
def test_effective_count_is_bounded(method: Literal["eigen", "clusters"]) -> None:
    rng = np.random.default_rng(13)
    for n_periods, n_trials in [(2, 8), (6, 20), (10, 2), (75, 15)]:
        returns = rng.normal(size=(n_periods, n_trials))
        result = effective_n(returns, method=method)
        assert 1.0 <= result.n_eff <= n_trials
        assert result.n_trials == n_trials


@pytest.mark.parametrize(
    ("returns", "message"),
    [
        (np.array([[1.0, 3.0]]), "at least 2 periods"),
        (np.array([1.0, np.nan]), "NaN or infinite"),
        (np.array([1.0, np.inf]), "NaN or infinite"),
        (np.column_stack([np.full(3, 0.1), np.arange(3)]), "constant trial column"),
    ],
)
def test_invalid_returns(returns: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        trial_sharpes(returns)
    with pytest.raises(ValueError, match=message):
        effective_n(returns)


@pytest.mark.parametrize("threshold", [-1.1, 1.1, np.nan, np.inf])
def test_invalid_cluster_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        effective_n([0.0, 1.0], method="clusters", threshold=threshold)


def test_invalid_method() -> None:
    with pytest.raises(ValueError, match="method"):
        effective_n([0.0, 1.0], method="other")  # type: ignore[arg-type]


def test_effective_trials_are_frozen_and_serialize_to_json() -> None:
    result = effective_n([0.0, 1.0], method="clusters")
    with pytest.raises(FrozenInstanceError):
        result.n_eff = 2.0  # type: ignore[misc]
    payload = result.to_dict()
    assert json.loads(json.dumps(payload)) == {
        "n_eff": 1.0,
        "n_trials": 1,
        "method": "clusters",
        "labels": [1],
    }
    assert payload["labels"] is not result.labels
