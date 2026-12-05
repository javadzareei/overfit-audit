from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from math import comb

import numpy as np
import pandas as pd
import pytest

from overfit_audit.splits import CombinatorialPurgedKFold, WalkForward


@pytest.mark.parametrize("anchored", [False, True])
@pytest.mark.parametrize("step", [None, 1, 4, 8])
def test_walk_forward_windows(anchored: bool, step: int | None) -> None:
    train_size, test_size, purge = 5, 3, 2
    cv = WalkForward(train_size, test_size, step=step, anchored=anchored, purge=purge)
    stride = test_size if step is None else step

    for n_obs in range(25):
        X = np.zeros((n_obs, 2))
        splits = list(cv.split(X))
        expected_starts = list(range(train_size, n_obs - test_size + 1, stride))
        assert cv.get_n_splits(X) == len(splits) == len(expected_starts)
        for start, (train, test) in zip(expected_starts, splits, strict=True):
            train_start = 0 if anchored else start - train_size
            np.testing.assert_array_equal(train, np.arange(train_start, start - purge))
            np.testing.assert_array_equal(test, np.arange(start, start + test_size))
            assert np.issubdtype(train.dtype, np.integer)
            assert np.issubdtype(test.dtype, np.integer)
            assert train[-1] + purge < test[0]
            assert np.intersect1d(train, test).size == 0


def test_walk_forward_uses_positions_and_allows_an_empty_purged_window() -> None:
    X = pd.DataFrame({"value": range(6)}, index=pd.date_range("2020-01-01", periods=6))
    cv = WalkForward(2, 2, anchored=True, purge=2)
    first, second = cv.split(X, y=np.ones(len(X)), groups=np.zeros(len(X)))
    np.testing.assert_array_equal(first[0], [])
    np.testing.assert_array_equal(first[1], [2, 3])
    np.testing.assert_array_equal(second[0], [0, 1])
    np.testing.assert_array_equal(second[1], [4, 5])


def test_walk_forward_validates_size_parameters() -> None:
    with pytest.raises(ValueError, match="train_size"):
        WalkForward(0, 2)
    with pytest.raises(ValueError, match="test_size"):
        WalkForward(2, -1)
    with pytest.raises(ValueError, match="step"):
        WalkForward(2, 2, step=True)
    with pytest.raises(ValueError, match="purge"):
        WalkForward(2, 2, purge=-1)
    with pytest.raises(ValueError, match="X is required"):
        WalkForward(2, 2).get_n_splits()


@pytest.mark.parametrize("n_groups", range(2, 8))
def test_cpcv_split_and_path_properties(n_groups: int) -> None:
    for n_test_groups, n_extra in product(range(1, n_groups), (0, 1, n_groups + 2)):
        n_obs = n_groups + n_extra
        cv = CombinatorialPurgedKFold(n_groups, n_test_groups, purge=1, embargo=2)
        X = range(n_obs)
        splits = list(cv.split(X, y=X, groups=X))
        choices = list(combinations(range(n_groups), n_test_groups))
        n_splits = comb(n_groups, n_test_groups)
        assert len(splits) == cv.get_n_splits() == cv.get_n_splits(X) == n_splits
        groups = np.array_split(np.arange(n_obs), n_groups)

        for selected, (train, test) in zip(choices, splits, strict=True):
            test_groups = [groups[g] for g in selected]
            np.testing.assert_array_equal(test, np.concatenate(test_groups))
            expected_train = [
                row
                for row in X
                if all(row < group[0] - 1 or row > group[-1] + 2 for group in test_groups)
            ]
            np.testing.assert_array_equal(train, expected_train)
            assert np.issubdtype(train.dtype, np.integer)
            assert np.issubdtype(test.dtype, np.integer)
            assert np.intersect1d(train, test).size == 0

        paths = cv.paths(n_obs)
        assert len(paths) == n_test_groups * n_splits // n_groups
        used_segments: Counter[tuple[int, int]] = Counter()
        for path in paths:
            assert len(path) == n_groups
            np.testing.assert_array_equal(np.concatenate([rows for _, rows in path]), X)
            for group_index, (split_index, rows) in enumerate(path):
                np.testing.assert_array_equal(rows, groups[group_index])
                assert group_index in choices[split_index]
                used_segments[split_index, group_index] += 1

        assert used_segments == Counter(
            (split_index, group_index)
            for split_index, selected in enumerate(choices)
            for group_index in selected
        )


def test_cpcv_clips_gaps_to_data_and_combines_them() -> None:
    cv = CombinatorialPurgedKFold(5, 2, purge=2, embargo=1)
    splits = list(cv.split(np.zeros(10)))
    first_train, first_test = splits[0]
    np.testing.assert_array_equal(first_train, [5, 6, 7, 8, 9])
    np.testing.assert_array_equal(first_test, [0, 1, 2, 3])
    last_train, last_test = splits[-1]
    np.testing.assert_array_equal(last_train, [0, 1, 2, 3])
    np.testing.assert_array_equal(last_test, [6, 7, 8, 9])


def test_cpcv_validates_group_counts_and_gaps() -> None:
    with pytest.raises(ValueError, match="n_groups"):
        CombinatorialPurgedKFold(1, 1)
    with pytest.raises(ValueError, match="n_test_groups"):
        CombinatorialPurgedKFold(4, 4)
    with pytest.raises(ValueError, match="embargo"):
        CombinatorialPurgedKFold(4, 2, embargo=-1)
    cv = CombinatorialPurgedKFold()
    with pytest.raises(ValueError, match="n_obs"):
        list(cv.split(range(5)))
    with pytest.raises(ValueError, match="n_obs"):
        cv.paths(5)
