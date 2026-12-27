from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from math import comb

import numpy as np
import pandas as pd
import pytest

from overfit_audit.splits import CombinatorialPurgedKFold, WalkForward


@pytest.mark.parametrize("cv", [WalkForward(4, 2), CombinatorialPurgedKFold(4, 2)])
def test_get_n_splits_accepts_targets_and_groups(
    cv: WalkForward | CombinatorialPurgedKFold,
) -> None:
    X = np.arange(12).reshape(-1, 1)
    y = np.arange(12)
    groups = np.repeat([0, 1, 2], 4)
    assert cv.get_n_splits(X, y, groups=groups) == len(list(cv.split(X, y, groups)))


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


def test_walk_forward_uses_positions_and_retains_one_training_row() -> None:
    X = pd.DataFrame({"value": range(6)}, index=pd.date_range("2020-01-01", periods=6))
    cv = WalkForward(2, 2, anchored=True, purge=1)
    first, second = cv.split(X, y=np.ones(len(X)), groups=np.zeros(len(X)))
    np.testing.assert_array_equal(first[0], [0])
    np.testing.assert_array_equal(first[1], [2, 3])
    np.testing.assert_array_equal(second[0], [0, 1, 2])
    np.testing.assert_array_equal(second[1], [4, 5])


@pytest.mark.parametrize("anchored", [False, True])
@pytest.mark.parametrize("purge", [2, 3])
def test_walk_forward_rejects_empty_training_windows(anchored: bool, purge: int) -> None:
    with pytest.raises(ValueError, match="purge must be smaller than train_size"):
        WalkForward(2, 2, anchored=anchored, purge=purge)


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


@pytest.mark.parametrize("anchored", ["yes", 1, 0, None, "False"])
def test_walk_forward_requires_real_bool_anchored(anchored: object) -> None:
    with pytest.raises(ValueError, match="anchored"):
        WalkForward(5, 5, anchored=anchored)  # type: ignore[arg-type]


@pytest.mark.parametrize("anchored", [True, False, np.bool_(True)])
def test_walk_forward_accepts_bool_anchored(anchored: bool) -> None:
    wf = WalkForward(5, 5, anchored=anchored)
    assert wf.anchored is bool(anchored)


def _overlapping_label_ends(n_obs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = np.arange(n_obs)
    return np.minimum(rows + rng.integers(0, 5, size=n_obs), n_obs - 1)


def _spans_overlap(ends: np.ndarray, train_row: int, test: np.ndarray) -> bool:
    return any(train_row <= ends[j] and j <= ends[train_row] for j in test)


@pytest.mark.parametrize("anchored", [False, True])
@pytest.mark.parametrize("purge", [0, 1])
def test_walk_forward_label_end_purge_drops_exactly_overlapping_rows(
    anchored: bool, purge: int
) -> None:
    n_obs = 40
    ends = _overlapping_label_ends(n_obs, seed=11)
    cv = WalkForward(8, 4, anchored=anchored, purge=purge)
    X = np.zeros(n_obs)

    for (train, test), (plain_train, plain_test) in zip(
        cv.split(X, label_end=ends), cv.split(X), strict=True
    ):
        np.testing.assert_array_equal(test, plain_test)
        expected = [i for i in plain_train if not _spans_overlap(ends, i, test)]
        np.testing.assert_array_equal(train, expected)


@pytest.mark.parametrize(("purge", "embargo"), [(0, 0), (1, 0)])
def test_cpkf_label_end_purge_drops_exactly_overlapping_rows(purge: int, embargo: int) -> None:
    n_obs = 42
    ends = _overlapping_label_ends(n_obs, seed=13)
    cv = CombinatorialPurgedKFold(n_groups=6, n_test_groups=2, purge=purge, embargo=embargo)
    X = np.zeros(n_obs)

    for (train, test), (plain_train, plain_test) in zip(
        cv.split(X, label_end=ends), cv.split(X), strict=True
    ):
        np.testing.assert_array_equal(test, plain_test)
        expected = [i for i in plain_train if not _spans_overlap(ends, i, test)]
        np.testing.assert_array_equal(train, expected)


def test_label_end_equal_to_the_row_changes_nothing() -> None:
    X = np.zeros(30)
    ends = np.arange(30)
    for cv in (WalkForward(6, 3, purge=1), CombinatorialPurgedKFold(5, 2, embargo=1)):
        for (train, test), (plain_train, plain_test) in zip(
            cv.split(X, label_end=ends), cv.split(X), strict=True
        ):
            np.testing.assert_array_equal(train, plain_train)
            np.testing.assert_array_equal(test, plain_test)


@pytest.mark.parametrize(
    ("label_end", "message"),
    [
        (np.arange(9), "one entry per row"),
        (np.arange(10).reshape(5, 2), "one-dimensional"),
        (np.arange(10, dtype=float), "integer row positions"),
        (np.ones(10, dtype=bool), "integer row positions"),
        (np.r_[np.arange(9), 8], "between i and len"),
        (np.r_[np.arange(9), 10], "between i and len"),
    ],
)
def test_label_end_is_validated(label_end: np.ndarray, message: str) -> None:
    X = np.zeros(10)
    for cv in (WalkForward(3, 2), CombinatorialPurgedKFold(5, 2)):
        with pytest.raises(ValueError, match=message):
            next(cv.split(X, label_end=label_end))


def test_splitter_defaults() -> None:
    walk = WalkForward(4, 2)
    assert walk.anchored is False
    assert walk.purge == 0

    folds = CombinatorialPurgedKFold()
    assert folds.n_groups == 6
    assert folds.n_test_groups == 2
    assert folds.purge == 0
    assert folds.embargo == 0


def test_cpkf_embargo_starts_after_the_last_test_label() -> None:
    # Issue: with label_end, the embargo must start after the last row a test
    # label uses, not after the end of the test group (Lopez de Prado 2018, ch. 7).
    label_end = np.minimum(np.arange(30) + 5, 29)
    expected_first_train = {0: 15, 3: 18, 5: 20, 8: 23}
    for embargo, expected in expected_first_train.items():
        cv = CombinatorialPurgedKFold(3, 1, embargo=embargo)
        train, _test = next(cv.split(np.zeros(30), label_end=label_end))
        assert int(train[0]) == expected, (embargo, train[0])


def test_cpkf_embargo_with_label_end_never_overlaps_test_labels() -> None:
    rng = np.random.default_rng(31)
    n_obs = 60
    ends = np.minimum(np.arange(n_obs) + rng.integers(1, 6, n_obs), n_obs - 1)
    cv = CombinatorialPurgedKFold(6, 2, purge=2, embargo=3)
    X = np.zeros(n_obs)
    for train, test in cv.split(X, label_end=ends):
        first, last = int(test[0]), int(test[-1])
        last_end = int(np.max(ends[first : last + 1]))
        keep = train[train > last]
        assert keep.size == 0 or int(keep.min()) >= min(n_obs, last_end + 1 + cv.embargo)


def test_cpkf_embargo_without_label_end_is_unchanged() -> None:
    X = np.zeros(30)
    cv = CombinatorialPurgedKFold(3, 1, embargo=3)
    train, _ = next(cv.split(X))
    assert int(train[0]) == 13  # group 0 is rows 0..9; 9 + 1 + 3
