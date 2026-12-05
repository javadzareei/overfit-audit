"""Chronological walk-forward and combinatorial purged time-series splits."""

from __future__ import annotations

from collections.abc import Iterator, Sized
from itertools import combinations
from math import comb
from operator import index

import numpy as np
from numpy.typing import NDArray

__all__ = ["WalkForward", "CombinatorialPurgedKFold"]

_Indices = NDArray[np.intp]


def _row_count(value: int, name: str, minimum: int = 0) -> int:
    message = f"{name} must be an integer >= {minimum}"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        count = index(value)
    except TypeError as exc:
        raise ValueError(message) from exc
    if count < minimum:
        raise ValueError(message)
    return count


class WalkForward:
    """Split a time series into successive train and test windows.

    Parameters
    ----------
    train_size : int
        Number of training rows in the first window, before purging.
    test_size : int
        Number of rows in each test window.
    step : int or None, optional
        Number of rows between test window starts. Defaults to `test_size`.
    anchored : bool, optional
        Keep the training start at row zero. By default it advances by `step`.
    purge : int, optional
        Number of rows removed from the end of each training window.

    Notes
    -----
    At split `j`, the test window starts at `t = train_size + j * step`.
    Training runs from `0` (anchored) or `j * step` (rolling) up to, but
    excluding, `t - purge`. Purging the entire training window yields an
    empty training array.

    References
    ----------
    Lopez de Prado, M. (2018). Advances in Financial Machine Learning,
    chapters 7 and 12. Wiley.
    """

    def __init__(
        self,
        train_size: int,
        test_size: int,
        step: int | None = None,
        anchored: bool = False,
        purge: int = 0,
    ) -> None:
        self.train_size = _row_count(train_size, "train_size", 1)
        self.test_size = _row_count(test_size, "test_size", 1)
        self.step = self.test_size if step is None else _row_count(step, "step", 1)
        self.anchored = anchored
        self.purge = _row_count(purge, "purge")

    def split(
        self,
        X: Sized,
        y: Sized | None = None,
        groups: Sized | None = None,
    ) -> Iterator[tuple[_Indices, _Indices]]:
        """Yield complete test windows with purged training windows.

        Parameters
        ----------
        X : sized
            Observations in chronological order.
        y, groups : sized or None, optional
            Accepted for splitter protocol compatibility and ignored.

        Yields
        ------
        train_idx, test_idx : ndarray of int
            Sorted, zero-based row positions. For a test start at `t`,
            the training stop is `t - purge` and the test stop is
            `t + test_size`, both exclusive.

        References
        ----------
        Lopez de Prado (2018), Advances in Financial Machine Learning, ch. 7 and 12.
        """
        for test_start in range(self.train_size, len(X) - self.test_size + 1, self.step):
            train_start = 0 if self.anchored else test_start - self.train_size
            train_stop = max(train_start, test_start - self.purge)
            yield (
                np.arange(train_start, train_stop, dtype=np.intp),
                np.arange(test_start, test_start + self.test_size, dtype=np.intp),
            )

    def get_n_splits(self, X: Sized | None = None) -> int:
        """Count the complete walk-forward splits for `X`.

        Parameters
        ----------
        X : sized
            Observations whose row count determines how many test windows fit.

        Returns
        -------
        int
            `max(0, 1 + (len(X) - train_size - test_size) // step)`.

        References
        ----------
        Lopez de Prado (2018), Advances in Financial Machine Learning, ch. 7 and 12.
        """
        if X is None:
            raise ValueError("X is required to count walk-forward splits")
        return max(0, 1 + (len(X) - self.train_size - self.test_size) // self.step)


class CombinatorialPurgedKFold:
    """Test every combination of contiguous groups with purging and embargo.

    Parameters
    ----------
    n_groups : int, optional
        Number of contiguous groups, at least two.
    n_test_groups : int, optional
        Number of test groups per split, at least one and less than `n_groups`.
    purge : int, optional
        Number of training rows to exclude before each test group.
    embargo : int, optional
        Number of training rows to exclude after each test group.

    Notes
    -----
    For `N = n_groups` and `k = n_test_groups`, there are `C(N, k)`
    splits and `C(N - 1, k - 1)` backtest paths.

    References
    ----------
    Lopez de Prado, M. (2018). Advances in Financial Machine Learning,
    chapters 7 and 12. Wiley.
    """

    def __init__(
        self,
        n_groups: int = 6,
        n_test_groups: int = 2,
        purge: int = 0,
        embargo: int = 0,
    ) -> None:
        self.n_groups = _row_count(n_groups, "n_groups", 2)
        self.n_test_groups = _row_count(n_test_groups, "n_test_groups", 1)
        if self.n_test_groups >= self.n_groups:
            raise ValueError("n_test_groups must be less than n_groups")
        self.purge = _row_count(purge, "purge")
        self.embargo = _row_count(embargo, "embargo")

    def _groups(self, n_obs: int) -> list[_Indices]:
        n_obs = _row_count(n_obs, "n_obs", self.n_groups)
        return np.array_split(np.arange(n_obs, dtype=np.intp), self.n_groups)

    def split(
        self,
        X: Sized,
        y: Sized | None = None,
        groups: Sized | None = None,
    ) -> Iterator[tuple[_Indices, _Indices]]:
        """Yield a split for each choice of test groups in lexicographic order.

        Parameters
        ----------
        X : sized
            Chronological observations, with at least one row per group.
        y, groups : sized or None, optional
            Accepted for splitter protocol compatibility and ignored.

        Yields
        ------
        train_idx, test_idx : ndarray of int
            Sorted, zero-based row positions. A test group spanning rows
            `[a, b)` excludes `[a - purge, b + embargo)` from training,
            clipped to the observation range.

        References
        ----------
        Lopez de Prado (2018), Advances in Financial Machine Learning, ch. 7 and 12.
        """
        n_obs = len(X)
        row_groups = self._groups(n_obs)
        for test_groups in combinations(row_groups, self.n_test_groups):
            train_mask = np.ones(n_obs, dtype=bool)
            for group in test_groups:
                start = max(0, int(group[0]) - self.purge)
                stop = min(n_obs, int(group[-1]) + 1 + self.embargo)
                train_mask[start:stop] = False
            yield np.flatnonzero(train_mask), np.concatenate(test_groups)

    def get_n_splits(self, X: Sized | None = None) -> int:
        """Count the choices of test groups.

        Parameters
        ----------
        X : sized or None, optional
            Accepted for splitter protocol compatibility and ignored.

        Returns
        -------
        int
            The binomial coefficient `C(n_groups, n_test_groups)`.

        References
        ----------
        Lopez de Prado (2018), Advances in Financial Machine Learning, ch. 7 and 12.
        """
        return comb(self.n_groups, self.n_test_groups)

    def paths(self, n_obs: int) -> list[list[tuple[int, _Indices]]]:
        """Assemble full backtest paths from ordered test-group occurrences.

        Parameters
        ----------
        n_obs : int
            Number of rows, at least `n_groups`.

        Returns
        -------
        list of list of tuple
            Each path is a chronological list of `(split_index, test_idx)`
            pairs. The index identifies a zero-based split from `split`
            and the array contains the test rows from one group. Putting
            occurrence `j` of each group in path `j` gives
            `C(n_groups - 1, n_test_groups - 1)` complete paths.

        References
        ----------
        Lopez de Prado (2018), Advances in Financial Machine Learning, ch. 7 and 12.
        """
        row_groups = self._groups(n_obs)
        n_paths = comb(self.n_groups - 1, self.n_test_groups - 1)
        occurrences: list[list[int]] = [[] for _ in row_groups]
        for split_index, test_groups in enumerate(
            combinations(range(self.n_groups), self.n_test_groups)
        ):
            for group_index in test_groups:
                occurrences[group_index].append(split_index)
        return [
            [
                (group_splits[path_index], group.copy())
                for group_splits, group in zip(occurrences, row_groups, strict=True)
            ]
            for path_index in range(n_paths)
        ]
