from __future__ import annotations

import numpy as np
import pytest

from overfit_audit._resample import as_rng, stationary_bootstrap_indices


def test_shape_range_and_determinism() -> None:
    a = stationary_bootstrap_indices(250, 40, 10.0, seed=1)
    b = stationary_bootstrap_indices(250, 40, 10.0, seed=1)
    assert a.shape == (40, 250)
    assert a.min() >= 0 and a.max() < 250
    np.testing.assert_array_equal(a, b)


def test_mean_block_length() -> None:
    idx = stationary_bootstrap_indices(2000, 200, 8.0, seed=2)
    breaks = np.count_nonzero(idx[:, 1:] != (idx[:, :-1] + 1) % 2000)
    mean_len = idx.size / (breaks + idx.shape[0])
    assert mean_len == pytest.approx(8.0, rel=0.05)


def test_mean_block_one_is_iid() -> None:
    idx = stationary_bootstrap_indices(1000, 50, 1.0, seed=3)
    counts = np.bincount(idx.ravel(), minlength=1000)
    assert counts.mean() == pytest.approx(50.0)


def test_bad_arguments() -> None:
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(10, 5, 0.5)
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(0, 5, 2.0)


def test_as_rng_passes_generators_through() -> None:
    g = np.random.default_rng(0)
    assert as_rng(g) is g
    assert isinstance(as_rng(5), np.random.Generator)
