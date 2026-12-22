"""Random-number and resampling helpers shared by the bootstrap and null-model modules."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy

import numpy as np

__all__ = ["as_rng", "stationary_bootstrap_indices"]


def as_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Return a NumPy Generator: ``seed`` itself if it is one, else ``default_rng(seed)``."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def stationary_bootstrap_indices(
    n_obs: int,
    n_boot: int,
    mean_block: float,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Row indices for the stationary bootstrap of Politis and Romano (1994).

    Each resample is a sequence of blocks with geometric lengths (mean
    ``mean_block``) that start at uniform random rows and wrap around the end of
    the sample. Returns an integer array of shape ``(n_boot, n_obs)``.

    Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. Journal of
    the American Statistical Association 89(428), 1303-1313.
    """
    if n_obs < 1 or n_boot < 1:
        raise ValueError("n_obs and n_boot must be at least 1")
    if not mean_block >= 1.0:
        raise ValueError("mean_block must be >= 1")
    rng = as_rng(seed)
    return _draw_indices(n_obs, n_boot, mean_block, rng, rng)


def _index_batches(
    n_obs: int, n_boot: int, mean_block: float, rng: np.random.Generator, batch_size: int
) -> Iterator[np.ndarray]:
    if n_boot <= batch_size:
        yield stationary_bootstrap_indices(n_obs, n_boot, mean_block, rng)
        return

    # The original draw consumes all integer starts before any block decisions.
    # Replay starts from a copy and advance the caller's RNG in bounded chunks.
    starts = deepcopy(rng)
    for offset in range(0, n_boot, batch_size):
        rows = min(batch_size, n_boot - offset)
        rng.integers(0, n_obs, size=(rows, n_obs), dtype=np.int64)
    for offset in range(0, n_boot, batch_size):
        rows = min(batch_size, n_boot - offset)
        yield _draw_indices(n_obs, rows, mean_block, starts, rng)


def _draw_indices(
    n_obs: int,
    n_boot: int,
    mean_block: float,
    starts: np.random.Generator,
    rng: np.random.Generator,
    n_source: int | None = None,
) -> np.ndarray:
    # ``n_source`` rows are sampled into ``n_obs`` periods; by default they are equal.
    n_source = n_obs if n_source is None else n_source
    p_new = 1.0 / float(mean_block)
    # Fill the block starts in place so peak memory is one int64 index array
    # plus one boolean array, with the same draws as before.
    idx = starts.integers(0, n_source, size=(n_boot, n_obs), dtype=np.int64)
    new_block = rng.random((n_boot, n_obs)) < p_new
    following = np.empty(n_boot, dtype=np.int64)
    for t in range(1, n_obs):
        np.add(idx[:, t - 1], 1, out=following)
        following[following == n_source] = 0
        np.copyto(idx[:, t], following, where=~new_block[:, t])
    return idx
