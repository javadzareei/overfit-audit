"""Probability of backtest overfitting by combinatorially symmetric cross-validation."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import partial
from itertools import combinations, islice
from math import comb, isfinite
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from overfit_audit._validation import SHARPE_REL_TOL, as_returns_2d, refuse_disorder

__all__ = ["ConstantHalfError", "PBOResult", "cscv"]

_Metric = Callable[[np.ndarray], np.ndarray]


def _json_label(label: Hashable) -> Any:
    if isinstance(label, tuple):
        return [_json_label(part) for part in label]
    if isinstance(label, (bool, np.bool_)):
        return bool(label)
    if isinstance(label, (int, np.integer)):
        return int(label)
    if isinstance(label, (float, np.floating)) and isfinite(label):
        return float(label)
    return str(label)


class ConstantHalfError(ValueError):
    """A trial is constant in a CSCV half-sample, so its Sharpe ratio does not exist there.

    Raised by :func:`cscv` with the Sharpe metric. ``trials`` names every such trial, in column
    order. A trial whose returns are 0 outside a few short trades is the usual case.
    """

    def __init__(self, trials: list[Hashable]) -> None:
        self.trials = list(trials)
        shown = ", ".join(repr(str(name)) for name in self.trials[:5])
        more = f" and {len(self.trials) - 5} more" if len(self.trials) > 5 else ""
        super().__init__(
            f"a trial is constant in a CSCV half-sample ({shown}{more}); reduce n_blocks or "
            "provide returns with nonzero sample standard deviation in every half"
        )


class _ConstantHalf(ValueError):
    # Raised by the Sharpe scorer with the positions of the constant trials; cscv() names them.
    def __init__(self, positions: np.ndarray) -> None:
        self.positions = positions
        super().__init__(
            "a trial is constant in a CSCV half-sample; reduce n_blocks or "
            "provide returns with nonzero sample standard deviation in every half"
        )


@dataclass(frozen=True)
class PBOResult:
    """Result of combinatorially symmetric cross-validation.

    Attributes
    ----------
    pbo
        Fraction of splits with an out-of-sample rank logit at or below zero.
    logits
        Out-of-sample rank logit of each in-sample winner.
    n_splits, n_blocks, rows_dropped
        Number of splits, number of blocks and number of oldest rows dropped.
    is_best
        Zero-based column positions of the in-sample winners.
    is_perf, oos_perf
        In-sample and out-of-sample scores of those winners.
    degradation_slope, degradation_intercept
        Least-squares coefficients for out-of-sample scores regressed on
        in-sample scores.
    prob_oos_loss
        Fraction of splits in which the winner's out-of-sample score is negative.
    trial_names
        Input column labels in order, or generated names for unlabeled inputs.
    """

    pbo: float
    logits: np.ndarray
    n_splits: int
    n_blocks: int
    rows_dropped: int
    is_best: np.ndarray
    is_perf: np.ndarray
    oos_perf: np.ndarray
    degradation_slope: float
    degradation_intercept: float
    prob_oos_loss: float
    trial_names: list[Hashable]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the CSCV results from Bailey et al. (2017).

        Returns
        -------
        dict
            Result fields with NumPy arrays converted to JSON-safe lists.
        """
        return {
            "pbo": self.pbo,
            "logits": self.logits.tolist(),
            "n_splits": self.n_splits,
            "n_blocks": self.n_blocks,
            "rows_dropped": self.rows_dropped,
            "is_best": self.is_best.tolist(),
            "is_perf": self.is_perf.tolist(),
            "oos_perf": self.oos_perf.tolist(),
            "degradation_slope": self.degradation_slope,
            "degradation_intercept": self.degradation_intercept,
            "prob_oos_loss": self.prob_oos_loss,
            "trial_names": [_json_label(label) for label in self.trial_names],
        }


def _sharpe_scorer(blocks: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    # A power-of-two rescaling preserves Sharpe and keeps squared returns in range.
    _, exponent = np.frexp(np.max(np.abs(blocks), axis=(0, 1)))
    blocks = np.ldexp(blocks, -exponent)
    block_first = blocks[:, 0, :]
    deviations = blocks - block_first[:, None, :]
    offsets = deviations.mean(axis=1)
    deviations -= offsets[:, None, :]
    block_squared_deviations = np.einsum("ijk,ijk->ik", deviations, deviations)
    rows_per_block = blocks.shape[1]

    def score(groups: np.ndarray) -> np.ndarray:
        # Pool within-block and between-block sums of squared deviations.
        base = block_first[groups[:, 0]]
        block_means = block_first[groups] - base[:, None, :] + offsets[groups]
        mean = block_means.mean(axis=1)
        block_means -= mean[:, None, :]
        sum_squares = block_squared_deviations[groups].sum(axis=1)
        sum_squares += rows_per_block * np.einsum("ijk,ijk->ik", block_means, block_means)
        sample_sd = np.sqrt(sum_squares) / np.sqrt(rows_per_block * groups.shape[1] - 1)
        constant = sample_sd <= SHARPE_REL_TOL * np.abs(base + mean)
        if np.any(constant):
            raise _ConstantHalf(np.flatnonzero(constant.any(axis=0)))
        return (base + mean) / sample_sd

    return score


def _purged_sample(blocks: np.ndarray, group: np.ndarray, purge: int) -> np.ndarray:
    # Trim runs of consecutive blocks only where they touch the other half.
    width = blocks.shape[1]
    runs = np.split(group, np.flatnonzero(np.diff(group) > 1) + 1)
    values = blocks.reshape(-1, blocks.shape[2])
    pieces = []
    for run in runs:
        start = int(run[0]) * width
        stop = (int(run[-1]) + 1) * width
        if start:
            start += purge
        if stop < len(values):
            stop -= purge
        if start < stop:
            pieces.append(values[start:stop])
    if sum(map(len, pieces)) < 2:
        raise ValueError("purge leaves fewer than two rows in a CSCV half-sample")
    return np.concatenate(pieces)


def _sample_sharpe(sample: np.ndarray) -> np.ndarray:
    return _sharpe_scorer(sample[None, :, :])(np.array([[0]]))[0]


def _custom_scores(
    metric: _Metric, blocks: np.ndarray, groups: np.ndarray, *, purge: int = 0
) -> np.ndarray:
    n_trials = blocks.shape[2]
    scores = np.empty((len(groups), n_trials))
    constant: set[int] = set()
    for i, group in enumerate(groups):
        sample = (
            _purged_sample(blocks, group, purge) if purge else blocks[group].reshape(-1, n_trials)
        )
        try:
            raw = metric(sample)
        except _ConstantHalf as exc:
            # Score the other groups too, so that every constant trial is named.
            constant.update(exc.positions.tolist())
            continue
        if np.shape(raw) != (n_trials,) or np.iscomplexobj(raw):
            raise ValueError("metric must return a vector of finite real scores, one per trial")
        try:
            scores[i] = raw
        except (TypeError, ValueError) as exc:
            raise ValueError("metric must return finite real scores") from exc
    if constant:
        raise _ConstantHalf(np.array(sorted(constant)))
    if not np.all(np.isfinite(scores)):
        raise ValueError("metric must return finite real scores")
    return scores


def _degradation(is_perf: np.ndarray, oos_perf: np.ndarray) -> tuple[float, float]:
    # Fit in rescaled coordinates so finite scores can be safely summed and squared.
    _, is_exponent = np.frexp(np.max(np.abs(is_perf)))
    _, oos_exponent = np.frexp(np.max(np.abs(oos_perf)))
    x = np.ldexp(is_perf, -is_exponent)
    y = np.ldexp(oos_perf, -oos_exponent)
    is_mean = float(np.mean(x))
    oos_mean = float(np.mean(y))
    if np.all(is_perf == is_perf[0]):
        return 0.0, float(np.ldexp(oos_mean, oos_exponent))

    x -= is_mean
    y -= oos_mean
    scaled_slope = (x @ y) / (x @ x)
    with np.errstate(over="ignore"):
        slope = float(np.ldexp(scaled_slope, oos_exponent - is_exponent))
        intercept = float(np.ldexp(oos_mean - scaled_slope * is_mean, oos_exponent))
    if not (isfinite(slope) and isfinite(intercept)):
        raise ValueError("metric scores produce an unrepresentable degradation fit")
    return slope, intercept


def cscv(
    returns: ArrayLike | pd.DataFrame | pd.Series,
    n_blocks: int = 16,
    metric: Literal["sharpe"] | _Metric = "sharpe",
    *,
    purge: int = 0,
) -> PBOResult:
    """Estimate the probability of backtest overfitting using CSCV.

    For each choice of half the blocks as in-sample (IS), select the trial
    with the highest IS score, breaking ties by lowest column position. Rank
    that trial out of sample (OOS) from worst to best, averaging ties. With
    ``N`` trials and OOS rank ``r``, compute ``w = r / (N + 1)`` and
    ``logit = ln(w / (1 - w))``. PBO is the fraction of splits where
    ``logit <= 0``, as in Bailey et al. (2017).

    Parameters
    ----------
    returns : array_like or pandas.DataFrame
        Periods by trials, with rows in chronological order and at least
        two trial columns. DataFrame column labels become trial names.
    n_blocks : int, default=16
        Even number of contiguous blocks, at least four and at most the
        number of periods. The oldest remainder rows are dropped.
    purge : int, default=0
        Bars excluded on each side of an IS/OOS boundary. Adjacent blocks
        in the same half remain contiguous. Each half must retain at least two bars.
    metric : str or callable, default="sharpe"
        "sharpe" uses the per-period mean divided by sample standard deviation
        (ddof=1). A callable receives the half-sample rows in chronological
        order and returns one finite real score per trial. Higher is better.

    Returns
    -------
    PBOResult
        Split-level arrays follow lexicographic order of the IS block choices.
        If the IS scores are all equal, the degradation fit is horizontal at
        the mean OOS score.

    Raises
    ------
    ValueError
        If inputs or metric scores are invalid, a trial is constant, or a
        half-sample has zero variance when using Sharpe. A pandas input with
        a ``DatetimeIndex`` or ``PeriodIndex`` whose labels repeat, are not
        in rising order, or are missing a date is refused as well.
    ConstantHalfError
        A subclass of ``ValueError``, when a trial is constant in a half-sample
        with the Sharpe metric. Its ``trials`` names every such trial.

    References
    ----------
    Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
    The probability of backtest overfitting. Journal of Computational Finance
    20(4), 39-69.
    """
    if not isinstance(n_blocks, (int, np.integer)) or n_blocks < 4 or n_blocks % 2:
        raise ValueError("n_blocks must be an even integer of at least 4")
    if isinstance(purge, bool) or not isinstance(purge, (int, np.integer)) or purge < 0:
        raise ValueError("purge must be a non-negative integer")
    purge = int(purge)
    n_blocks = int(n_blocks)
    refuse_disorder(returns)
    values = as_returns_2d(returns, min_obs=n_blocks)
    n_obs, n_trials = values.shape
    if n_trials < 2:
        raise ValueError("CSCV needs at least two trials to compare")
    rows_dropped = n_obs % n_blocks
    retained = values[rows_dropped:]
    # Scale before computing variance to avoid overflow for large returns.
    scale = np.max(np.abs(retained), axis=0)
    scaled = retained / np.where(scale == 0, 1.0, scale)
    if np.any(scaled.std(axis=0, ddof=1) <= SHARPE_REL_TOL * np.abs(scaled.mean(axis=0))):
        raise ValueError("each trial must vary over the retained periods")

    blocks = retained.reshape(n_blocks, -1, n_trials)
    score: Callable[[np.ndarray], np.ndarray]
    if callable(metric):
        score = partial(_custom_scores, metric, blocks, purge=purge)
    elif isinstance(metric, str) and metric == "sharpe":
        score = (
            partial(_custom_scores, _sample_sharpe, blocks, purge=purge)
            if purge
            else _sharpe_scorer(blocks)
        )
    else:
        raise ValueError("metric must be 'sharpe' or a callable")

    half = n_blocks // 2
    n_splits = comb(n_blocks, half)
    choices = combinations(range(n_blocks), half)
    is_best = np.empty(n_splits, dtype=np.intp)
    is_perf = np.empty(n_splits)
    oos_perf = np.empty(n_splits)
    logits = np.empty(n_splits)

    batch_size = 128
    constant: set[int] = set()
    for start in range(0, n_splits, batch_size):
        groups = np.asarray(list(islice(choices, batch_size)))
        rows = np.arange(len(groups))
        held_out = np.ones((len(groups), n_blocks), dtype=bool)
        held_out[rows[:, None], groups] = False
        complements = np.nonzero(held_out)[1].reshape(groups.shape)

        try:
            is_scores = score(groups)
        except _ConstantHalf as exc:
            constant.update(exc.positions.tolist())
        try:
            oos_scores = score(complements)
        except _ConstantHalf as exc:
            constant.update(exc.positions.tolist())
        if constant:
            # Go on only to find every constant trial, so that the message names all of them.
            continue
        winners = np.argmax(is_scores, axis=1)
        selected_oos = oos_scores[rows, winners]
        n_lower = np.count_nonzero(oos_scores < selected_oos[:, None], axis=1)
        n_equal = np.count_nonzero(oos_scores == selected_oos[:, None], axis=1)
        rank = n_lower + (n_equal + 1) / 2.0

        batch = slice(start, start + len(groups))
        is_best[batch] = winners
        is_perf[batch] = is_scores[rows, winners]
        oos_perf[batch] = selected_oos
        logits[batch] = np.log(rank / (n_trials + 1 - rank))

    trial_names = (
        returns.columns.tolist()
        if isinstance(returns, pd.DataFrame)
        else [f"trial_{i}" for i in range(n_trials)]
    )
    if constant:
        raise ConstantHalfError([trial_names[i] for i in sorted(constant)])
    slope, intercept = _degradation(is_perf, oos_perf)
    return PBOResult(
        pbo=float(np.mean(logits <= 0)),
        logits=logits,
        n_splits=n_splits,
        n_blocks=n_blocks,
        rows_dropped=rows_dropped,
        is_best=is_best,
        is_perf=is_perf,
        oos_perf=oos_perf,
        degradation_slope=slope,
        degradation_intercept=intercept,
        prob_oos_loss=float(np.mean(oos_perf < 0)),
        trial_names=trial_names,
    )
