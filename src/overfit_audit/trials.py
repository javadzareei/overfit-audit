"""Per-period trial Sharpes and estimates of the effective search size."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from overfit_audit._validation import as_returns_2d

__all__ = ["EffectiveTrials", "effective_n", "trial_sharpes"]


@dataclass(frozen=True)
class EffectiveTrials:
    """Effective and observed trial counts from a return matrix.

    Attributes
    ----------
    n_eff : float
        Effective number of independent trials.
    n_trials : int
        Number of columns in the return matrix.
    method : str
        Estimator used to obtain the effective count.
    labels : list of int or None
        One-based cluster labels in original column order for the cluster
        estimator.
    """

    n_eff: float
    n_trials: int
    method: str
    labels: list[int] | None

    def to_dict(self) -> dict[str, float | int | str | list[int] | None]:
        """Return a JSON-safe copy of the result.

        Returns
        -------
        dict
            The effective count, trial count, method, and cluster labels.
        """
        return asdict(self)


def _scaled_returns(returns: ArrayLike | pd.Series | pd.DataFrame) -> NDArray[np.float64]:
    values = as_returns_2d(returns)
    if np.any(np.all(values == values[0], axis=0)):
        raise ValueError("returns contain a constant trial column; supply varying trial returns")
    # Rescale by powers of two to avoid extreme variances and preserve nearby values.
    _, exponents = np.frexp(np.max(np.abs(values), axis=0))
    return np.ldexp(values, -exponents)


def trial_sharpes(returns: ArrayLike | pd.Series | pd.DataFrame) -> pd.Series:
    """Compute each trial's per-period mean divided by its sample standard deviation.

    Parameters
    ----------
    returns : array-like or pandas DataFrame
        Returns in chronological order, with one column per trial. A
        one-dimensional input represents one trial.

    Returns
    -------
    pandas Series
        Per-period Sharpe ratios indexed by the original DataFrame column
        labels or by generated names such as ``trial_0``.

    Notes
    -----
    Divide each column mean by its standard deviation with ``ddof=1``.

    References
    ----------
    Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe ratio efficient
    frontier. Journal of Risk 15(2), 3-44.
    """
    values = _scaled_returns(returns)
    names = (
        returns.columns
        if isinstance(returns, pd.DataFrame)
        else [f"trial_{i}" for i in range(values.shape[1])]
    )
    standard_deviations = (values - values[0]).std(axis=0, ddof=1)
    return pd.Series(values.mean(axis=0) / standard_deviations, index=names)


def effective_n(
    returns: ArrayLike | pd.Series | pd.DataFrame,
    method: Literal["eigen", "clusters"] = "eigen",
    threshold: float = 0.5,
) -> EffectiveTrials:
    """Estimate the effective number of trials from return correlations.

    Parameters
    ----------
    returns : array-like or pandas DataFrame
        Returns in chronological order, with one column per trial. A
        one-dimensional input represents one trial.
    method : {"eigen", "clusters"}, default "eigen"
        The eigenvalue participation ratio, or the complete-linkage cluster
        count.
    threshold : float, default 0.5
        Minimum within-cluster correlation in [-1, 1]. Used by "clusters".

    Returns
    -------
    EffectiveTrials
        The effective count in [1, N], where N is the number of trial columns.

    Notes
    -----
    For eigenvalues lambda of the trial correlation matrix, the participation
    ratio is ``sum(lambda)**2 / sum(lambda**2)``. The cluster method uses
    pairwise distance ``sqrt((1 - rho) / 2)`` for correlation rho and cuts the
    complete-linkage hierarchy at the distance corresponding to the threshold.

    The sample participation ratio is biased low unless the number of trials
    N is much smaller than the number of periods T. With independent trials,
    it is about 0.5 N when T = N = 250 and 0.2 N when T = 250 and N = 1000.
    A smaller trial count makes the deflated Sharpe ratio more optimistic.
    Use the raw trial count by default for deflation and treat this estimated
    count as a secondary diagnostic.

    References
    ----------
    Bailey, D. H. and Lopez de Prado, M. (2014). The deflated Sharpe ratio:
    correcting for selection bias, backtest overfitting and non-normality.
    Journal of Portfolio Management 40(5), 94-107.

    Bretherton, C. S. et al. (1999). The effective number of spatial degrees
    of freedom of a time-varying field. Journal of Climate 12(7), 1990-2009.

    Mantegna, R. N. (1999). Hierarchical structure in financial markets.
    European Physical Journal B 11, 193-197.
    """
    if method not in ("eigen", "clusters"):
        raise ValueError("method must be 'eigen' or 'clusters'")
    if method == "clusters" and not -1.0 <= threshold <= 1.0:
        raise ValueError("threshold must be a correlation in [-1, 1]")

    values = _scaled_returns(returns)
    n_trials = values.shape[1]
    if n_trials == 1:
        return EffectiveTrials(1.0, n_trials, method, [1] if method == "clusters" else None)

    correlation = np.corrcoef(values - values[0], rowvar=False)
    # Remove roundoff at the endpoints so perfect correlations survive a threshold of one.
    perfect = np.abs(correlation) >= 1.0 - 2.0 * np.finfo(np.float64).eps
    correlation[perfect] = np.sign(correlation[perfect])
    if method == "eigen":
        # For a correlation matrix, sum(lambda) is N and sum(lambda**2) is
        # the squared Frobenius norm.
        n_eff = n_trials**2 / np.sum(correlation**2)
        return EffectiveTrials(float(np.clip(n_eff, 1.0, n_trials)), n_trials, method, None)

    distances = squareform(np.sqrt((1.0 - correlation) / 2.0), checks=False)
    hierarchy = linkage(distances, method="complete")
    labels = fcluster(hierarchy, t=sqrt((1.0 - threshold) / 2.0), criterion="distance")
    return EffectiveTrials(float(len(np.unique(labels))), n_trials, method, labels.tolist())
