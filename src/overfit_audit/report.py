"""Single-call overfitting audit combining Sharpe, PBO, and bootstrap tests.

This module orchestrates the library's core diagnostics on a matrix of trial
returns: per-period Sharpe ratio, probabilistic Sharpe ratio (PSR), deflated
Sharpe ratio (DSR) under both raw and effective trial counts, probability of
backtest overfitting (PBO via CSCV), White's Reality Check, Hansen's SPA test,
and Romano-Wolf StepM.

References
----------
Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe ratio efficient
frontier. Journal of Risk 15(2), 3-44.

Bailey, D. H. and Lopez de Prado, M. (2014). The deflated Sharpe ratio:
correcting for selection bias, backtest overfitting and non-normality.
Journal of Portfolio Management 40(5), 94-107.

Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
The probability of backtest overfitting. Journal of Computational Finance
20(4), 39-69.

White, H. (2000). A reality check for data snooping. Econometrica 68(5),
1097-1126.

Hansen, P. R. (2005). A test for superior predictive ability. Journal of
Business and Economic Statistics 23(4), 365-380.

Romano, J. P. and Wolf, M. (2005). Stepwise multiple testing as formalized
data snooping. Econometrica 73(4), 1237-1282.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import asdict, dataclass
from typing import Any, TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from overfit_audit._json import _json_float
from overfit_audit._resample import as_rng
from overfit_audit._validation import as_returns_2d
from overfit_audit.bootstrap import (
    RealityCheckResult,
    SPAResult,
    StepMResult,
    reality_check,
    spa,
    stepm,
)
from overfit_audit.pbo import PBOResult, cscv
from overfit_audit.sharpe import (
    DeflatedSharpe,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)
from overfit_audit.trials import EffectiveTrials, effective_n, trial_sharpes

__all__ = ["SMALL_SAMPLE_T", "AuditReport", "audit"]

SMALL_SAMPLE_T: int = 30
"""Number of return periods below which ``audit`` warns about the bootstrap tests.

Reality Check, SPA and StepM are asymptotic. With fewer than this many periods
they reject a true null far more often than the nominal level (on pure noise,
about 10% for Reality Check and 20% for consistent SPA at T = 10 against a
nominal 5%). Below this length ``audit`` adds one sentence to its notes and
sets ``AuditReport.small_sample_warning``; it never refuses the input and never
changes a p-value.
"""

_Returns: TypeAlias = ArrayLike | pd.DataFrame | pd.Series
_Benchmark: TypeAlias = ArrayLike | pd.Series
_Seed: TypeAlias = int | np.random.Generator | None


def _json_label(label: Hashable) -> Any:
    if isinstance(label, np.generic):
        label = label.item()
    if isinstance(label, bool):
        return label
    if isinstance(label, int):
        return label
    if isinstance(label, (float, np.floating)):
        return _json_float(float(label))
    if isinstance(label, str):
        return label
    if isinstance(label, tuple):
        return [_json_label(part) for part in label]
    return str(label)


def _escape_md(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _resolve_selected(
    returns: _Returns,
    trial_names: list[Hashable],
    sharpe_values: np.ndarray,
    selected: Hashable | int | None,
) -> tuple[int, Hashable]:
    n_cols = len(trial_names)
    if selected is None:
        idx = int(np.argmax(sharpe_values))
        return idx, trial_names[idx]

    if isinstance(selected, (int, np.integer)) and not isinstance(selected, (bool, np.bool_)):
        idx = int(selected)
        if 0 <= idx < n_cols:
            return idx, trial_names[idx]
        raise ValueError(f"selected index {idx} is out of range for {n_cols} trial(s)")

    if isinstance(returns, pd.DataFrame):
        matches = [
            i
            for i, name in enumerate(trial_names)
            if type(name) is type(selected) and name == selected
        ]
        if not matches:
            matches = [i for i, name in enumerate(trial_names) if name == selected]
        if len(matches) == 1:
            idx = matches[0]
            return idx, trial_names[idx]
        if len(matches) > 1:
            raise ValueError(
                f"selected column {selected!r} appears multiple times; "
                "use unique column names or pass a column index"
            )
        raise ValueError(f"selected trial {selected!r} not found in returns columns")

    matches = [i for i, name in enumerate(trial_names) if name == selected]
    if len(matches) == 1:
        idx = matches[0]
        return idx, trial_names[idx]
    raise ValueError(
        f"selected trial {selected!r} not found; pass an integer index in [0, {n_cols - 1}] "
        "or a generated name such as 'trial_0'"
    )


def _small_sample_warning(n_obs: int) -> str | None:
    if n_obs >= SMALL_SAMPLE_T:
        return None
    return (
        f"With only {n_obs} periods (fewer than {SMALL_SAMPLE_T}), the Reality Check, SPA and "
        "StepM p-values are unreliable: these tests reject a true null far more often than the "
        "nominal level at this length."
    )


def _build_notes(
    *,
    n_obs: int,
    n_observed_trials: int,
    n_trials: int,
    sharpe: float,
    dsr: DeflatedSharpe,
    scaled_n_eff: float,
    dsr_effective: DeflatedSharpe,
    pbo_result: PBOResult | None,
    pbo_note: str | None,
    rc_result: RealityCheckResult,
    spa_result: SPAResult,
    stepm_result: StepMResult,
    small_sample_warning: str | None,
) -> list[str]:
    notes: list[str] = []

    if dsr.probability < 0.95:
        notes.append(
            f"DSR {dsr.probability:.2f} < 0.95: the selected Sharpe ratio ({sharpe:.4f}) is not "
            f"distinguishable from the best of {n_trials} no-skill trials "
            f"(SR_0 = {dsr.sr0:.4f})."
        )
    else:
        notes.append(
            f"DSR {dsr.probability:.2f} >= 0.95: the selected Sharpe ratio ({sharpe:.4f}) "
            f"exceeds the expected best of {n_trials} no-skill trials "
            f"(SR_0 = {dsr.sr0:.4f})."
        )

    if n_observed_trials > 1 and n_observed_trials * 10 > n_obs:
        notes.append(
            f"Effective-N DSR ({dsr_effective.probability:.2f} at N_eff = {scaled_n_eff:.2f}) "
            f"is optimistic when N ({n_observed_trials}) is not much smaller than T ({n_obs}); "
            f"treat the raw n_trials ({n_trials}) DSR as the primary figure."
        )

    if pbo_result is None:
        if pbo_note is not None:
            notes.append(pbo_note)
    elif pbo_result.pbo >= 0.50:
        notes.append(
            f"PBO {pbo_result.pbo:.2f} >= 0.50: the in-sample winner ranked at or below the "
            f"out-of-sample median in {pbo_result.pbo:.0%} of CSCV splits "
            f"(prob. OOS loss = {pbo_result.prob_oos_loss:.2f})."
        )
    elif pbo_result.pbo >= 0.20:
        notes.append(
            f"PBO {pbo_result.pbo:.2f}: the in-sample winner ranked at or below the "
            f"out-of-sample median in {pbo_result.pbo:.0%} of CSCV splits "
            f"(prob. OOS loss = {pbo_result.prob_oos_loss:.2f})."
        )
    else:
        notes.append(
            f"PBO {pbo_result.pbo:.2f} < 0.20: the in-sample winner ranked above the "
            f"out-of-sample median in {1.0 - pbo_result.pbo:.0%} of CSCV splits "
            f"(prob. OOS loss = {pbo_result.prob_oos_loss:.2f})."
        )

    rc_p = rc_result.p_value
    spa_p = spa_result.p_consistent
    if rc_p < 0.05 and spa_p < 0.05:
        notes.append(
            f"Reality Check (p = {rc_p:.3f}) and consistent SPA (p = {spa_p:.3f}) both reject "
            "the no-outperformance null at the 5% level."
        )
    elif spa_p < 0.05:
        notes.append(
            f"Consistent SPA rejects the no-outperformance null at the 5% level "
            f"(p = {spa_p:.3f}), whereas Reality Check does not (p = {rc_p:.3f})."
        )
    elif rc_p < 0.05:
        notes.append(
            f"Reality Check rejects the no-outperformance null at the 5% level "
            f"(p = {rc_p:.3f}), whereas consistent SPA does not (p = {spa_p:.3f})."
        )
    else:
        notes.append(
            f"Reality Check (p = {rc_p:.3f}) and consistent SPA (p = {spa_p:.3f}) do not reject "
            "the no-outperformance null at the 5% level."
        )

    survivors = stepm_result.superior_trials
    if survivors:
        shown = ", ".join(str(name) for name in survivors[:5])
        suffix = f" (+{len(survivors) - 5} more)" if len(survivors) > 5 else ""
        notes.append(
            f"StepM (alpha = {stepm_result.alpha:.2f}) identified {len(survivors)} trial(s) "
            f"beating the benchmark: {shown}{suffix}."
        )
    else:
        notes.append(
            f"StepM (alpha = {stepm_result.alpha:.2f}) identified no trials beating the benchmark."
        )

    if small_sample_warning is not None:
        notes.append(small_sample_warning)

    return notes


@dataclass(frozen=True)
class AuditReport:
    """Combined overfitting audit report for a strategy search.

    Attributes
    ----------
    selected : Hashable
        Name of the audited trial.
    n_obs : int
        Number of return periods ``T``.
    n_observed_trials : int
        Number of trial columns supplied ``N``.
    n_trials : int
        Total number of trials evaluated (may exceed ``n_observed_trials``).
    sharpe : float
        Per-period Sharpe ratio of ``selected``.
    psr : float
        Probabilistic Sharpe ratio of ``selected`` against a zero benchmark.
    dsr : DeflatedSharpe
        Primary deflated Sharpe ratio computed with raw ``n_trials``.
    effective_trials : EffectiveTrials
        Eigenvalue participation-ratio estimate of effective trials on the
        supplied return matrix.
    scaled_n_eff : float
        Effective trial count scaled by ``n_trials / n_observed_trials`` when
        ``n_trials > n_observed_trials``.
    dsr_effective : DeflatedSharpe
        Secondary deflated Sharpe ratio computed with ``scaled_n_eff``.
        Optimistic when ``n_observed_trials`` is not much smaller than ``n_obs``.
    pbo : PBOResult or None
        CSCV probability of backtest overfitting, or ``None`` if skipped.
    pbo_note : str or None
        Explanation when PBO was skipped, otherwise ``None``.
    reality_check : RealityCheckResult
        White's Reality Check result.
    spa : SPAResult
        Hansen's SPA test result.
    stepm : StepMResult
        Romano-Wolf StepM result.
    notes : list of str
        Short plain-language summary notes derived from the primary metrics.
    small_sample_warning : str or None
        Sentence saying that the Reality Check, SPA and StepM p-values are
        unreliable, set when ``n_obs < SMALL_SAMPLE_T``; otherwise ``None``.
        The same sentence is the last entry of ``notes``.
    """

    selected: Hashable
    n_obs: int
    n_observed_trials: int
    n_trials: int
    sharpe: float
    psr: float
    dsr: DeflatedSharpe
    effective_trials: EffectiveTrials
    scaled_n_eff: float
    dsr_effective: DeflatedSharpe
    pbo: PBOResult | None
    pbo_note: str | None
    reality_check: RealityCheckResult
    spa: SPAResult
    stepm: StepMResult
    notes: list[str]
    small_sample_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full audit report to a JSON-safe dictionary.

        Returns
        -------
        dict
            JSON-safe mapping containing all summary numbers and sub-results.
        """
        return {
            "selected": _json_label(self.selected),
            "n_obs": self.n_obs,
            "n_observed_trials": self.n_observed_trials,
            "n_trials": self.n_trials,
            "sharpe": self.sharpe,
            "psr": self.psr,
            "dsr": asdict(self.dsr),
            "effective_trials": self.effective_trials.to_dict(),
            "scaled_n_eff": self.scaled_n_eff,
            "dsr_effective": asdict(self.dsr_effective),
            "pbo": self.pbo.to_dict() if self.pbo is not None else None,
            "pbo_note": self.pbo_note,
            "reality_check": self.reality_check.to_dict(),
            "spa": self.spa.to_dict(),
            "stepm": self.stepm.to_dict(),
            "notes": list(self.notes),
            "small_sample_warning": self.small_sample_warning,
        }

    def to_markdown(self) -> str:
        """Render the audit report as one Markdown table plus plain-language notes.

        Returns
        -------
        str
            Markdown summary containing the metrics table and factual notes.
        """
        if self.pbo is not None:
            pbo_val = f"{self.pbo.pbo:.4f}"
            pbo_detail = (
                f"{self.pbo.n_blocks} blocks, {self.pbo.n_splits} splits, "
                f"prob. OOS loss = {self.pbo.prob_oos_loss:.4f}"
            )
            if self.pbo.rows_dropped:
                pbo_detail += f", oldest rows dropped = {self.pbo.rows_dropped}"
        else:
            pbo_val = "skipped"
            pbo_detail = self.pbo_note or "skipped"

        survivors = self.stepm.superior_trials
        if survivors:
            shown = ", ".join(_escape_md(str(name)) for name in survivors[:5])
            suffix = f" (+{len(survivors) - 5} more)" if len(survivors) > 5 else ""
            stepm_val = f"{len(survivors)}"
            stepm_detail = f"alpha = {self.stepm.alpha:.2f}; {shown}{suffix}"
        else:
            stepm_val = "0"
            stepm_detail = f"alpha = {self.stepm.alpha:.2f}; none"

        rows = [
            (
                "Selected trial",
                _escape_md(str(self.selected)),
                f"T = {self.n_obs}, observed N = {self.n_observed_trials}, "
                f"total n_trials = {self.n_trials}",
            ),
            ("Per-period Sharpe", f"{self.sharpe:.4f}", "Selected trial mean / sd (ddof=1)"),
            ("PSR(0)", f"{self.psr:.4f}", "Prob. true per-period Sharpe > 0"),
            (
                f"DSR (n_trials={self.n_trials})",
                f"{self.dsr.probability:.4f}",
                f"Primary; SR_0 = {self.dsr.sr0:.4f}",
            ),
            (
                f"DSR (effective N={self.scaled_n_eff:.2f})",
                f"{self.dsr_effective.probability:.4f}",
                f"Secondary (optimistic when N is not much smaller than T); "
                f"SR_0 = {self.dsr_effective.sr0:.4f}",
            ),
            ("PBO (CSCV)", pbo_val, _escape_md(pbo_detail)),
            (
                "Reality Check p-value",
                f"{self.reality_check.p_value:.4f}",
                f"stat = {self.reality_check.statistic:.4f}, "
                f"n_boot = {self.reality_check.n_boot}, "
                f"mean_block = {self.reality_check.mean_block:.2f}",
            ),
            (
                "SPA p-values (lower / consistent / upper)",
                f"{self.spa.p_lower:.4f} / {self.spa.p_consistent:.4f} / {self.spa.p_upper:.4f}",
                f"stat = {self.spa.statistic:.4f}",
            ),
            ("StepM survivors", stepm_val, stepm_detail),
        ]

        lines = [
            "| Check | Value | Details |",
            "| --- | --- | --- |",
        ]
        for check, value, details in rows:
            lines.append(f"| {check} | {value} | {details} |")

        if self.notes:
            lines.append("")
            for note in self.notes:
                lines.append(f"- {note}")

        return "\n".join(lines)


def audit(
    returns: _Returns,
    selected: Hashable | int | None = None,
    benchmark: _Benchmark = 0.0,
    n_trials: int | None = None,
    n_boot: int = 2000,
    pbo_blocks: int = 16,
    seed: _Seed = 0,
    *,
    hac_lags: int = 0,
) -> AuditReport:
    """Run an end-to-end overfitting audit on a matrix of trial returns.

    Computes the selected trial's per-period Sharpe ratio, PSR(0), DSR with raw
    ``n_trials`` (primary) and scaled eigenvalue effective N (secondary),
    CSCV PBO (when ``T >= 4 * pbo_blocks`` and ``N >= 2``), White's Reality
    Check, Hansen's SPA test, and Romano-Wolf StepM.

    Parameters
    ----------
    returns : array-like, pandas.Series, or pandas.DataFrame
        Per-period returns in chronological order, shape ``(T, N)`` (or ``(T,)``
        for one trial). DataFrame column labels are preserved as trial names.
    selected : Hashable or int, optional
        Zero-based column position for integer values, even when the
        DataFrame has integer labels. Other values select by column label.
        Defaults to the column with the highest per-period Sharpe ratio (ties
        broken by lowest column index).
    benchmark : float or array-like, default 0.0
        Per-period benchmark return passed to Reality Check, SPA, and StepM
        (scalar or length-``T`` series).
    n_trials : int, optional
        Total number of trials tried during the search, including variants whose
        returns were discarded. Defaults to the number of supplied columns ``N``
        and must satisfy ``n_trials >= N``.
    n_boot : int, default 2000
        Number of stationary-bootstrap replications for Reality Check, SPA, and
        StepM.
    pbo_blocks : int, default 16
        Even integer >= 4 specifying the number of CSCV blocks. PBO is skipped
        with a note when ``T < 4 * pbo_blocks`` or ``N < 2``.
    hac_lags : int, default 0
        Positive lags select Newey-West standard errors for PSR and both DSR
        probabilities. Zero keeps the IID calculation.
    seed : int or numpy.random.Generator or None, default 0
        Seed or generator controlling the stationary-bootstrap draws.

    Returns
    -------
    AuditReport
        Frozen dataclass with all sub-results, ``to_markdown()``, and
        ``to_dict()``.

    Raises
    ------
    ValueError
        If inputs are invalid, ``n_trials < N``, ``pbo_blocks`` is not an even
        integer >= 4, ``selected`` does not match any trial, or ``N == 1`` with
        ``n_trials > 1`` (cross-trial Sharpe variance cannot be estimated from
        one column).

    Notes
    -----
    All Sharpe ratios are per period and never annualised. The primary DSR uses
    raw ``n_trials``. The secondary DSR uses ``effective_n(method="eigen")``
    scaled by ``n_trials / N`` when ``n_trials > N``. That count is corrected
    for the small-sample bias of sample correlations but is still noisy when
    ``N`` is not much smaller than ``T``, so the secondary DSR is a diagnostic.

    Reality Check, SPA and StepM are asymptotic and reject a true null far
    more often than the nominal level in short samples. When
    ``T < SMALL_SAMPLE_T`` (30) the report adds a sentence saying that their
    p-values are unreliable and sets ``small_sample_warning``; the input is
    not refused and no p-value is changed.

    References
    ----------
    Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe ratio efficient
    frontier. Journal of Risk 15(2), 3-44.

    Bailey, D. H. and Lopez de Prado, M. (2014). The deflated Sharpe ratio:
    correcting for selection bias, backtest overfitting and non-normality.
    Journal of Portfolio Management 40(5), 94-107.

    Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
    The probability of backtest overfitting. Journal of Computational Finance
    20(4), 39-69.

    White, H. (2000). A reality check for data snooping. Econometrica 68(5),
    1097-1126.

    Hansen, P. R. (2005). A test for superior predictive ability. Journal of
    Business and Economic Statistics 23(4), 365-380.

    Romano, J. P. and Wolf, M. (2005). Stepwise multiple testing as formalized
    data snooping. Econometrica 73(4), 1237-1282.
    """
    if (
        isinstance(pbo_blocks, (bool, np.bool_))
        or not isinstance(pbo_blocks, (int, np.integer))
        or pbo_blocks < 4
        or pbo_blocks % 2 != 0
    ):
        raise ValueError("pbo_blocks must be an even integer of at least 4")
    pbo_blocks_int = int(pbo_blocks)

    values = as_returns_2d(returns, min_obs=3)
    n_obs, n_cols = values.shape

    if n_trials is None:
        total_trials = n_cols
    else:
        if (
            isinstance(n_trials, (bool, np.bool_))
            or not isinstance(n_trials, (int, np.integer))
            or int(n_trials) < n_cols
        ):
            raise ValueError(
                f"n_trials must be an integer >= the number of columns ({n_cols}), "
                f"got {n_trials!r}"
            )
        total_trials = int(n_trials)

    if n_cols == 1 and total_trials > 1:
        raise ValueError(
            "cannot estimate cross-trial Sharpe variance from 1 column when n_trials > 1; "
            "supply at least two trial columns or call sharpe.deflated_sharpe_ratio with "
            "sr_variance"
        )

    sharpe_series = trial_sharpes(returns)
    trial_names: list[Hashable] = list(sharpe_series.index)
    sharpe_arr = sharpe_series.to_numpy(dtype=np.float64)

    selected_idx, selected_name = _resolve_selected(returns, trial_names, sharpe_arr, selected)
    selected_returns = values[:, selected_idx]
    selected_sharpe = float(sharpe_arr[selected_idx])

    psr = probabilistic_sharpe_ratio(selected_returns, hac_lags=hac_lags)
    eff = effective_n(returns, method="eigen")
    scaled_n_eff = float(eff.n_eff * (total_trials / n_cols))

    if n_cols == 1:
        dsr_raw = deflated_sharpe_ratio(
            selected_returns, n_trials=1, sr_variance=0.0, hac_lags=hac_lags
        )
        dsr_eff = dsr_raw
    else:
        dsr_raw = deflated_sharpe_ratio(
            selected_returns, n_trials=total_trials, trial_sharpes=sharpe_arr, hac_lags=hac_lags
        )
        dsr_eff = deflated_sharpe_ratio(
            selected_returns, n_trials=scaled_n_eff, trial_sharpes=sharpe_arr, hac_lags=hac_lags
        )

    pbo_result: PBOResult | None = None
    pbo_note: str | None = None
    if n_cols < 2 or n_obs < 4 * pbo_blocks_int:
        reasons: list[str] = []
        if n_cols < 2:
            reasons.append(f"need at least 2 trials (got {n_cols})")
        if n_obs < 4 * pbo_blocks_int:
            reasons.append(
                f"need at least {4 * pbo_blocks_int} periods for {pbo_blocks_int} blocks "
                f"(got {n_obs})"
            )
        pbo_note = f"PBO skipped: {'; '.join(reasons)}."
    else:
        pbo_result = cscv(returns, n_blocks=pbo_blocks_int)

    rng = as_rng(seed)
    rc_result = reality_check(returns, benchmark=benchmark, n_boot=n_boot, seed=rng)
    spa_result = spa(
        returns,
        benchmark=benchmark,
        n_boot=n_boot,
        mean_block=rc_result.mean_block,
        seed=rng,
    )
    stepm_result = stepm(
        returns,
        benchmark=benchmark,
        alpha=0.05,
        n_boot=n_boot,
        mean_block=rc_result.mean_block,
        seed=rng,
    )

    small_sample_warning = _small_sample_warning(n_obs)
    notes = _build_notes(
        n_obs=n_obs,
        n_observed_trials=n_cols,
        n_trials=total_trials,
        sharpe=selected_sharpe,
        dsr=dsr_raw,
        scaled_n_eff=scaled_n_eff,
        dsr_effective=dsr_eff,
        pbo_result=pbo_result,
        pbo_note=pbo_note,
        rc_result=rc_result,
        spa_result=spa_result,
        stepm_result=stepm_result,
        small_sample_warning=small_sample_warning,
    )

    if hac_lags:
        unit = "lag" if hac_lags == 1 else "lags"
        notes.append(f"PSR and both DSRs use Newey-West HAC (Bartlett, {hac_lags} {unit}).")

    return AuditReport(
        selected=selected_name,
        n_obs=n_obs,
        n_observed_trials=n_cols,
        n_trials=total_trials,
        sharpe=selected_sharpe,
        psr=psr,
        dsr=dsr_raw,
        effective_trials=eff,
        scaled_n_eff=scaled_n_eff,
        dsr_effective=dsr_eff,
        pbo=pbo_result,
        pbo_note=pbo_note,
        reality_check=rc_result,
        spa=spa_result,
        stepm=stepm_result,
        notes=notes,
        small_sample_warning=small_sample_warning,
    )
