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

import hashlib
import json
import platform
import warnings
from collections.abc import Hashable
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
import pandas as pd
import scipy
from numpy.typing import ArrayLike

from overfit_audit._explain import _constant_half_note, explain
from overfit_audit._json import _json_float
from overfit_audit._resample import as_rng
from overfit_audit._table import _names
from overfit_audit._validation import (
    as_returns_2d,
    looks_like_levels,
    on_its_side,
    refuse_disorder,
)
from overfit_audit.bootstrap import (
    RealityCheckResult,
    SPAResult,
    StepMResult,
    reality_check,
    spa,
    stepm,
)
from overfit_audit.concentration import ProfitConcentration, profit_concentration
from overfit_audit.pbo import ConstantHalfError, PBOResult, cscv
from overfit_audit.sharpe import (
    DeflatedSharpe,
    SharpeDifference,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    sharpe_difference,
)
from overfit_audit.trials import EffectiveTrials, effective_n, trial_sharpes

__all__ = ["CAREFUL_BOOTSTRAP_T", "SMALL_SAMPLE_T", "AuditReport", "audit"]

SMALL_SAMPLE_T: int = 30
"""Number of return periods below which ``audit`` warns about the bootstrap tests.

Reality Check, SPA and StepM are asymptotic. With fewer than this many periods
they reject a true null far more often than the nominal level (on pure noise,
about 10% for Reality Check and 20% for consistent SPA at T = 10 against a
nominal 5%). Below this length ``audit`` adds one sentence to its notes and
sets ``AuditReport.small_sample_warning``; it never refuses the input and never
changes a p-value.
"""

CAREFUL_BOOTSTRAP_T: int = 120
"""Number of return periods below which ``audit`` points to ``studentize="resample"``.

From ``SMALL_SAMPLE_T`` up to this length, SPA and StepM with the default
``studentize="sample"`` still find skill in searches without any more often than
the nominal 5%. In ``docs/false-alarms.md``, SPA at T = 60 did so in about 11%
of searches over 50 independent variants and 27% over 50 autocorrelated ones;
with 5 variants the rates were 7.6% and 15.2%. There the report, its notes and
``explain()`` add one sentence that names the option; it never changes a p-value.
"""

_Studentize: TypeAlias = Literal["sample", "resample"]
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


def _refuse_levels(returns: _Returns, matrix: np.ndarray) -> None:
    """Refuse account values and prices: their trend would pass every check, even on noise."""
    names = (
        returns.columns
        if isinstance(returns, pd.DataFrame)
        else [f"trial_{i}" for i in range(matrix.shape[1])]
    )
    levels = [
        name for name, column in zip(names, matrix.T, strict=True) if looks_like_levels(column)
    ]
    if levels:
        raise ValueError(
            f"column(s) {_names(levels)} look like account values or prices, not returns; the "
            "checks would mistake even noise for a triumph. Turn them into returns first, in "
            "pandas with equity.pct_change().iloc[1:] (add the starting capital before that if "
            "they are a running profit). If they really are returns, pass values=\"returns\""
        )


def _fingerprint(numbers: np.ndarray, names: list[str]) -> str:
    """SHA-256 of the names and the exact 64-bit numbers, the same on every computer."""
    digest = hashlib.sha256(json.dumps([names, *numbers.shape]).encode("ascii"))
    # Adding 0.0 turns -0.0 into 0.0: the two are equal but have different bytes.
    digest.update(np.asarray(numbers + 0.0, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def _date_range(returns: _Returns) -> tuple[str | None, str | None]:
    if not isinstance(returns, (pd.DataFrame, pd.Series)):
        return None, None
    index = returns.index
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans:
        return None, None
    ends = [index[0], index[-1]]
    if all(end == end.normalize() for end in ends):
        return str(ends[0].date()), str(ends[1].date())
    return str(ends[0]), str(ends[1])


def _made_with(
    returns: _Returns,
    matrix: np.ndarray,
    trial_names: list[Hashable],
    *,
    benchmark: _Benchmark,
    n_boot: int,
    pbo_blocks: int,
    seed: _Seed,
    sr_variance: float | None,
    studentize: _Studentize,
) -> dict[str, Any]:
    from overfit_audit import __version__  # the package imports this module first

    benchmark_used: dict[str, Any]
    if np.ndim(benchmark) == 0:
        benchmark_used = {"kind": "constant", "value": float(np.asarray(benchmark))}
    else:
        series = np.asarray(benchmark, dtype=np.float64).ravel()
        benchmark_used = {"kind": "series", "sha256": _fingerprint(series, [])}
    if sr_variance is not None:
        variance_from = "given"
    else:
        variance_from = "from the columns" if len(trial_names) > 1 else "not needed"
    first, last = _date_range(returns)
    return {
        "overfit_audit": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "seed": int(seed) if isinstance(seed, (int, np.integer)) else None,
        "n_boot": int(n_boot),
        "pbo_blocks": pbo_blocks,
        "studentize": studentize,
        "benchmark": benchmark_used,
        "sr_variance": variance_from,
        "table": {
            "rows": matrix.shape[0],
            "columns": matrix.shape[1],
            "first": first,
            "last": last,
            "sha256": _fingerprint(matrix, [str(name) for name in trial_names]),
        },
    }


def _made_with_line(made_with: dict[str, Any]) -> str:
    seed = made_with["seed"]
    draws = (
        "no seed to write down, so the run cannot be repeated exactly"
        if seed is None
        else f"seed {seed}"
    )
    benchmark = made_with["benchmark"]
    against = (
        f"benchmark {benchmark['value']:g}"
        if benchmark["kind"] == "constant"
        else f"benchmark series {benchmark['sha256'][:12]}"
    )
    table = made_with["table"]
    span = "" if table["first"] is None else f" from {table['first']} to {table['last']}"
    return (
        f"Made with overfit-audit {made_with['overfit_audit']} (Python {made_with['python']}, "
        f"NumPy {made_with['numpy']}, SciPy {made_with['scipy']}, pandas {made_with['pandas']}); "
        f"{draws}; {against}; variance of the Sharpe ratios: {made_with['sr_variance']}; "
        f"table of {table['rows']} rows and {table['columns']} column(s){_escape_md(span)}, "
        f"SHA-256 {table['sha256'][:12]}."
    )


def _small_sample_warning(n_obs: int) -> str | None:
    if n_obs >= SMALL_SAMPLE_T:
        return None
    return (
        f"With only {n_obs} periods (fewer than {SMALL_SAMPLE_T}), the Reality Check, SPA and "
        "StepM p-values are unreliable: these tests reject a true null far more often than the "
        "nominal level at this length."
    )


def _careful_bootstrap_note(n_obs: int, studentize: _Studentize) -> str | None:
    if studentize != "sample" or not SMALL_SAMPLE_T <= n_obs < CAREFUL_BOOTSTRAP_T:
        return None
    return (
        f"With {n_obs} periods (fewer than {CAREFUL_BOOTSTRAP_T}), SPA and StepM find skill in "
        'searches without any too often; studentize="resample" (on the command line '
        "--studentize resample) makes them more careful."
    )


def _benchmark_note(comparison: SharpeDifference, n_trials: int) -> str:
    direction = "above" if comparison.difference >= 0.0 else "below"
    note = (
        f"The selected Sharpe ratio is {abs(comparison.difference):.4f} per period {direction} the "
        f"benchmark's ({comparison.sharpe_benchmark:.4f}); the two-sided p-value for equal Sharpe "
        f"ratios is {comparison.p_value:.3f}."
    )
    if n_trials > 1:
        note += (
            f" It takes the selected trial as the only one tried and does not count the search "
            f"over {n_trials}."
        )
    return note


def _concentration_note(result: ProfitConcentration) -> str | None:
    if result.periods_to_zero is None:
        return None
    best = "best period" if result.periods_to_zero == 1 else f"best {result.periods_to_zero}"
    active = (
        "" if result.n_active == result.n_obs else f" on the {result.n_active} active periods"
    )
    return (
        f"Take away the {best} of {result.n_obs} periods and the selected trial has no profit "
        f"left; for normally distributed returns with the same mean and standard deviation"
        f"{active} it takes {result.normal_periods_to_zero}."
    )


def _build_notes(
    *,
    n_obs: int,
    n_trials: int,
    sharpe: float,
    dsr: DeflatedSharpe,
    pbo_result: PBOResult | None,
    pbo_note: str | None,
    rc_result: RealityCheckResult,
    spa_result: SPAResult,
    stepm_result: StepMResult,
    concentration_note: str | None,
    benchmark_note: str | None,
    small_sample_warning: str | None,
    careful_bootstrap_note: str | None = None,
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

    if concentration_note is not None:
        notes.append(concentration_note)

    if benchmark_note is not None:
        notes.append(benchmark_note)

    if small_sample_warning is not None:
        notes.append(small_sample_warning)

    if careful_bootstrap_note is not None:
        notes.append(careful_bootstrap_note)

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
        Optimistic when the trials are related, because the spread of their
        Sharpe ratios already reflects that and the smaller count lowers the
        bar a second time.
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
    sharpe_vs_benchmark : SharpeDifference or None
        Test of ``selected`` against the Sharpe ratio of the benchmark series, from
        :func:`overfit_audit.sharpe.sharpe_difference`. ``None`` when the benchmark
        is a single number, or when the test is not possible; ``notes`` then says
        why. It does not correct for the search.
    profit_concentration : ProfitConcentration or None
        How many of the best periods of ``selected`` hold its whole profit, from
        :func:`overfit_audit.concentration.profit_concentration`. It describes the
        returns and is not a test. Always set by :func:`audit`.
    studentize : {"sample", "resample"}
        How SPA and StepM studentized their statistics, as passed to
        :func:`audit`.
    made_with : dict or None
        What is needed to run the audit again: the versions of overfit-audit,
        Python, NumPy, SciPy and pandas, the settings, and the size, the dates and
        a SHA-256 fingerprint of the table. ``"seed"`` is ``None`` for a generator
        and for ``seed=None``; that run cannot be repeated exactly. Always set by
        :func:`audit`.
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
    sharpe_vs_benchmark: SharpeDifference | None = None
    profit_concentration: ProfitConcentration | None = None
    studentize: _Studentize = "sample"
    made_with: dict[str, Any] | None = None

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
            "studentize": self.studentize,
            "notes": list(self.notes),
            "small_sample_warning": self.small_sample_warning,
            "sharpe_vs_benchmark": (
                self.sharpe_vs_benchmark.to_dict() if self.sharpe_vs_benchmark is not None else None
            ),
            "profit_concentration": (
                self.profit_concentration.to_dict()
                if self.profit_concentration is not None
                else None
            ),
            "made_with": deepcopy(self.made_with),
        }

    def explain(self, *, periods_per_year: float | None = None) -> str:
        """Explain the result in plain words, with its limits.

        The text starts with one of four results: "this could be luck" (the
        primary DSR is below 0.95), "the checks disagree" (it is not, but PBO is
        at least 50 % or the consistent SPA p-value at least 0.05), "luck in the
        search is an unlikely explanation" (every bar is met) or "too little data
        to judge" (``small_sample_warning`` is set). PBO, SPA and StepM are left
        out when ``n_trials`` exceeds the supplied columns, because they did not
        see the whole search.

        Parameters
        ----------
        periods_per_year : float, optional
            Also show Sharpe ratios multiplied by the square root of this number,
            for example 252 for daily returns of a stock strategy.

        Returns
        -------
        str
            Plain text, at most 88 characters wide unless names are long.
        """
        return explain(self, periods_per_year=periods_per_year)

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
        spa_detail = f"stat = {self.spa.statistic:.4f}"
        if self.studentize == "resample":
            # Said only for the option, so the default table stays as earlier versions wrote it.
            spa_detail += "; studentized in each resample"
            stepm_detail = f"studentized in each resample; {stepm_detail}"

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
                f"Secondary (optimistic when the trials are related); "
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
                spa_detail,
            ),
            ("StepM survivors", stepm_val, stepm_detail),
        ]
        profit = self.profit_concentration
        if profit is not None:
            if profit.periods_to_zero is None:
                profit_val, profit_detail = "none", "The returns do not add up to a profit"
            else:
                profit_val = f"{profit.periods_to_zero} of {profit.n_obs}"
                profit_detail = (
                    f"Normal returns with the same mean and sd on {profit.n_active} active "
                    f"periods: {profit.normal_periods_to_zero}; "
                    f"without the best {profit.n_best} the total return is "
                    f"{profit.total_without_best:.4f} instead of {profit.total:.4f}"
                )
            rows.append(("Best periods holding the whole profit", profit_val, profit_detail))
        if self.sharpe_vs_benchmark is not None:
            rows.append(
                (
                    "Sharpe minus benchmark Sharpe",
                    f"{self.sharpe_vs_benchmark.difference:.4f}",
                    f"p = {self.sharpe_vs_benchmark.p_value:.4f} (two-sided, one comparison), "
                    f"benchmark Sharpe = {self.sharpe_vs_benchmark.sharpe_benchmark:.4f}",
                )
            )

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

        if self.made_with is not None:
            lines.extend(["", _made_with_line(self.made_with)])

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
    sr_variance: float | None = None,
    values: Literal["returns"] | None = None,
    studentize: _Studentize = "sample",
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
        A table that looks like it has trials in its rows gets a ``UserWarning``.
    selected : Hashable or int, optional
        Zero-based column position for integer values, even when the
        DataFrame has integer labels. Other values select by column label.
        Defaults to the column with the highest per-period Sharpe ratio (ties
        broken by lowest column index).
    benchmark : float or array-like, default 0.0
        Per-period benchmark return passed to Reality Check, SPA, and StepM
        (scalar or length-``T`` series). With a series, the report also tests the
        selected trial's Sharpe ratio against the benchmark's.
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
    seed : int or numpy.random.Generator or None, default 0
        Seed or generator controlling the stationary-bootstrap draws.
    sr_variance : float, optional
        Variance of the per-period Sharpe ratios across the full search.
        Required when ``n_trials`` exceeds the supplied column count.
        Used for both DSR estimates when supplied.
    values : {"returns"}, optional
        By default, columns that look like account values or prices instead of
        returns are refused, because the checks would mistake even noise for a
        triumph. ``"returns"`` states that the numbers are returns and turns
        that check off, for example for returns over overlapping periods.
    studentize : {"sample", "resample"}, default "sample"
        Passed to :func:`overfit_audit.bootstrap.spa` and
        :func:`overfit_audit.bootstrap.stepm`. ``"resample"`` divides each
        resampled statistic by the standard deviation of its own resample, which
        keeps the false-alarm rate of both tests much closer to 5% in short
        histories, at about twice their run time and with less power there. The
        default keeps the numbers of earlier versions. Reality Check is not
        studentized and does not change.

    Returns
    -------
    AuditReport
        Frozen dataclass with all sub-results, ``to_markdown()``, and
        ``to_dict()``.

    Raises
    ------
    ValueError
        If inputs are invalid, ``studentize`` is neither ``"sample"`` nor
        ``"resample"``, a column looks like account values and ``values``
        is not ``"returns"``, ``n_trials < N``, ``pbo_blocks`` is not an even
        integer >= 4, ``selected`` does not match any trial, or the full-search
        Sharpe variance is omitted when ``n_trials > N``. A pandas input with
        a ``DatetimeIndex`` or ``PeriodIndex`` whose labels repeat or are not
        in rising order is refused as well.

    Notes
    -----
    All Sharpe ratios are per period and never annualised. The primary DSR uses
    raw ``n_trials``. The secondary DSR uses ``effective_n(method="eigen")``
    scaled by ``n_trials / N`` when ``n_trials > N``. That count is corrected
    for the small-sample bias of sample correlations but is still noisy when
    ``N`` is not much smaller than ``T``, and related trials already have Sharpe
    ratios close together, so the secondary DSR is optimistic and a diagnostic.

    Reality Check, SPA and StepM are asymptotic and reject a true null far
    more often than the nominal level in short samples. When
    ``T < SMALL_SAMPLE_T`` (30) the report adds a sentence saying that their
    p-values are unreliable and sets ``small_sample_warning``; the input is
    not refused and no p-value is changed. From 30 up to
    ``CAREFUL_BOOTSTRAP_T`` (120) periods with the default ``studentize``, it
    adds one sentence that names ``studentize="resample"`` instead.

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

    if values not in (None, "returns"):
        raise ValueError(f"values must be 'returns' or None, got {values!r}")
    if not isinstance(studentize, str) or studentize not in ("sample", "resample"):
        raise ValueError(f'studentize must be "sample" or "resample", got {studentize!r}')

    refuse_disorder(returns)
    matrix = as_returns_2d(returns, min_obs=3)
    n_obs, n_cols = matrix.shape
    if (message := on_its_side(returns, benchmark)) is not None:
        warnings.warn(message, UserWarning, stacklevel=2)
    if values is None:
        _refuse_levels(returns, matrix)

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

    if total_trials > n_cols and sr_variance is None:
        raise ValueError(
            f"cannot estimate full search Sharpe variance from the supplied {n_cols} "
            f"column(s) when n_trials={total_trials}; supply sr_variance from all trials"
        )

    sharpe_series = trial_sharpes(returns)
    trial_names: list[Hashable] = list(sharpe_series.index)
    sharpe_arr = sharpe_series.to_numpy(dtype=np.float64)

    selected_idx, selected_name = _resolve_selected(returns, trial_names, sharpe_arr, selected)
    selected_returns = matrix[:, selected_idx]
    selected_sharpe = float(sharpe_arr[selected_idx])

    psr = probabilistic_sharpe_ratio(selected_returns, sr_benchmark=0.0)
    eff = effective_n(returns, method="eigen")
    scaled_n_eff = float(eff.n_eff * (total_trials / n_cols))

    if sr_variance is not None:
        dsr_raw = deflated_sharpe_ratio(
            selected_returns, n_trials=total_trials, sr_variance=sr_variance
        )
        dsr_eff = deflated_sharpe_ratio(
            selected_returns, n_trials=scaled_n_eff, sr_variance=sr_variance
        )
    elif n_cols == 1:
        dsr_raw = deflated_sharpe_ratio(selected_returns, n_trials=1, sr_variance=0.0)
        dsr_eff = deflated_sharpe_ratio(selected_returns, n_trials=1, sr_variance=0.0)
    else:
        dsr_raw = deflated_sharpe_ratio(
            selected_returns, n_trials=total_trials, trial_sharpes=sharpe_arr
        )
        dsr_eff = deflated_sharpe_ratio(
            selected_returns, n_trials=scaled_n_eff, trial_sharpes=sharpe_arr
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
        try:
            pbo_result = cscv(returns, n_blocks=pbo_blocks_int)
        except ConstantHalfError as exc:
            # One sparse variant must not cost the whole audit; the other tests still work.
            pbo_note = _constant_half_note([str(name) for name in exc.trials])

    rng = as_rng(seed)
    rc_result = reality_check(returns, benchmark=benchmark, n_boot=n_boot, seed=rng)
    spa_result = spa(
        returns,
        benchmark=benchmark,
        n_boot=n_boot,
        mean_block=rc_result.mean_block,
        seed=rng,
        studentize=studentize,
    )
    stepm_result = stepm(
        returns,
        benchmark=benchmark,
        alpha=0.05,
        n_boot=n_boot,
        mean_block=rc_result.mean_block,
        seed=rng,
        studentize=studentize,
    )

    # The bootstrap tests above have already refused a benchmark or n_boot that does not fit.
    made_with = _made_with(
        returns,
        matrix,
        trial_names,
        benchmark=benchmark,
        n_boot=n_boot,
        pbo_blocks=pbo_blocks_int,
        seed=seed,
        sr_variance=sr_variance,
        studentize=studentize,
    )

    benchmark_result: SharpeDifference | None = None
    benchmark_note: str | None = None
    if np.ndim(benchmark) > 0:
        # The bootstrap tests above have already refused a benchmark that does not fit.
        selected_series = (
            pd.Series(selected_returns, index=returns.index)
            if isinstance(returns, (pd.DataFrame, pd.Series))
            else selected_returns
        )
        try:
            benchmark_result = sharpe_difference(selected_series, benchmark)
        except ValueError as exc:
            benchmark_note = f"Sharpe comparison with the benchmark skipped: {exc}."
        else:
            benchmark_note = _benchmark_note(benchmark_result, total_trials)

    concentration_result = profit_concentration(selected_returns)
    small_sample_warning = _small_sample_warning(n_obs)
    notes = _build_notes(
        n_obs=n_obs,
        n_trials=total_trials,
        sharpe=selected_sharpe,
        dsr=dsr_raw,
        pbo_result=pbo_result,
        pbo_note=pbo_note,
        rc_result=rc_result,
        spa_result=spa_result,
        stepm_result=stepm_result,
        concentration_note=_concentration_note(concentration_result),
        benchmark_note=benchmark_note,
        small_sample_warning=small_sample_warning,
        careful_bootstrap_note=_careful_bootstrap_note(n_obs, studentize),
    )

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
        sharpe_vs_benchmark=benchmark_result,
        profit_concentration=concentration_result,
        studentize=studentize,
        made_with=made_with,
    )
