"""Plain-language text for an ``AuditReport``.

The wording follows three rules. It never says that a strategy is validated, has
an edge or will make money. It shows every result next to the usual bar. And it
always ends with what the checks cannot tell.
"""

from __future__ import annotations

import math
import textwrap
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from overfit_audit.report import AuditReport

__all__ = ["DSR_BAR", "LIMITS", "PBO_BAR", "P_VALUE_BAR", "explain"]

DSR_BAR = 0.95
PBO_BAR = 0.50
P_VALUE_BAR = 0.05
_WIDTH = 88

# audit() writes this into pbo_note when PBO is skipped because a variant is constant in a half;
# explain() and --strict tell that reason apart from too few rows by it.
_CONSTANT_HALF = "did not vary in at least one half of the rows that PBO compares"
_SKIPPED = "PBO skipped: "


def _constant_half_names(note: str | None) -> str | None:
    """Return the quoted names in a PBO note for a constant half, or ``None`` for another note."""
    if note is None or not note.startswith(_SKIPPED) or f" {_CONSTANT_HALF}" not in note:
        return None
    return note[len(_SKIPPED) : note.index(f" {_CONSTANT_HALF}")]


def _constant_half_note(names: list[str]) -> str:
    shown = ", ".join(repr(name) for name in names[:5])
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return (
        f"{_SKIPPED}{shown}{more} {_CONSTANT_HALF}, for example with no trades there, so no "
        "Sharpe ratio exists for that half."
    )


LIMITS = (
    "It does not predict or guarantee future results. Meeting every bar means that luck in the "
    "search is an unlikely explanation, not that the strategy will make money.",
    "Missing a bar does not prove that a strategy is worthless. The data may be too short to "
    "tell.",
    "It only counts the tries you tell it about. Ideas you dropped along the way count too.",
    "It cannot see look-ahead, missing costs or bad data in the backtest.",
)


def _fill(text: str, first: str = "", rest: str = "") -> str:
    return textwrap.fill(
        text,
        width=_WIDTH,
        initial_indent=first,
        subsequent_indent=rest,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _percent(share: float, *, exact_zero: bool = True) -> str:
    """Reserve 0% for exact counts, such as the fraction of overfit splits."""
    if share < 0.01 and (share > 0.0 or not exact_zero):
        return "less than 1%"
    if 0.99 < share < 1.0:
        return "more than 99%"
    return f"{share:.0%}"


def _score(value: float) -> str:
    """Two decimals, rounded down, so that 0.949 does not read as 0.95."""
    return f"{math.floor(value * 100.0 + 1e-9) / 100.0:.2f}"


def _p_value(value: float) -> str:
    """Four decimals, rounded up, so that a value above the bar never reads as below it."""
    return f"{math.ceil(value * 10_000.0 - 1e-9) / 10_000.0:.4f}"


def _sharpe(value: float, periods_per_year: float | None) -> str:
    text = f"{value:.4f} per row"
    if periods_per_year is not None:
        text += f" ({value * math.sqrt(periods_per_year):.2f} a year)"
    return text


def explain(report: AuditReport, *, periods_per_year: float | None = None) -> str:
    """Return the report as plain text for a reader who does not know the papers."""
    if periods_per_year is not None and not (
        math.isfinite(periods_per_year) and periods_per_year > 0
    ):
        raise ValueError("periods_per_year must be a finite number above 0")

    tries = report.n_trials
    whole_search = tries == report.n_observed_trials
    compares_variants = whole_search and tries > 1
    name = repr(str(report.selected))
    dsr = report.dsr
    sharpe = _sharpe(report.sharpe, periods_per_year)
    hurdle = _sharpe(dsr.sr0, periods_per_year)

    dsr_met = dsr.probability >= DSR_BAR
    pbo = report.pbo if compares_variants else None
    spa_p = report.spa.p_consistent
    checks: list[tuple[str, str, str, bool | None]] = [
        (
            f"Better than the best of {tries} lucky ones? (DSR)"
            if tries > 1
            else "Better than zero? (DSR)",
            _score(dsr.probability),
            f"{DSR_BAR:.2f} or more",
            dsr_met,
        )
    ]
    if pbo is not None:
        checks.append(
            (
                "Winner ends in the lower half on other data (PBO)",
                f"{math.ceil(pbo.pbo * 1000.0 - 1e-9) / 10.0:.1f}%",
                f"below {PBO_BAR:.0%}",
                pbo.pbo < PBO_BAR,
            )
        )
    if whole_search:
        checks.append(
            (
                "Beats the benchmark after counting every try? (SPA)"
                if tries > 1
                else "Beats the benchmark? (SPA)",
                f"p = {_p_value(spa_p)}",
                f"below {P_VALUE_BAR:.2f}",
                spa_p < P_VALUE_BAR,
            )
        )
    if compares_variants:
        checks.append(
            (
                "Variants that pass on their own (StepM)",
                f"{len(report.stepm.superior_trials)} of {tries}",
                "",
                None,
            )
        )
    others_met = all(met for _, _, _, met in checks[1:] if met is not None)

    lines: list[str] = []
    if tries > 1:
        lucky = (
            f"The best of {tries} strategies without any skill would be expected to reach a "
            f"Sharpe ratio of about {hurdle}. {name} reached {sharpe}"
        )
    else:
        lucky = f"With a single try the hurdle is a Sharpe ratio of 0. {name} reached {sharpe}"
    if report.small_sample_warning is not None:
        lines.append("RESULT: too little data to judge.")
        lines.append(
            _fill(
                f"{report.n_obs} rows are too few for these tests: they call luck a success far "
                "more often than they should. The numbers below are shown for completeness."
            )
        )
    elif not dsr_met:
        lines.append("RESULT: this could be luck.")
        if report.sharpe <= dsr.sr0:
            lines.append(_fill(f"{lucky}, which is no more than that."))
        else:
            lines.append(
                _fill(f"{lucky}: above it, but not by enough for {report.n_obs} rows of data.")
            )
    elif not others_met:
        lines.append("RESULT: the checks disagree, so treat it as unproven.")
        lines.append(_fill(f"{lucky}, which is clearly above it. But another check is not met."))
    else:
        where = " in the search" if tries > 1 else ""
        lines.append(f"RESULT: luck{where} is an unlikely explanation.")
        text = f"{lucky}, which is clearly above it. "
        if not whole_search:
            text += "Only the main check could be done, because some variants are missing. "
        text += "This is not proof that the strategy will make money; see the limits below."
        lines.append(_fill(text))

    lines.append("")
    header = ("Check", "Result", "Usual bar", "Met?")
    shown = {True: "yes", False: "no", None: ""}
    rows = [header] + [(what, got, bar, shown[met]) for what, got, bar, met in checks]
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    for row in rows:
        cells = [row[i].ljust(widths[i]) for i in range(3)]
        lines.append("  ".join([*cells, row[3]]).rstrip())

    lines += ["", "What the results mean"]
    score = (
        f"DSR (deflated Sharpe ratio), the main check. It weighs the distance to the hurdle "
        f"against the length of the data and its extreme rows; 0.50 is level with the hurdle. "
        f"Here it is {_score(dsr.probability)}."
    )
    if tries > 1:
        score += (
            f" Had {name} been your only try, it would be {_score(report.psr)}: the difference "
            "is the price of the search."
        )
    lines.append(_fill(score, "- ", "  "))
    if pbo is not None:
        lines.append(
            _fill(
                f"PBO (probability of backtest overfitting). The rows were split into two halves "
                f"in {pbo.n_splits} ways. The winner of one half ended in the lower half of the "
                f"ranking on the other in {_percent(pbo.pbo)} of them. When the ranking is pure "
                "luck, that is about 50%.",
                "- ",
                "  ",
            )
        )
    elif compares_variants and _constant_half_names(report.pbo_note) is not None:
        lines.append(
            _fill(
                "PBO (probability of backtest overfitting) was skipped, because "
                f"{_constant_half_names(report.pbo_note)} did not vary in one half of the rows "
                "that it compares, for example with no trades there. A Sharpe ratio does not "
                "exist for that half. Fewer blocks often do not help. DSR, SPA and StepM still "
                "count every variant.",
                "- ",
                "  ",
            )
        )
    elif compares_variants and report.pbo_note is not None:
        lines.append(
            _fill(
                f"PBO (probability of backtest overfitting) needs more rows than the "
                f"{report.n_obs} here for its number of blocks, so it was skipped. Fewer blocks "
                "need fewer rows: 4 for each block.",
                "- ",
                "  ",
            )
        )
    if whole_search:
        subject = "none of the variants were" if tries > 1 else "the strategy were not"
        lines.append(
            _fill(
                f"SPA (Hansen's test). If {subject} better than the benchmark (a return of 0 "
                "unless you set another), a result at least this good would still come up in "
                f"{_percent(spa_p, exact_zero=False)} of cases."
                + (
                    ' SPA and StepM used the more careful studentize="resample" here.'
                    if report.studentize == "resample"
                    else ""
                ),
                "- ",
                "  ",
            )
        )
    if compares_variants:
        survivors = [repr(str(trial)) for trial in report.stepm.superior_trials]
        text = (
            "StepM (Romano-Wolf). Tests every variant on its own and still keeps the chance of "
            f"even one false pass at {report.stepm.alpha:.0%}. "
        )
        if survivors:
            more = f" and {len(survivors) - 5} more" if len(survivors) > 5 else ""
            text += f"Passed: {', '.join(survivors[:5])}{more}."
        else:
            text += "None passed."
        lines.append(_fill(text, "- ", "  "))
    if whole_search:
        # Imported here: report.py imports this module.
        from overfit_audit.report import _careful_bootstrap_note

        careful = _careful_bootstrap_note(report.n_obs, report.studentize)
        if careful is not None:
            lines.append(_fill(careful, "- ", "  "))
    if not whole_search:
        lines.append(
            _fill(
                f"PBO, SPA and StepM are left out. They need the returns of all {tries} variants "
                f"and would ignore the {tries - report.n_observed_trials} that are missing.",
                "- ",
                "  ",
            )
        )
    if report.try_log is not None:
        n_removed = int(report.try_log.get("n_removed", 0))
        excluded = report.try_log.get("excluded") or []
        if excluded or n_removed:
            parts: list[str] = []
            if excluded:
                n_exc = len(excluded)
                word = "try was" if n_exc == 1 else "tries were"
                parts.append(
                    f"{n_exc} logged {word} kept out of the aligned table and counted in "
                    f"n_trials={tries}."
                )
            if n_removed:
                word = "try was" if n_removed == 1 else "tries were"
                parts.append(
                    f"{n_removed} {word} removed (tombstone kept in removed/) and not counted."
                )
            lines.append(_fill(" ".join(parts), "- ", "  "))

    lines += ["", "What this does not tell you"]
    lines += [_fill(limit, "- ", "  ") for limit in LIMITS]
    if report.try_log is not None and report.try_log.get("limit_note"):
        lines.append(_fill(str(report.try_log["limit_note"]), "- ", "  "))
    return "\n".join(lines)
