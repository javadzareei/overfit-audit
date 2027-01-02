"""Pass or fail for ``overfit-audit audit --strict``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from overfit_audit._explain import (
    DSR_BAR,
    P_VALUE_BAR,
    PBO_BAR,
    _constant_half_names,
    _p_value,
    _score,
)
from overfit_audit.report import SMALL_SAMPLE_T

if TYPE_CHECKING:
    from overfit_audit.report import AuditReport

__all__ = ["missed_bars"]


@dataclass
class GateResult:
    checks: dict[str, dict[str, object]]
    reasons: list[str]
    allow_skipped_pbo: bool
    allow_small_sample: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "strict": True,
            "passed": not self.reasons,
            "reasons": self.reasons,
            "checks": self.checks,
            "allow_skipped_pbo": self.allow_skipped_pbo,
            "allow_small_sample": self.allow_small_sample,
        }

    def pass_summary(self) -> str:
        notes = []
        labels = {"dsr": "DSR", "pbo": "PBO", "spa": "SPA", "reality_check": "Reality Check"}
        moved = []
        for name, label in labels.items():
            if name not in self.checks:
                continue
            check = self.checks[name]
            if check["result"] in ("not_counted", "skipped"):
                continue
            bar = check["bar"]
            default = check["default_bar"]
            if bar != default:
                default_text = str(default) if default is not None else "disabled"
                moved.append(f"{label} {bar} instead of {default_text}")
        if moved:
            notes.append("bars moved: " + ", ".join(moved))
        spa = self.checks["spa"]
        if spa["result"] == "not_counted":
            notes.append(f"DSR only; {spa['why']}")
        if self.checks["rows"]["result"] == "not_counted":
            notes.append("rows not counted (--allow-small-sample)")
        if self.allow_skipped_pbo and self.checks["pbo"]["result"] == "skipped":
            notes.append("PBO skipped (--allow-skipped-pbo)")
        return "PASS" + (f" ({'; '.join(notes)})" if notes else "")


def _p_reason(test: str, p_value: float, bar: float) -> str:
    return f"{test} p-value {_p_value(p_value)} is not below {bar}"


def evaluate_gate(
    report: AuditReport,
    *,
    min_dsr: float = DSR_BAR,
    max_pbo: float = PBO_BAR,
    max_spa_p: float = P_VALUE_BAR,
    max_rc_p: float | None = None,
    allow_skipped_pbo: bool = False,
    allow_small_sample: bool = False,
) -> GateResult:
    """Evaluate each check once, including checks that cannot count."""
    checks: dict[str, dict[str, object]] = {}
    reasons: list[str] = []

    def record(
        name: str,
        value: int | float | None,
        bar: int | float | None,
        default_bar: int | float | None,
        result: str,
        *,
        reason: str | None = None,
        why: str | None = None,
    ) -> None:
        check: dict[str, object] = {
            "value": value,
            "bar": bar,
            "default_bar": default_bar,
            "result": result,
        }
        if why is not None:
            check["why"] = why
        checks[name] = check
        if reason is not None:
            reasons.append(reason)

    if allow_small_sample and report.small_sample_warning is not None:
        record(
            "rows",
            report.n_obs,
            SMALL_SAMPLE_T,
            SMALL_SAMPLE_T,
            "not_counted",
            why="--allow-small-sample was given",
        )
    elif report.small_sample_warning is not None:
        record(
            "rows",
            report.n_obs,
            SMALL_SAMPLE_T,
            SMALL_SAMPLE_T,
            "missed",
            reason=f"{report.n_obs} rows are too few to judge (--allow-small-sample)",
        )
    else:
        record("rows", report.n_obs, SMALL_SAMPLE_T, SMALL_SAMPLE_T, "met")

    dsr = report.dsr.probability
    if dsr < min_dsr:
        record(
            "dsr", dsr, min_dsr, DSR_BAR, "missed", reason=f"DSR {_score(dsr)} is below {min_dsr}"
        )
    else:
        record("dsr", dsr, min_dsr, DSR_BAR, "met")

    if report.n_trials != report.n_observed_trials:
        why = f"the file holds {report.n_observed_trials} of {report.n_trials} variants"
        record("pbo", None, max_pbo, PBO_BAR, "not_counted", why=why)
        record("spa", None, max_spa_p, P_VALUE_BAR, "not_counted", why=why)
        if max_rc_p is not None:
            record("reality_check", None, max_rc_p, None, "not_counted", why=why)
        return GateResult(checks, reasons, allow_skipped_pbo, allow_small_sample)

    if report.n_trials == 1:
        record("pbo", None, max_pbo, PBO_BAR, "not_counted", why="only one variant was tried")
    elif report.pbo is None:
        names = _constant_half_names(report.pbo_note)
        if names is not None:
            why = f"{names} did not vary in one half of its rows"
            reason = f"PBO was skipped, because {why} (--allow-skipped-pbo)"
        else:
            why = f"{report.n_obs} rows are too few for its blocks"
            reason = f"PBO was skipped, because {why} (--pbo-blocks, --allow-skipped-pbo)"
        record(
            "pbo",
            None,
            max_pbo,
            PBO_BAR,
            "skipped",
            why=why,
            reason=None if allow_skipped_pbo else reason,
        )
    else:
        pbo = report.pbo.pbo
        if pbo >= max_pbo:
            shown = math.ceil(pbo * 1000.0 - 1e-9) / 1000.0
            record(
                "pbo",
                pbo,
                max_pbo,
                PBO_BAR,
                "missed",
                reason=f"PBO {shown:.3f} is not below {max_pbo}",
            )
        else:
            record("pbo", pbo, max_pbo, PBO_BAR, "met")

    spa = report.spa.p_consistent
    if spa >= max_spa_p:
        record(
            "spa", spa, max_spa_p, P_VALUE_BAR, "missed", reason=_p_reason("SPA", spa, max_spa_p)
        )
    else:
        record("spa", spa, max_spa_p, P_VALUE_BAR, "met")

    if max_rc_p is not None:
        rc = report.reality_check.p_value
        if rc >= max_rc_p:
            record(
                "reality_check",
                rc,
                max_rc_p,
                None,
                "missed",
                reason=_p_reason("Reality Check", rc, max_rc_p),
            )
        else:
            record("reality_check", rc, max_rc_p, None, "met")

    return GateResult(checks, reasons, allow_skipped_pbo, allow_small_sample)


def missed_bars(
    report: AuditReport,
    *,
    min_dsr: float = DSR_BAR,
    max_pbo: float = PBO_BAR,
    max_spa_p: float = P_VALUE_BAR,
    max_rc_p: float | None = None,
    allow_skipped_pbo: bool = False,
    allow_small_sample: bool = False,
) -> list[str]:
    """Return one reason for each missed bar; an empty list is a pass."""
    return evaluate_gate(
        report,
        min_dsr=min_dsr,
        max_pbo=max_pbo,
        max_spa_p=max_spa_p,
        max_rc_p=max_rc_p,
        allow_skipped_pbo=allow_skipped_pbo,
        allow_small_sample=allow_small_sample,
    ).reasons
