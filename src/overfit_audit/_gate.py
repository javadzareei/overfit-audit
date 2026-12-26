"""Pass or fail for ``overfit-audit audit --strict``.

The defaults are the bars of the explanation, and each check counts under the same
conditions as there, so the text and the exit code agree. The gate is stricter in one
place: a PBO that was skipped for lack of rows is a check that nobody has made.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from overfit_audit._explain import (
    DSR_BAR,
    P_VALUE_BAR,
    PBO_BAR,
    _constant_half_names,
    _p_value,
    _score,
)

if TYPE_CHECKING:
    from overfit_audit.report import AuditReport

__all__ = ["missed_bars"]


def _p_reason(test: str, p_value: float, bar: float) -> str:
    return f"{test} p-value {_p_value(p_value)} is not below {bar}"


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
    """Return one reason for each bar that ``report`` misses; an empty list is a pass.

    PBO, SPA and the Reality Check only count when the report holds the returns of
    every variant. With variants missing they look better than they should.
    """
    reasons: list[str] = []
    if report.small_sample_warning is not None and not allow_small_sample:
        reasons.append(f"{report.n_obs} rows are too few to judge (--allow-small-sample)")
    dsr = report.dsr.probability
    if dsr < min_dsr:
        reasons.append(f"DSR {_score(dsr)} is below {min_dsr}")
    if report.n_trials != report.n_observed_trials:
        return reasons
    if report.n_trials > 1:
        if report.pbo is None:
            names = _constant_half_names(report.pbo_note)
            if allow_skipped_pbo:
                pass
            elif names is not None:
                reasons.append(
                    f"PBO was skipped, because {names} did not vary in one half of its rows "
                    "(--allow-skipped-pbo)"
                )
            else:
                reasons.append(
                    f"PBO was skipped, because {report.n_obs} rows are too few for its blocks "
                    "(--pbo-blocks, --allow-skipped-pbo)"
                )
        elif report.pbo.pbo >= max_pbo:
            # Rounded up, so that a value above the bar never reads as below it.
            shown = math.ceil(report.pbo.pbo * 1000.0 - 1e-9) / 1000.0
            reasons.append(f"PBO {shown:.3f} is not below {max_pbo}")
    if report.spa.p_consistent >= max_spa_p:
        reasons.append(_p_reason("SPA", report.spa.p_consistent, max_spa_p))
    if max_rc_p is not None and report.reality_check.p_value >= max_rc_p:
        reasons.append(_p_reason("Reality Check", report.reality_check.p_value, max_rc_p))
    return reasons
