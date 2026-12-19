"""Column-order invariance of the top-level audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from overfit_audit import audit


@pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")
def test_audit_is_invariant_to_trial_column_order() -> None:
    rng = np.random.default_rng(3)
    returns = pd.DataFrame(
        rng.normal(0.0, 0.01, size=(120, 4)), columns=["alpha", "beta", "gamma", "delta"]
    )
    returns["beta"] += 0.0015
    shuffled = returns[["gamma", "alpha", "delta", "beta"]]

    original = audit(returns, n_boot=200, pbo_blocks=6, seed=42)
    reordered = audit(shuffled, n_boot=200, pbo_blocks=6, seed=42)

    assert reordered.selected == original.selected == "beta"
    assert reordered.sharpe == pytest.approx(original.sharpe)
    assert reordered.psr == pytest.approx(original.psr)
    assert reordered.dsr.probability == pytest.approx(original.dsr.probability)
    assert reordered.scaled_n_eff == pytest.approx(original.scaled_n_eff)
    assert reordered.dsr_effective.probability == pytest.approx(original.dsr_effective.probability)
    assert reordered.reality_check.p_value == pytest.approx(original.reality_check.p_value)
    assert reordered.spa.p_lower == pytest.approx(original.spa.p_lower)
    assert reordered.spa.p_consistent == pytest.approx(original.spa.p_consistent)
    assert reordered.spa.p_upper == pytest.approx(original.spa.p_upper)

    # Split winners and adjusted p-values are positional, so compare them by trial label.
    before, after = original.pbo, reordered.pbo
    assert before is not None and after is not None
    assert after.pbo == pytest.approx(before.pbo)
    assert after.prob_oos_loss == pytest.approx(before.prob_oos_loss)
    assert [after.trial_names[i] for i in after.is_best] == [
        before.trial_names[i] for i in before.is_best
    ]

    a, b = original.stepm, reordered.stepm
    assert set(b.superior_trials) == set(a.superior_trials)
    assert dict(zip(b.trial_names, b.adjusted_p_values, strict=True)) == pytest.approx(
        dict(zip(a.trial_names, a.adjusted_p_values, strict=True))
    )
