"""Guard the Deflated Sharpe Ratio against incomplete search data."""

import numpy as np
import pytest

from overfit_audit import audit
from overfit_audit.sharpe import deflated_sharpe_ratio


def test_audit_needs_full_search_variance_for_subset():
    base = np.random.default_rng(23).normal(0.003, 0.01, 200)
    shown = np.column_stack((base, base + 0.000001))
    with pytest.raises(ValueError, match="full search.*sr_variance"):
        audit(shown, selected=0, n_trials=200, n_boot=15, pbo_blocks=4)


@pytest.mark.parametrize("n_columns", [1, 2])
def test_full_search_variance_is_used_for_both_dsr_results(n_columns):
    shown = np.random.default_rng(23).normal(0.003, 0.01, (200, n_columns))
    options = {"selected": 0, "n_trials": 200, "n_boot": 15, "pbo_blocks": 4}
    report = audit(shown, sr_variance=0.04, **options)
    primary = deflated_sharpe_ratio(shown[:, 0], n_trials=200, sr_variance=0.04)
    effective = deflated_sharpe_ratio(shown[:, 0], n_trials=report.scaled_n_eff, sr_variance=0.04)
    assert report.dsr == primary
    assert report.dsr_effective == effective
