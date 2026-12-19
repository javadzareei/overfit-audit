"""Tests for overfit_audit.report and top-level package exports."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import overfit_audit
from overfit_audit import audit, report
from overfit_audit.report import AuditReport


def test_markdown_escapes_backslashes_before_table_separators() -> None:
    assert report._escape_md(r"a\|b") == r"a\\\|b"
    assert report._escape_md("a|b\nc") == r"a\|b c"


def test_package_exports() -> None:
    expected = {
        "sharpe",
        "trials",
        "pbo",
        "bootstrap",
        "splits",
        "lookahead",
        "nulls",
        "report",
        "adapters",
        "audit",
        "__version__",
    }
    assert expected.issubset(set(overfit_audit.__all__))
    for name in expected:
        assert hasattr(overfit_audit, name)
    assert overfit_audit.audit is report.audit
    assert hasattr(overfit_audit.adapters, "freqtrade")


def test_audit_strong_edge_detected() -> None:
    rng = np.random.default_rng(123)
    t_obs, n_trials = 320, 12
    data = rng.normal(0.0, 0.01, size=(t_obs, n_trials))
    data[:, 4] = rng.normal(0.004, 0.01, size=t_obs)
    df = pd.DataFrame(data, columns=[f"strat_{i}" for i in range(n_trials)])

    res = audit(df, n_boot=500, pbo_blocks=8, seed=42)
    assert isinstance(res, AuditReport)
    assert res.selected == "strat_4"
    assert res.n_obs == t_obs
    assert res.n_observed_trials == n_trials
    assert res.n_trials == n_trials
    assert res.psr > 0.99
    assert res.dsr.probability > 0.95
    assert res.pbo is not None
    assert res.pbo.pbo < 0.1
    assert res.pbo_note is None
    assert res.reality_check.p_value < 0.05
    assert res.spa.p_consistent < 0.05
    assert "strat_4" in res.stepm.superior_trials

    md = res.to_markdown()
    assert "| Check | Value | Details |" in md
    assert "strat_4" in md
    assert "optimistic when N is not much smaller than T" in md
    assert f"DSR (n_trials={n_trials})" in md

    payload = res.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["selected"] == "strat_4"
    assert decoded["pbo"]["n_blocks"] == 8
    assert decoded["dsr"]["n_trials"] == float(n_trials)


def test_audit_pure_noise_and_extra_n_trials() -> None:
    rng = np.random.default_rng(7)
    data = rng.normal(0.0, 0.01, size=(200, 15))
    df = pd.DataFrame(data, columns=[f"v{i}" for i in range(15)])

    res_base = audit(df, n_boot=400, pbo_blocks=8, seed=0)
    res_more = audit(df, n_trials=300, n_boot=400, pbo_blocks=8, seed=0)

    assert res_more.n_observed_trials == 15
    assert res_more.n_trials == 300
    assert res_more.scaled_n_eff == pytest.approx(res_more.effective_trials.n_eff * (300 / 15))
    assert res_more.dsr.sr0 > res_base.dsr.sr0
    assert res_more.dsr.probability < res_base.dsr.probability
    assert res_more.dsr.probability < 0.95
    assert res_more.dsr_effective.n_trials == pytest.approx(res_more.scaled_n_eff)

    md = res_more.to_markdown()
    assert "300 no-skill trials" in md
    assert "optimistic when N is not much smaller than T" in md


def test_audit_selected_by_name_and_index() -> None:
    rng = np.random.default_rng(9)
    arr = rng.normal(0.0, 0.01, size=(120, 4))
    df = pd.DataFrame(arr, columns=["alpha", "beta", "gamma", "delta"])

    r_name = audit(df, selected="beta", n_boot=200, pbo_blocks=4, seed=1)
    r_idx = audit(df, selected=1, n_boot=200, pbo_blocks=4, seed=1)
    assert r_name.selected == "beta"
    assert r_idx.selected == "beta"
    assert r_name.to_dict() == r_idx.to_dict()

    r_arr_idx = audit(arr, selected=2, n_boot=200, pbo_blocks=4, seed=1)
    r_arr_name = audit(arr, selected="trial_2", n_boot=200, pbo_blocks=4, seed=1)
    assert r_arr_idx.selected == "trial_2"
    assert r_arr_idx.to_dict() == r_arr_name.to_dict()


@pytest.mark.parametrize("selected", [0, np.int64(0)])
def test_audit_selects_by_position_when_integer_labels_are_shuffled(
    selected: int | np.integer,
) -> None:
    rng = np.random.default_rng(29)
    data = rng.normal(0.0, 0.01, size=(80, 3))
    df = pd.DataFrame(data, columns=[2, 0, 1])
    named = df.set_axis(["first", "second", "third"], axis=1)

    result = audit(df, selected=selected, n_boot=50, pbo_blocks=4, seed=0)
    expected = audit(named, selected="first", n_boot=50, pbo_blocks=4, seed=0)

    assert result.selected == 2
    assert result.sharpe == pytest.approx(expected.sharpe, rel=1e-12, abs=1e-14)


def test_audit_rejects_out_of_range_position_even_if_it_is_a_label() -> None:
    rng = np.random.default_rng(29)
    df = pd.DataFrame(rng.normal(0.0, 0.01, size=(80, 3)), columns=[7, 0, 1])

    with pytest.raises(ValueError, match="selected index 7 is out of range"):
        audit(df, selected=7, n_boot=50, pbo_blocks=4, seed=0)


@pytest.mark.parametrize("rows", [248, 249, 250])
def test_markdown_reports_dropped_pbo_rows(rows: int) -> None:
    data = np.random.default_rng(42).normal(size=(rows, 3))
    result = audit(data, n_boot=50, pbo_blocks=8, seed=42)
    line = next(line for line in result.to_markdown().splitlines() if "PBO (CSCV)" in line)
    if rows % 8:
        assert f"oldest rows dropped = {rows % 8}" in line
    else:
        assert "rows dropped" not in line


def test_audit_skips_pbo_when_short_or_single_column() -> None:
    rng = np.random.default_rng(11)
    short = rng.normal(0.0, 0.01, size=(40, 4))
    res_short = audit(short, n_boot=200, pbo_blocks=16, seed=0)
    assert res_short.pbo is None
    assert res_short.pbo_note is not None
    assert "64 periods" in res_short.pbo_note
    assert "skipped" in res_short.to_markdown()
    json.dumps(res_short.to_dict(), allow_nan=False)

    one_col = rng.normal(0.001, 0.01, size=100)
    res_one = audit(one_col, n_boot=200, pbo_blocks=8, seed=0)
    assert res_one.selected == "trial_0"
    assert res_one.n_observed_trials == 1
    assert res_one.n_trials == 1
    assert res_one.pbo is None
    assert res_one.pbo_note is not None
    assert "at least 2 trials" in res_one.pbo_note
    assert res_one.dsr.probability == pytest.approx(res_one.psr)
    assert res_one.dsr_effective.probability == pytest.approx(res_one.psr)
    json.dumps(res_one.to_dict(), allow_nan=False)


def test_audit_deterministic_and_custom_benchmark() -> None:
    rng = np.random.default_rng(5)
    returns = rng.normal(0.001, 0.01, size=(120, 5))
    bench = rng.normal(0.0005, 0.005, size=120)

    a = audit(returns, benchmark=bench, n_boot=300, pbo_blocks=4, seed=99)
    b = audit(returns, benchmark=bench, n_boot=300, pbo_blocks=4, seed=99)
    assert a.to_dict() == b.to_dict()
    assert a.to_markdown() == b.to_markdown()


def test_audit_tuple_column_names_json_safe() -> None:
    rng = np.random.default_rng(17)
    df = pd.DataFrame(
        rng.normal(0.0, 0.01, size=(80, 3)),
        columns=[(5, 20), (10, 40), (20, 60)],
    )
    res = audit(df, selected=(10, 40), n_boot=200, pbo_blocks=4, seed=0)
    assert res.selected == (10, 40)
    payload = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert payload["selected"] == [10, 40]


def test_audit_validation_errors() -> None:
    rng = np.random.default_rng(3)
    arr = rng.normal(0.0, 0.01, size=(80, 4))
    df = pd.DataFrame(arr, columns=["a", "b", "c", "d"])

    with pytest.raises(ValueError, match="n_trials"):
        audit(df, n_trials=3, n_boot=50, pbo_blocks=4)
    with pytest.raises(ValueError, match="n_trials"):
        audit(df, n_trials=True, n_boot=50, pbo_blocks=4)
    with pytest.raises(ValueError, match="pbo_blocks"):
        audit(df, pbo_blocks=5, n_boot=50)
    with pytest.raises(ValueError, match="pbo_blocks"):
        audit(df, pbo_blocks=2, n_boot=50)
    with pytest.raises(ValueError, match="selected"):
        audit(df, selected="missing", n_boot=50, pbo_blocks=4)
    with pytest.raises(ValueError, match="selected"):
        audit(df, selected=10, n_boot=50, pbo_blocks=4)
    with pytest.raises(ValueError, match="selected"):
        audit(arr, selected=-1, n_boot=50, pbo_blocks=4)
    with pytest.raises(ValueError, match="1 column"):
        audit(arr[:, 0], n_trials=10, n_boot=50, pbo_blocks=4)

    dup_df = pd.DataFrame(arr[:, :2], columns=["dup", "dup"])
    with pytest.raises(ValueError, match="multiple times"):
        audit(dup_df, selected="dup", n_boot=50, pbo_blocks=4)


def test_small_sample_threshold_constant() -> None:
    assert report.SMALL_SAMPLE_T == 30
    assert "SMALL_SAMPLE_T" in report.__all__


@pytest.mark.parametrize("t_obs", [5, 10, 29])
def test_audit_warns_below_small_sample_threshold(t_obs: int) -> None:
    data = np.random.default_rng(3).normal(0.0, 0.01, size=(t_obs, 3))
    res = audit(data, n_boot=200, pbo_blocks=4, seed=0)
    warning = res.small_sample_warning
    assert warning is not None
    assert f"{t_obs} periods" in warning
    assert "Reality Check, SPA and StepM p-values are unreliable" in warning
    assert res.notes[-1] == warning
    assert warning in res.to_markdown()
    payload = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert payload["small_sample_warning"] == warning
    assert payload["notes"][-1] == warning


@pytest.mark.parametrize("t_obs", [30, 200])
def test_audit_no_warning_at_or_above_threshold(t_obs: int) -> None:
    data = np.random.default_rng(3).normal(0.0, 0.01, size=(t_obs, 3))
    res = audit(data, n_boot=200, pbo_blocks=4, seed=0)
    assert res.small_sample_warning is None
    assert res.to_dict()["small_sample_warning"] is None
    assert not any("unreliable" in note for note in res.notes)


def test_small_sample_warning_leaves_p_values_unchanged() -> None:
    data = np.random.default_rng(8).normal(0.0, 0.01, size=(12, 3))
    res = audit(data, n_boot=300, pbo_blocks=4, seed=4)
    assert res.small_sample_warning is not None
    rng = np.random.default_rng(4)
    rc = overfit_audit.bootstrap.reality_check(data, n_boot=300, seed=rng)
    sp = overfit_audit.bootstrap.spa(data, n_boot=300, mean_block=rc.mean_block, seed=rng)
    st = overfit_audit.bootstrap.stepm(
        data, alpha=0.05, n_boot=300, mean_block=rc.mean_block, seed=rng
    )
    assert res.reality_check == rc
    assert res.spa == sp
    assert res.stepm.to_dict() == st.to_dict()


def test_nonfinite_json_values_match_lookahead() -> None:
    from overfit_audit.lookahead import _json_value
    from overfit_audit.report import _json_label

    for encode in (_json_label, _json_value):
        values = (float("nan"), float("inf"), float("-inf"), 2.5)
        assert encode(values) == [None, "inf", "-inf", 2.5]


def test_audit_reports_hac_for_both_trial_counts() -> None:
    x = np.random.default_rng(40).normal(size=(80, 3))
    report = audit(x, selected=0, n_boot=50, hac_lags=3)
    assert "Newey-West" in report.to_markdown()
    assert "3 lags" in json.dumps(report.to_dict())
    assert report.psr == pytest.approx(
        overfit_audit.sharpe.probabilistic_sharpe_ratio(x[:, 0], hac_lags=3)
    )
    for dsr in (report.dsr, report.dsr_effective):
        assert dsr.probability == pytest.approx(
            overfit_audit.sharpe.probabilistic_sharpe_ratio(x[:, 0], dsr.sr0, hac_lags=3)
        )
