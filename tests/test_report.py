"""Tests for overfit_audit.report and top-level package exports."""

from __future__ import annotations

import json
import platform
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy

import overfit_audit
from overfit_audit import audit, report
from overfit_audit.report import AuditReport

pytestmark = pytest.mark.filterwarnings("ignore:StepM with n_boot:UserWarning")


def test_markdown_escapes_backslashes_before_table_separators() -> None:
    assert report._escape_md(r"a\|b") == r"a\\\|b"
    assert report._escape_md("a|b\nc") == r"a\|b c"


def test_package_exports() -> None:
    expected = {
        "sharpe",
        "trials",
        "pbo",
        "bootstrap",
        "costs",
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
    assert "optimistic when the trials are related" in md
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
    res_more = audit(
        df, n_trials=300, sr_variance=res_base.dsr.sr_variance, n_boot=400, pbo_blocks=8, seed=0
    )

    assert res_more.n_observed_trials == 15
    assert res_more.n_trials == 300
    assert res_more.scaled_n_eff == pytest.approx(res_more.effective_trials.n_eff * (300 / 15))
    assert res_more.dsr.sr0 > res_base.dsr.sr0
    assert res_more.dsr.probability < res_base.dsr.probability
    assert res_more.dsr.probability < 0.95
    assert res_more.dsr_effective.n_trials == pytest.approx(res_more.scaled_n_eff)

    md = res_more.to_markdown()
    assert "300 no-skill trials" in md
    assert "optimistic when the trials are related" in md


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


def test_audit_skips_pbo_for_a_variant_that_is_constant_in_a_half() -> None:
    # The example of the bug report: e starts to trade in row 330 of 640.
    returns = pd.DataFrame(
        np.random.default_rng(0).normal(0, 0.01, (640, 5)), columns=list("abcde")
    )
    returns.loc[:329, "e"] = 0.0
    for blocks in (16, 8, 4):
        res = audit(returns, n_boot=200, seed=1, pbo_blocks=blocks)
        assert res.pbo is None
        assert res.pbo_note is not None and res.pbo_note.startswith("PBO skipped: 'e' did not vary")
        assert res.pbo_note in res.notes
        assert 0.0 <= res.dsr.probability <= 1.0
        assert 0.0 <= res.spa.p_consistent <= 1.0
        assert res.stepm.alpha == 0.05
    text = res.explain()
    assert "was skipped, because 'e' did not vary" in text
    assert "needs more rows" not in text
    assert json.loads(json.dumps(res.to_dict()))["pbo_note"] == res.pbo_note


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


def _noise(n_obs: int = 300, n_trials: int = 4) -> pd.DataFrame:
    values = np.random.default_rng(11).normal(0.0, 0.01, (n_obs, n_trials))
    return pd.DataFrame(values, columns=[f"rule_{i}" for i in range(n_trials)])


@pytest.mark.parametrize("kind", ["equity", "short equity", "running profit"])
def test_audit_refuses_account_values(kind: str) -> None:
    returns = _noise(40 if kind == "short equity" else 300)
    levels = returns.cumsum() if kind == "running profit" else 100.0 * (1.0 + returns).cumprod()
    table = returns.assign(rule_2=levels["rule_2"])  # one wrong column is enough
    with pytest.raises(ValueError, match=r"column\(s\) 'rule_2' look like account values") as error:
        audit(table, n_boot=15, pbo_blocks=4)
    assert "equity.pct_change().iloc[1:]" in str(error.value)
    assert 'values="returns"' in str(error.value)
    with pytest.raises(ValueError, match="'trial_2' look like account values"):
        audit(table.to_numpy(), n_boot=15, pbo_blocks=4)


def test_the_conversion_in_the_message_works() -> None:
    returns = _noise()
    equity = 100.0 * (1.0 + returns).cumprod()
    report = audit(equity.pct_change().iloc[1:], n_boot=15, pbo_blocks=4)
    direct = audit(returns.iloc[1:], n_boot=15, pbo_blocks=4)
    assert report.dsr.probability == pytest.approx(direct.dsr.probability)
    assert report.dsr.probability < 0.95


def test_values_returns_turns_the_check_off() -> None:
    steady = _noise() + 1.0
    with pytest.raises(ValueError, match="look like account values"):
        audit(steady, n_boot=15, pbo_blocks=4)
    report = audit(steady, n_boot=15, pbo_blocks=4, values="returns")
    assert report.n_obs == 300


def test_audit_refuses_unknown_values_option() -> None:
    with pytest.raises(ValueError, match="values must be 'returns' or None, got 'equity'"):
        audit(_noise(), values="equity")  # type: ignore[arg-type]


def _made_with(returns: Any, **options: Any) -> dict[str, Any]:
    made_with = audit(returns, **{"n_boot": 15, "pbo_blocks": 4, **options}).made_with
    assert made_with is not None
    return made_with


def _sha256(returns: Any) -> str:
    return _made_with(returns)["table"]["sha256"]


def test_the_report_says_how_it_was_made() -> None:
    made_with = _made_with(_noise(), seed=3)
    assert made_with == _made_with(_noise(), seed=3)
    assert json.loads(json.dumps(made_with, allow_nan=False)) == made_with
    versions = [made_with.pop(name) for name in ("python", "numpy", "scipy", "pandas")]
    assert versions == [
        platform.python_version(),
        np.__version__,
        scipy.__version__,
        pd.__version__,
    ]
    assert len(made_with["table"].pop("sha256")) == 64
    assert made_with == {
        "overfit_audit": overfit_audit.__version__,
        "seed": 3,
        "n_boot": 15,
        "pbo_blocks": 4,
        "studentize": "sample",
        "benchmark": {"kind": "constant", "value": 0.0},
        "sr_variance": "from the columns",
        "table": {"rows": 300, "columns": 4, "first": None, "last": None},
    }


@pytest.mark.parametrize(
    ("option", "value", "shown"),
    [
        ("seed", 1, 1),
        ("seed", np.int64(5), 5),
        ("n_boot", 16, 16),
        ("pbo_blocks", 6, 6),
        ("studentize", "resample", "resample"),
        ("benchmark", 0.001, {"kind": "constant", "value": 0.001}),
        ("sr_variance", 0.01, "given"),
    ],
)
def test_one_changed_setting_is_the_only_difference(option: str, value: Any, shown: Any) -> None:
    before, after = _made_with(_noise()), _made_with(_noise(), **{option: value})
    assert after == {**before, option: shown}
    assert after[option] != before[option]


def test_a_benchmark_series_is_recognised_by_its_fingerprint() -> None:
    series = np.random.default_rng(1).normal(0.0, 0.01, 300)
    first = _made_with(_noise(), benchmark=series)["benchmark"]
    assert first["kind"] == "series"
    assert first == _made_with(_noise(), benchmark=pd.Series(series))["benchmark"]
    assert first != _made_with(_noise(), benchmark=np.append(series[:-1], 0.5))["benchmark"]


@pytest.mark.parametrize("seed", [None, np.random.default_rng(0)])
def test_without_a_seed_to_write_down_the_report_says_so(seed: Any) -> None:
    report = audit(_noise(), n_boot=15, pbo_blocks=4, seed=seed)
    assert report.to_dict()["made_with"]["seed"] is None
    line = report.to_markdown().splitlines()[-1]
    assert "no seed to write down, so the run cannot be repeated exactly" in line


def test_the_fingerprint_belongs_to_the_numbers_and_the_names() -> None:
    table = _noise()
    same = _sha256(table)
    assert _sha256(np.asfortranarray(table)) == _sha256(
        table.set_axis(range(4), axis=1).rename(columns=lambda i: f"trial_{i}")
    )
    changed = table.copy()
    changed.iloc[7, 2] = np.nextafter(changed.iloc[7, 2], 1.0)
    others = [
        changed,
        table.rename(columns={"rule_1": "rule_x"}),
        table.drop(columns="rule_3"),
        table[["rule_1", "rule_0", "rule_2", "rule_3"]],
        table.iloc[::-1],
    ]
    assert len({same, *map(_sha256, others)}) == len(others) + 1


def test_minus_zero_and_zero_have_the_same_fingerprint() -> None:
    zero, minus_zero = _noise(), _noise()
    zero.iloc[0, 0], minus_zero.iloc[0, 0] = 0.0, -0.0
    assert _sha256(zero) == _sha256(minus_zero)


def test_the_fingerprint_stays_the_same_in_later_versions() -> None:
    table = pd.DataFrame({"a": [0.01, -0.02, 0.03, -0.0], "b\u00e9ta": [0.5, -0.25, 0.125, -1.0]})
    assert _sha256(table) == "f88d01900b24de46016ffec35e77f42a3e976fc23f73cd75b83c0e94d807a063"


def test_the_dates_come_from_a_date_index() -> None:
    days = pd.bdate_range("2021-01-04", periods=300)
    table = _made_with(_noise().set_axis(days))["table"]
    assert (table["first"], table["last"]) == ("2021-01-04", "2022-02-25")
    hours = pd.date_range("2021-01-04 09:00", periods=300, freq="h")
    table = _made_with(_noise().set_axis(hours))["table"]
    assert (table["first"], table["last"]) == ("2021-01-04 09:00:00", "2021-01-16 20:00:00")


def test_one_column_needs_no_variance_and_an_old_report_has_no_line() -> None:
    report = audit(_noise()["rule_0"], n_boot=15, pbo_blocks=4)
    assert report.made_with is not None and report.made_with["sr_variance"] == "not needed"
    old = replace(report, made_with=None)
    assert old.to_dict()["made_with"] is None
    assert "Made with" not in old.to_markdown()


def test_changing_the_dictionary_does_not_change_the_report() -> None:
    report = audit(_noise(), n_boot=15, pbo_blocks=4)
    report.to_dict()["made_with"]["table"]["rows"] = 1
    assert report.made_with is not None and report.made_with["table"]["rows"] == 300


def test_the_effective_count_is_called_optimistic_for_related_trials_and_is() -> None:
    """The raw count expects about the best Sharpe ratio that related trials without skill reach."""
    rng = np.random.default_rng(0)
    best, raw, effective = [], [], []
    for _ in range(60):
        shared, own = rng.normal(size=(250, 1)), rng.normal(size=(250, 20))
        report = audit(np.sqrt(0.6) * shared + np.sqrt(0.4) * own, n_boot=20, pbo_blocks=4)
        best.append(report.sharpe)
        raw.append(report.dsr.sr0)
        effective.append(report.dsr_effective.sr0)
        assert not any("Effective-N" in note for note in report.notes)
    assert np.mean(raw) == pytest.approx(np.mean(best), rel=0.35)
    assert np.mean(effective) < 0.6 * np.mean(raw)
