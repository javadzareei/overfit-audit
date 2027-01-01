"""Tests for the content-addressed TryLog folder log."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from overfit_audit import TryLog, audit
from overfit_audit.cli import main
from overfit_audit.trylog import TRY_LOG_LIMIT, TRY_SCHEMA, _single_sharpe


def _make_returns_df(n_obs: int = 80, n_trials: int = 5, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_obs, freq="B")
    data = rng.normal(0.0, 0.01, size=(n_obs, n_trials))
    return pd.DataFrame(data, index=dates, columns=[f"s{i}" for i in range(n_trials)])


def _strip_log_fields(payload: dict[str, object]) -> dict[str, object]:
    copy = dict(payload)
    copy.pop("try_log", None)
    copy.pop("notes", None)
    return copy


def test_audit_matches_table_audit_exactly(tmp_path: Path) -> None:
    df = _make_returns_df(n_obs=80, n_trials=4, seed=11)
    log = TryLog(tmp_path / "tries")
    for idx, col in enumerate(df.columns):
        log.add(df[col], params={"idx": idx}, name=col)

    expected = audit(df, n_boot=200, pbo_blocks=8, seed=0)
    actual = log.audit(n_boot=200, pbo_blocks=8, seed=0)

    assert _strip_log_fields(actual.to_dict()) == _strip_log_fields(expected.to_dict())
    assert actual.notes[: len(expected.notes)] == expected.notes
    assert TRY_LOG_LIMIT in actual.notes
    assert "try_log" not in expected.to_dict()
    assert TRY_LOG_LIMIT not in expected.explain()


def test_plain_arrays_and_period_index_match_table_audit(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    arr = rng.normal(0.0, 0.01, size=(72, 3))
    log_arr = TryLog(tmp_path / "arr_log")
    for i in range(3):
        log_arr.add(arr[:, i], params={"i": i}, name=f"trial_{i}")
    expected_df = audit(
        pd.DataFrame(arr, columns=["trial_0", "trial_1", "trial_2"]),
        n_boot=100,
        pbo_blocks=8,
        seed=0,
    )
    expected_arr = audit(arr, n_boot=100, pbo_blocks=8, seed=0)
    actual_arr = log_arr.audit(n_boot=100, pbo_blocks=8, seed=0)
    assert _strip_log_fields(actual_arr.to_dict()) == _strip_log_fields(expected_df.to_dict())
    assert actual_arr.sharpe == pytest.approx(expected_arr.sharpe, rel=1e-13)
    assert actual_arr.dsr.probability == pytest.approx(expected_arr.dsr.probability, rel=1e-13)
    assert actual_arr.pbo is not None and expected_arr.pbo is not None
    assert actual_arr.pbo.pbo == pytest.approx(expected_arr.pbo.pbo, rel=1e-13)

    periods = pd.period_range("2024-01", periods=72, freq="M")
    df_p = pd.DataFrame(arr, index=periods, columns=["a", "b", "c"])
    log_p = TryLog(tmp_path / "period_log")
    for col in df_p.columns:
        log_p.add(df_p[col], params={"col": col}, name=col)
    expected_p = audit(df_p, n_boot=100, pbo_blocks=8, seed=0)
    actual_p = log_p.audit(n_boot=100, pbo_blocks=8, seed=0)
    assert _strip_log_fields(actual_p.to_dict()) == _strip_log_fields(expected_p.to_dict())
    assert isinstance(log_p.to_dataframe().index, pd.PeriodIndex)


def test_duplicates_change_no_number_and_same_params_new_returns_adds_try(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    s0 = pd.Series(rng.normal(0.0, 0.01, size=64))
    s1 = pd.Series(rng.normal(0.0, 0.01, size=64))
    log = TryLog(tmp_path / "tries")

    id0 = log.add(s0, params={"fast": 5, "slow": 20}, name="first")
    # Same params and values with different name, meta, key order, and array vs RangeIndex Series.
    id0_dup = log.add(
        s0.to_numpy(),
        params={"slow": 20, "fast": 5},
        name="renamed",
        meta={"note": "repeat"},
    )
    assert id0_dup == id0

    # -0.0 and 0.0 hash identically, and params=None equals params={}.
    id_zero_a = log.add([0.0, 0.01, -0.01], params=None)
    id_zero_b = log.add([-0.0, 0.01, -0.01], params={})
    assert id_zero_a == id_zero_b

    # Same params with different returns is a new try; different params with same returns too.
    id_diff_ret = log.add(s1, params={"fast": 5, "slow": 20}, name="rerun")
    id_diff_param = log.add(s0, params={"fast": 6, "slow": 20}, name="other")
    assert len({id0, id_zero_a, id_diff_ret, id_diff_param}) == 4

    clean_log = TryLog(tmp_path / "clean")
    clean_log.add(s0, params={"fast": 5, "slow": 20})
    clean_log.add(s1, params={"fast": 5, "slow": 20})
    before = clean_log.audit(n_boot=100, pbo_blocks=8, seed=0)
    clean_log.add(s0, params={"fast": 5, "slow": 20})
    clean_log.add(s0.to_numpy(), params={"slow": 20, "fast": 5}, name="copy")
    after = clean_log.audit(n_boot=100, pbo_blocks=8, seed=0)
    assert after.to_dict() == before.to_dict()
    assert len(list((tmp_path / "clean" / "tries").glob("*.json"))) == 2


def test_unaligned_flat_and_short_tries_stay_in_n_trials_and_variance(tmp_path: Path) -> None:
    df = _make_returns_df(n_obs=64, n_trials=3, seed=21)
    rng = np.random.default_rng(22)
    shifted_dates = pd.date_range("2023-06-01", periods=64, freq="B")
    shifted = pd.Series(rng.normal(0.002, 0.015, size=64), index=shifted_dates)
    plain = rng.normal(-0.001, 0.02, size=50)
    two_obs = np.array([0.01, -0.02])
    one_obs = np.array([0.01])
    flat = pd.Series(np.zeros(64), index=df.index)

    log = TryLog(tmp_path / "tries")
    for col in df.columns:
        log.add(df[col], params={"name": col}, name=col)
    log.add(shifted, params={"name": "shifted"}, name="shifted")
    log.add(plain, params={"name": "plain"}, name="plain")
    log.add(two_obs, params={"name": "two"}, name="two")
    log.add(one_obs, params={"name": "one"}, name="one")
    log.add(flat, params={"name": "flat"}, name="flat")

    report = log.audit(n_boot=100, pbo_blocks=8, seed=0)
    assert report.n_observed_trials == 3
    assert report.n_trials == 8

    # All 6 varying tries with >= 2 periods contribute to sr_variance; flat and 1-obs do not.
    sharpes = [
        _single_sharpe(tuple(df["s0"])),
        _single_sharpe(tuple(df["s1"])),
        _single_sharpe(tuple(df["s2"])),
        _single_sharpe(tuple(shifted)),
        _single_sharpe(tuple(plain)),
        _single_sharpe(tuple(two_obs)),
    ]
    assert report.dsr.sr_variance == pytest.approx(float(np.var(sharpes, ddof=1)))
    assert report.try_log is not None
    assert report.try_log["n_aligned"] == 3
    assert report.try_log["n_unaligned"] == 2
    assert report.try_log["n_flat"] == 1
    assert report.try_log["n_too_short"] == 2
    assert report.try_log["n_sharpes_in_variance"] == 6
    reasons = {item["name"]: item["reason"] for item in report.try_log["excluded"]}
    assert reasons == {
        "shifted": "different_dates",
        "plain": "different_index_type",
        "two": "too_short",
        "one": "too_short",
        "flat": "flat",
    }

    text = report.explain()
    assert "PBO, SPA and StepM are left out." in text
    assert "5 logged tries were kept out of the aligned table and counted in n_trials=8." in text
    assert "A try log cannot see runs made before logging started" in text
    assert "5 tries could not join the aligned table" in report.to_markdown()


def test_duplicate_display_names_are_disambiguated(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    log = TryLog(tmp_path / "tries")
    id_a = log.add(rng.normal(0.0, 0.01, size=40), params={"x": 1}, name="same")
    id_b = log.add(rng.normal(0.0, 0.01, size=40), params={"x": 1}, name="same")
    frame = log.to_dataframe()
    assert list(frame.columns) == [f"same [{id_a[:8]}]", f"same [{id_b[:8]}]"]


def test_remove_leaves_tombstone_and_reports_count(tmp_path: Path) -> None:
    df = _make_returns_df(n_obs=40, n_trials=3, seed=13)
    log = TryLog(tmp_path / "tries")
    ids = [log.add(df[col], params={"col": col}, name=col) for col in df.columns]

    tombstone = log.remove(ids[2], reason="data bug")
    assert tombstone.is_file()
    assert (log.tries_dir / f"{ids[2]}.json").is_file()
    # Removing again keeps the first tombstone.
    first_bytes = tombstone.read_bytes()
    log.remove(ids[2], reason="second reason")
    assert tombstone.read_bytes() == first_bytes
    # Re-adding leaves the tombstone in place and does not resurrect the try.
    assert log.add(df["s2"], params={"col": "s2"}, name="s2") == ids[2]

    report = log.audit(n_boot=100, pbo_blocks=8, seed=0)
    assert report.n_trials == 2
    assert report.n_observed_trials == 2
    assert report.try_log is not None
    assert report.try_log["n_removed"] == 1
    assert "1 try was removed" in report.explain()
    assert "1 try was removed" in " ".join(report.notes)

    with pytest.raises(ValueError, match="64-character"):
        log.remove("not-a-hash")
    with pytest.raises(ValueError, match="not found"):
        log.remove("0" * 64)


def test_validation_and_corrupted_file_errors(tmp_path: Path) -> None:
    log = TryLog(tmp_path / "tries")
    with pytest.raises(ValueError, match="DataFrame"):
        log.add(_make_returns_df(10, 2))
    with pytest.raises(ValueError, match="one-dimensional"):
        log.add(np.zeros((5, 2)))
    with pytest.raises(ValueError, match="NaN or infinite"):
        log.add([0.01, np.nan, -0.01])
    with pytest.raises(ValueError, match="NaN or infinite"):
        log.add([0.01, np.inf, -0.01])
    with pytest.raises(ValueError, match="finite numbers"):
        log.add([0.01, -0.01, 0.02], params={"x": float("nan")})
    with pytest.raises(ValueError, match="unsupported type"):
        log.add([0.01, -0.01, 0.02], params={"x": object()})
    with pytest.raises(ValueError, match="keys must be strings"):
        log.add([0.01, -0.01, 0.02], params={1: "bad"})  # type: ignore[dict-item]

    bad_dates = pd.Series(
        [0.01, -0.01, 0.02],
        index=pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]),
    )
    with pytest.raises(ValueError, match="time order"):
        log.add(bad_dates)

    # Empty folder fails to audit without creating anything.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no varying tries"):
        TryLog(empty).audit()

    # Only flat tries fails cleanly.
    flat_only = TryLog(tmp_path / "flat_only")
    flat_only.add([0.0, 0.0, 0.0, 0.0], params={"flat": True})
    with pytest.raises(ValueError, match="1 flat"):
        flat_only.audit()

    # Leftover temp files from killed writers are ignored; corrupt hash files raise.
    log.add([0.01, -0.02, 0.03, -0.01], params={"ok": 1})
    (log.tries_dir / ".tmp-9999-partial.tmp").write_text("{truncated")
    (log.removed_dir).mkdir(parents=True, exist_ok=True)
    (log.removed_dir / ".tmp-9999-partial.tmp").write_text("{truncated")
    assert len(log.entries()) == 1
    assert log.removed_ids() == set()

    bad_file = log.tries_dir / f"{'a' * 64}.json"
    bad_file.write_text('{"schema": "wrong"}')
    with pytest.raises(ValueError, match="invalid try record"):
        log.entries()


def test_parallel_writers_and_leftover_tmp_lose_no_try(tmp_path: Path) -> None:
    log_dir = tmp_path / "parallel"
    script = (
        "import sys, numpy as np\n"
        "from overfit_audit import TryLog\n"
        "log = TryLog(sys.argv[1])\n"
        "worker = int(sys.argv[2])\n"
        "for k in range(15):\n"
        "    rng = np.random.default_rng(1000 + k)\n"
        "    vals = rng.normal(0.0, 0.01, size=20)\n"
        "    log.add(vals, params={'shared': k})\n"
        "    rng_w = np.random.default_rng(worker * 100 + k)\n"
        "    log.add(rng_w.normal(0.0, 0.01, size=20), params={'w': worker, 'k': k})\n"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", script, str(log_dir), str(w)]) for w in range(4)
    ]
    for proc in procs:
        assert proc.wait(timeout=30) == 0

    # Simulate a process killed mid-write leaving a partial hidden temp file.
    (log_dir / "tries" / ".tmp-killed-1234.tmp").write_text('{"schema":')

    log = TryLog(log_dir)
    entries = log.entries()
    # 15 shared tries (deduplicated across 4 workers) + 4 * 15 unique worker tries = 75.
    assert len(entries) == 75
    for entry in entries:
        assert entry.to_dict()["schema"] == TRY_SCHEMA


def test_full_log_keeps_dsr_false_passes_low(tmp_path: Path) -> None:
    # With 300 noise variants, logging every try matches the full table instead of the best 20.
    rng = np.random.default_rng(2027)
    n_searches = 5
    n_variants = 120
    n_obs = 120
    passes_log = 0
    passes_full = 0
    passes_top20 = 0
    for i in range(n_searches):
        data = rng.normal(0.0, 0.01, size=(n_obs, n_variants))
        df = pd.DataFrame(data, columns=[f"v{j}" for j in range(n_variants)])
        log = TryLog(tmp_path / f"search_{i}")
        for j, col in enumerate(df.columns):
            log.add(df[col], params={"j": j}, name=col)
        sharpes = data.mean(axis=0) / data.std(axis=0, ddof=1)
        top20 = np.argsort(sharpes)[-20:]
        log_rep = log.audit(n_boot=50, pbo_blocks=8, seed=i)
        full_rep = audit(df, n_boot=50, pbo_blocks=8, seed=i)
        top_rep = audit(df.iloc[:, top20], n_boot=50, pbo_blocks=8, seed=i)
        assert log_rep.dsr.probability == full_rep.dsr.probability
        passes_log += int(log_rep.dsr.probability >= 0.95)
        passes_full += int(full_rep.dsr.probability >= 0.95)
        passes_top20 += int(top_rep.dsr.probability >= 0.95)
    assert passes_log <= passes_full
    assert passes_log <= passes_top20
    assert passes_log == 0


def test_cli_audits_try_log_folder_and_rejects_bad_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_dir = tmp_path / "tries"
    df = _make_returns_df(n_obs=64, n_trials=4, seed=31)
    log = TryLog(log_dir)
    for col in df.columns:
        log.add(df[col], params={"col": col}, name=col)
    log.add(np.zeros(64), params={"col": "flat"}, name="flat")

    code = main(["audit", str(log_dir), "--n-boot", "100", "--pbo-blocks", "8", "--json"])
    assert code == 0
    out = capsys.readouterr()
    payload = json.loads(out.out)
    assert payload["n_trials"] == 5
    assert payload["n_observed_trials"] == 4
    assert payload["try_log"]["n_flat"] == 1
    assert TRY_LOG_LIMIT == payload["try_log"]["limit_note"]

    code = main(["audit", str(log_dir), "--n-boot", "100", "--pbo-blocks", "8"])
    assert code == 0
    plain = capsys.readouterr().out
    assert "of which the aligned table holds 4" in plain
    assert "A try log cannot see runs made before logging started" in plain

    code = main(["audit", str(log_dir), "--n-trials", "5"])
    assert code == 2
    assert "--n-trials" in capsys.readouterr().err

    code = main(["audit", str(log_dir), "--drop-flat"])
    assert code == 2
    assert "--drop-flat" in capsys.readouterr().err

    missing = tmp_path / "does-not-exist"
    assert main(["audit", str(missing)]) == 2
    capsys.readouterr()

    code = main(["audit", str(log_dir), "--strict", "--n-boot", "200", "--pbo-blocks", "8"])
    assert code in (0, 1)
    capsys.readouterr()
