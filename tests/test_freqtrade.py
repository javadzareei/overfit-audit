"""Tests for the experimental Freqtrade adapter."""

from __future__ import annotations

import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from overfit_audit.adapters import freqtrade

FIXTURES = Path(__file__).parent / "fixtures" / "freqtrade"
BT_JSON = FIXTURES / "backtest-result-2026-01-15_00-00-00.json"
BT_ZIP = FIXTURES / "backtest-result-2026-01-15_00-00-00.zip"
BT_LAST = FIXTURES / ".last_result.json"
HYPEROPT_FILE = FIXTURES / "strategy_SyntheticTrend_2026-01-15_00-00-00.fthypt"


def test_load_backtest_all_formats_match() -> None:
    from_json = freqtrade.load_backtest(BT_JSON)
    from_zip = freqtrade.load_backtest(BT_ZIP)
    from_pointer = freqtrade.load_backtest(BT_LAST)
    from_dir = freqtrade.load_backtest(FIXTURES)

    expected_keys = {"SyntheticTrend", "SyntheticMeanRev"}
    assert set(from_json) == expected_keys
    assert set(from_zip) == expected_keys
    assert set(from_pointer) == expected_keys
    assert set(from_dir) == expected_keys

    for strategy in expected_keys:
        pd.testing.assert_frame_equal(from_json[strategy], from_zip[strategy])
        pd.testing.assert_frame_equal(from_json[strategy], from_pointer[strategy])
        pd.testing.assert_frame_equal(from_json[strategy], from_dir[strategy])

    trend = from_zip["SyntheticTrend"]
    assert len(trend) == 4
    assert isinstance(trend["open_date"].dtype, pd.DatetimeTZDtype)
    assert isinstance(trend["close_date"].dtype, pd.DatetimeTZDtype)
    assert str(trend["close_date"].dt.tz) == "UTC"


def test_daily_returns_matches_hand_computation() -> None:
    trades = freqtrade.load_backtest(BT_ZIP)["SyntheticTrend"]
    ret = freqtrade.daily_returns(trades, starting_balance=1000.0, tz="UTC")

    expected_index = pd.date_range("2026-01-01", "2026-01-04", freq="D", name="date")
    expected = pd.Series(
        [40.0 / 1000.0, 0.0, -52.0 / 1040.0, 98.8 / 988.0],
        index=expected_index,
        name="daily_return",
    )
    pd.testing.assert_series_equal(ret, expected)
    # Compounding daily realised returns recovers final equity exactly.
    assert 1000.0 * float(np.prod(1.0 + ret.to_numpy())) == pytest.approx(1086.8)


def test_daily_returns_respects_timezone() -> None:
    trades = freqtrade.load_backtest(BT_JSON)["SyntheticTrend"]
    # Trade 2 closes at 2026-01-01 23:30 UTC == 2026-01-02 08:30 Asia/Tokyo.
    ret_tokyo = freqtrade.daily_returns(trades, starting_balance=1000.0, tz="Asia/Tokyo")

    expected_index = pd.date_range("2026-01-01", "2026-01-05", freq="D", name="date")
    # Trade 4 closes at 2026-01-04 16:00 UTC == 2026-01-05 01:00 Asia/Tokyo.
    expected = pd.Series(
        [50.0 / 1000.0, -10.0 / 1050.0, -52.0 / 1040.0, 0.0, 98.8 / 988.0],
        index=expected_index,
        name="daily_return",
    )
    pd.testing.assert_series_equal(ret_tokyo, expected)
    assert 1000.0 * float(np.prod(1.0 + ret_tokyo.to_numpy())) == pytest.approx(1086.8)


def test_daily_returns_open_trades_and_empty() -> None:
    trades = pd.DataFrame(
        {
            "close_date": [
                pd.Timestamp("2026-01-01 12:00:00+00:00"),
                pd.NaT,
            ],
            "profit_abs": [25.0, 100.0],
            "is_open": [False, True],
        }
    )
    ret = freqtrade.daily_returns(trades, starting_balance=500.0)
    assert len(ret) == 1
    assert ret.iloc[0] == pytest.approx(25.0 / 500.0)

    empty = freqtrade.daily_returns(trades.iloc[1:], starting_balance=500.0)
    assert empty.empty
    assert empty.dtype == np.float64


def test_daily_returns_validation_errors() -> None:
    trades = freqtrade.load_backtest(BT_JSON)["SyntheticTrend"]

    with pytest.raises(ValueError, match="starting_balance"):
        freqtrade.daily_returns(trades, starting_balance=0.0)
    with pytest.raises(ValueError, match="starting_balance"):
        freqtrade.daily_returns(trades, starting_balance=-100.0)
    with pytest.raises(ValueError, match="starting_balance"):
        freqtrade.daily_returns(trades, starting_balance=True)
    with pytest.raises(ValueError, match="missing required"):
        freqtrade.daily_returns(pd.DataFrame({"profit_abs": [1.0]}), starting_balance=100.0)

    bad_pnl = trades.copy()
    bad_pnl.loc[0, "profit_abs"] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        freqtrade.daily_returns(bad_pnl, starting_balance=1000.0)

    wiped_out = pd.DataFrame(
        {
            "close_date": ["2026-01-01 10:00:00+00:00", "2026-01-02 10:00:00+00:00"],
            "profit_abs": [-100.0, 10.0],
        }
    )
    with pytest.raises(ValueError, match="non-positive"):
        freqtrade.daily_returns(wiped_out, starting_balance=100.0)


def test_load_backtest_renamed_zip_and_errors(tmp_path: Path) -> None:
    # Renamed zip where inner JSON filename differs from archive stem.
    renamed = tmp_path / "renamed-archive.zip"
    with zipfile.ZipFile(renamed, "w") as zf:
        zf.writestr("backtest-result-inner.json", BT_JSON.read_text(encoding="utf-8"))
        zf.writestr("backtest-result-inner_config.json", json.dumps({"timeframe": "1h"}))
    loaded = freqtrade.load_backtest(renamed)
    assert set(loaded) == {"SyntheticTrend", "SyntheticMeanRev"}

    # Empty trades list returns empty DataFrame with timestamp columns.
    empty_bt = tmp_path / "empty.json"
    empty_bt.write_text(json.dumps({"strategy": {"ZeroTrades": {"trades": []}}}), encoding="utf-8")
    empty_loaded = freqtrade.load_backtest(empty_bt)
    assert empty_loaded["ZeroTrades"].empty
    assert {"open_date", "close_date", "profit_abs"}.issubset(empty_loaded["ZeroTrades"].columns)

    with pytest.raises(FileNotFoundError):
        freqtrade.load_backtest(tmp_path / "does_not_exist.zip")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported backtest file extension"):
        freqtrade.load_backtest(bad_ext)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"not_strategy": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid Freqtrade backtest file"):
        freqtrade.load_backtest(bad_json)


def test_corrupt_zip_raises_value_error(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.zip"
    corrupt.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError, match="invalid Freqtrade backtest file"):
        freqtrade.load_backtest(corrupt)


def test_load_hyperopt_fixture() -> None:
    df = freqtrade.load_hyperopt(HYPEROPT_FILE)
    assert len(df) == 4
    assert df["epoch"].tolist() == [1, 2, 3, 4]
    assert df["loss"].tolist() == pytest.approx([0.42, 0.18, 0.95, 100000.0])
    assert df["is_best"].tolist() == [True, True, False, False]

    # Flattened parameters from params_details.
    assert df["param.buy.buy_rsi"].tolist() == [28, 32, 42, 15]
    assert df["param.sell.sell_rsi"].tolist() == [72, 68, 58, 88]
    assert df["param.roi.0"].tolist() == pytest.approx([0.06, 0.05, 0.08, 0.1])
    assert df["param.roi.60"].tolist() == pytest.approx([0.02, 0.015, 0.03, 0.05])
    assert df["param.stoploss.stoploss"].tolist() == pytest.approx([-0.1, -0.08, -0.15, -0.05])

    # Scalar summary metrics present; non-scalar / string metadata excluded.
    assert df["total_trades"].tolist() == [24, 30, 18, 0]
    assert df["sharpe"].tolist() == pytest.approx([0.85, 1.62, -0.45, 0.0])
    assert df["profit_total"].tolist() == pytest.approx([0.035, 0.0868, -0.025, 0.0])
    assert "trades" not in df.columns
    assert "timeframe" not in df.columns


@pytest.mark.parametrize("profit", [True, False])
def test_load_hyperopt_rejects_boolean_fallback(tmp_path: Path, profit: bool) -> None:
    path = tmp_path / "invalid.fthypt"
    record = {"current_epoch": 1, "loss": 0.5, "total_profit": profit}
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="line 1.*total_profit"):
        freqtrade.load_hyperopt(path)


def test_load_hyperopt_fallback_and_errors(tmp_path: Path) -> None:
    minimal = tmp_path / "minimal.fthypt"
    minimal.write_text(
        json.dumps(
            {
                "current_epoch": 1,
                "loss": 0.5,
                "params_dict": {"fast": 10, "slow": 40},
                "total_profit": 0.02,
            }
        )
        + "\n\n",
        encoding="utf-8",
    )
    df = freqtrade.load_hyperopt(minimal)
    assert len(df) == 1
    assert df.loc[0, "param.fast"] == 10
    assert df.loc[0, "param.slow"] == 40
    assert df.loc[0, "profit_total"] == pytest.approx(0.02)

    with pytest.raises(FileNotFoundError):
        freqtrade.load_hyperopt(tmp_path / "missing.fthypt")

    empty = tmp_path / "empty.fthypt"
    empty.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="no epoch records"):
        freqtrade.load_hyperopt(empty)

    corrupt = tmp_path / "corrupt.fthypt"
    corrupt.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        freqtrade.load_hyperopt(corrupt)


@pytest.mark.parametrize("field", ["current_epoch", "loss"])
def test_load_hyperopt_null_epoch_or_loss_names_line(tmp_path: Path, field: str) -> None:
    good = {"current_epoch": 1, "loss": 0.5}
    bad = {"current_epoch": 2, "loss": 0.4, field: None}
    path = tmp_path / "null.fthypt"
    path.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2 of"):
        freqtrade.load_hyperopt(path)


def _write_hyperopt(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "epochs.fthypt"
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    return path


def test_load_hyperopt_known_version_no_warning(tmp_path: Path) -> None:
    path = _write_hyperopt(
        tmp_path, [{"fthypt_fileversion": 2, "current_epoch": 1, "loss": 0.5}]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = freqtrade.load_hyperopt(path)
    assert len(df) == 1


def test_load_hyperopt_unknown_version_warns_once_and_loads(tmp_path: Path) -> None:
    path = _write_hyperopt(
        tmp_path,
        [
            {"fthypt_fileversion": 3, "current_epoch": 1, "loss": 0.5},
            {"fthypt_fileversion": 3, "current_epoch": 2, "loss": 0.4},
        ],
    )
    with pytest.warns(UserWarning, match="fthypt_fileversion 3") as caught:
        df = freqtrade.load_hyperopt(path)
    assert len(caught) == 1
    assert df["epoch"].tolist() == [1, 2]


def test_load_hyperopt_missing_version_no_warning(tmp_path: Path) -> None:
    path = _write_hyperopt(tmp_path, [{"current_epoch": 1, "loss": 0.5}])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = freqtrade.load_hyperopt(path)
    assert len(df) == 1


@pytest.mark.parametrize("version", [[3], {"major": 3}])
def test_load_hyperopt_unhashable_version_warns_and_loads(
    tmp_path: Path, version: object
) -> None:
    path = _write_hyperopt(
        tmp_path,
        [{"fthypt_fileversion": version, "current_epoch": 1, "loss": 0.5}],
    )
    with pytest.warns(UserWarning, match="fthypt_fileversion"):
        df = freqtrade.load_hyperopt(path)
    assert len(df) == 1


def test_daily_returns_unknown_timezone() -> None:
    trades = pd.DataFrame({"close_date": ["2026-01-01"], "profit_abs": [1.0]})
    with pytest.raises(ValueError, match="Mars/Base"):
        freqtrade.daily_returns(trades, starting_balance=100.0, tz="Mars/Base")


def _copy_backtest(tmp_path: Path) -> Path:
    target = tmp_path / BT_JSON.name
    target.write_bytes(BT_JSON.read_bytes())
    return target


@pytest.mark.parametrize("pointer_name", [".last_result.json", "custom_pointer.json"])
def test_pointer_refuses_paths_outside_its_directory(tmp_path: Path, pointer_name: str) -> None:
    outside = _copy_backtest(tmp_path)
    folder = tmp_path / "results"
    folder.mkdir()
    pointer = folder / pointer_name
    for latest in ("../" + outside.name, str(outside)):
        pointer.write_text(json.dumps({"latest_backtest": latest}), encoding="utf-8")
        with pytest.raises(ValueError, match="same directory"):
            freqtrade.load_backtest(pointer)


def test_pointer_refuses_symlink_leaving_its_directory(tmp_path: Path) -> None:
    outside = _copy_backtest(tmp_path)
    folder = tmp_path / "results"
    folder.mkdir()
    link = folder / "linked.json"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks not available")
    (folder / ".last_result.json").write_text(
        json.dumps({"latest_backtest": link.name}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="same directory"):
        freqtrade.load_backtest(folder)


def test_pointer_still_follows_a_file_beside_it(tmp_path: Path) -> None:
    target = _copy_backtest(tmp_path)
    (tmp_path / ".last_result.json").write_text(
        json.dumps({"latest_backtest": target.name}), encoding="utf-8"
    )
    assert set(freqtrade.load_backtest(tmp_path)) == {"SyntheticTrend", "SyntheticMeanRev"}


def test_size_limit_applies_to_json_zip_and_hyperopt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(freqtrade, "MAX_EXPORT_BYTES", 64)
    with pytest.raises(ValueError, match="byte limit"):
        freqtrade.load_backtest(BT_JSON)
    with pytest.raises(ValueError, match="byte limit"):
        freqtrade.load_backtest(BT_ZIP)
    with pytest.raises(ValueError, match="byte limit"):
        freqtrade.load_hyperopt(HYPEROPT_FILE)


def test_zip_member_size_is_checked_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A highly compressible member: small on disk, large once unpacked.
    archive = tmp_path / "backtest-result-big.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("backtest-result-big.json", " " * 200_000 + "{}")
    assert archive.stat().st_size < 10_000
    monkeypatch.setattr(freqtrade, "MAX_EXPORT_BYTES", 100_000)
    with pytest.raises(ValueError, match="byte limit"):
        freqtrade.load_backtest(archive)


# Fixtures written by the tagged 2026.11 release (see tests/fixtures/freqtrade/README.md).

BT2026_ZIP = FIXTURES / "backtest-result-2026-12-29_01-19-42.zip"
HYPEROPT2026_FILE = FIXTURES / "strategy_SyntheticTrend_2026-12-29_01-20-02.fthypt"


def _release_summary() -> dict:
    import zipfile as _zipfile

    with _zipfile.ZipFile(BT2026_ZIP) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".json") and "_config" not in n)
        data = json.loads(zf.read(name))
    return data["strategy"]["SyntheticTrend"]


def test_release_backtest_export_fixture() -> None:
    tables = freqtrade.load_backtest(BT2026_ZIP)
    assert set(tables) == {"SyntheticTrend"}
    trend = tables["SyntheticTrend"]
    summary = _release_summary()
    assert len(trend) == summary["total_trades"]
    assert isinstance(trend["open_date"].dtype, pd.DatetimeTZDtype)
    assert isinstance(trend["close_date"].dtype, pd.DatetimeTZDtype)
    assert str(trend["close_date"].dt.tz) == "UTC"


def test_release_daily_returns_reconcile_with_total_profit() -> None:
    summary = _release_summary()
    trades = freqtrade.load_backtest(BT2026_ZIP)["SyntheticTrend"]
    ret = freqtrade.daily_returns(trades, starting_balance=1000.0, tz="UTC")

    final = 1000.0 * float(np.prod(1.0 + ret.to_numpy()))
    assert final == pytest.approx(summary["final_balance"], rel=1e-9)
    assert final / 1000.0 - 1.0 == pytest.approx(summary["profit_total"], rel=1e-9)
    # The realised PnL sums agree with the export too.
    assert float(trades["profit_abs"].sum()) == pytest.approx(
        summary["final_balance"] - summary["starting_balance"], rel=1e-9
    )


def test_release_hyperopt_fixture_written_by_the_release() -> None:
    records = [
        json.loads(line)
        for line in HYPEROPT2026_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records
    for record in records:
        assert record["fthypt_fileversion"] == 2
        # Fields the 2026.11 release adds and the adapter does not read.
        assert "params_not_optimized" in record
        assert "results_explanation" in record

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = freqtrade.load_hyperopt(HYPEROPT2026_FILE)
    assert df["epoch"].tolist() == sorted(df["epoch"].tolist())
    assert df["loss"].notna().all()
