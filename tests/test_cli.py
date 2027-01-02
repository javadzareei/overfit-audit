"""The command line: what it reads, what it refuses, and what it says."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import overfit_audit
from overfit_audit import audit
from overfit_audit._explain import LIMITS
from overfit_audit._gate import missed_bars
from overfit_audit._table import looks_like_levels, read_returns
from overfit_audit.cli import main

FAST = ["--n-boot", "1000", "--pbo-blocks", "4"]


def noise(n_obs: int = 120, n_trials: int = 5, seed: int = 0) -> pd.DataFrame:
    values = np.random.default_rng(seed).normal(0.0, 0.01, size=(n_obs, n_trials)).round(6)
    dates = pd.bdate_range("2024-01-01", periods=n_obs, name="date")
    return pd.DataFrame(values, index=dates, columns=[f"rule_{i}" for i in range(n_trials)])


def percent(frame: pd.DataFrame, decimal: str) -> pd.DataFrame:
    return frame.apply(lambda c: c.map(lambda x: f"{x * 100:.4f}%".replace(".", decimal)))


def save(frame: pd.DataFrame, folder: Path, **options: object) -> str:
    path = folder / "trials.csv"
    frame.to_csv(path, **options)
    return str(path)


def refused(capsys: pytest.CaptureFixture[str], *arguments: str) -> str:
    assert main(["audit", *arguments, *FAST]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("overfit-audit: ")
    assert "Traceback" not in captured.err
    return captured.err


def answer(capsys: pytest.CaptureFixture[str], *arguments: str) -> str:
    assert main(["audit", *arguments, *FAST]) == 0
    captured = capsys.readouterr()
    return captured.out


# The first run


def test_example_then_audit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = str(tmp_path / "trials.csv")
    assert main(["example", path]) == 0
    assert f"overfit-audit audit {path}" in capsys.readouterr().out
    assert read_returns(path).returns.shape == (750, 40)
    text = answer(capsys, path, "--periods-per-year", "252")
    assert "750 rows from 2021-01-04 to 2023-11-17, strategies: 40" in text
    assert "Tries counted: 40, one for each column. Tried more? Add --n-trials." in text
    assert "RESULT: this could be luck." in text
    assert "a year)" in text


def test_guide_shows_the_real_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    guide = Path(__file__).resolve().parent.parent / "docs" / "command-line.md"
    if not guide.is_file():
        pytest.skip("the guide is not available")
    path = str(tmp_path / "trials.csv")
    main(["example", path])
    capsys.readouterr()
    # The first lines do not depend on the number of bootstrap draws or blocks.
    text = answer(capsys, path, "--periods-per-year", "252")
    shown = guide.read_text(encoding="utf-8").split("```text\n")[1].split("```")[0]
    assert shown.startswith("RESULT: ")
    assert shown in text


def test_example_never_overwrites(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "mine.csv"
    path.write_text("keep me", encoding="utf-8")
    assert main(["example", str(path)]) == 2
    assert "exists already" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == "keep me"


def test_module_entry_point() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "overfit_audit", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == f"overfit-audit {overfit_audit.__version__}"


# Output


@pytest.mark.parametrize("options", [[], ["--json"], ["--markdown"]])
def test_reader_closes_pipe_early(tmp_path: Path, options: list[str]) -> None:
    path = save(noise(), tmp_path)
    # Close the reader before the child can write, without racing a real head process.
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "wb") as pipe:
        done = subprocess.run(
            [sys.executable, "-m", "overfit_audit", "audit", path, *options, *FAST],
            stdout=pipe,
            stderr=subprocess.PIPE,
            text=True,
        )
    assert done.stderr == ""
    assert done.returncode == 0


def test_json_is_to_dict_and_markdown_is_to_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = save(noise(), tmp_path)
    expected = audit(read_returns(path).returns, n_boot=1000, pbo_blocks=4)
    assert json.loads(answer(capsys, path, "--json")) == expected.to_dict()
    assert answer(capsys, path, "--markdown") == expected.to_markdown() + "\n"


def test_selected_is_a_name_even_when_names_are_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = save(noise().set_axis(["3", "2", "1", "0", "20"], axis=1), tmp_path)
    assert json.loads(answer(capsys, path, "--selected", "0", "--json"))["selected"] == "0"
    assert "did you mean '20'" in refused(capsys, path, "--selected", "200")


# Files that are read, with the same result as the plain one


@pytest.mark.parametrize(
    ("change", "note"),
    [
        (lambda f: f.to_csv(), None),
        (lambda f: f.to_csv(index=False), None),
        (lambda f: f.reset_index(drop=True).to_csv(), None),
        (lambda f: "\ufeff" + f.to_csv(), None),
        (lambda f: f.to_csv(sep=";", decimal=","), None),
        (lambda f: f.to_csv(sep="\t"), None),
        (lambda f: f.to_csv(sep="\t", decimal=","), None),
        (lambda f: f.to_csv(date_format="%d/%m/%Y"), None),
        (lambda f: f.to_csv(sep=";", decimal=",", date_format="%d.%m.%Y"), None),
        (lambda f: f.iloc[::-1].to_csv(), "turned around"),
        (lambda f: percent(f, ".").to_csv(), "Percent signs"),
        (lambda f: percent(f, ",").to_csv(sep=";"), "Percent signs"),
        (lambda f: pd.concat([f.iloc[:1] * np.nan, f]).reset_index(drop=True).to_csv(), "empty"),
    ],
    ids=[
        "dates",
        "no dates",
        "row numbers",
        "byte order mark",
        "semicolons",
        "tabs",
        "tabs with decimal commas",
        "day first",
        "day first with dots and decimal commas",
        "newest first",
        "percent",
        "percent with decimal commas",
        "empty first row",
    ],
)
def test_harmless_differences(change, note: str | None, tmp_path: Path) -> None:
    frame = noise()
    path = tmp_path / "trials.csv"
    path.write_text(change(frame), encoding="utf-8")
    table = read_returns(str(path))
    np.testing.assert_allclose(table.returns.to_numpy(), frame.to_numpy(), atol=1e-12)
    assert list(table.returns.columns) == list(frame.columns)
    assert len(table.notes) == (note is not None)
    if note is not None:
        assert note in table.notes[0]


@pytest.mark.parametrize("sep", [",", ";", "\t"])
@pytest.mark.parametrize("name", ["ma(5,10,20)", "a;b;c;d", "a\tb\tc"])
def test_names_may_hold_separators(sep: str, name: str, tmp_path: Path) -> None:
    frame = noise(n_trials=1).set_axis([name], axis=1)
    table = read_returns(save(frame, tmp_path, sep=sep))
    assert list(table.returns.columns) == [name]
    np.testing.assert_allclose(table.returns.to_numpy(), frame.to_numpy())


def test_one_column_with_decimal_commas(tmp_path: Path) -> None:
    path = tmp_path / "one.csv"
    path.write_text("best\n0,01\n-0,02\n0,03\n", encoding="utf-8")
    assert read_returns(str(path)).returns["best"].tolist() == [0.01, -0.02, 0.03]


@pytest.mark.parametrize(
    "text",
    [
        "ma(5,10,20);b\n0,01;0,02\n-0,02;0,03\n0,03;-0,01\n",
        "date;ma(5,10);b\n2024-01-01;0,01;0,02\n2024-01-02;-0,02;0,03\n2024-01-03;0,03;-0,01\n",
        "date;ma(5,10)\n2024-01-01;0,01\n2024-01-02;-0,02\n2024-01-03;0,03\n",
        "date\tma(5,10)\n2024-01-01\t0,01\n2024-01-02\t-0,02\n2024-01-03\t0,03\n",
    ],
    ids=["no dates", "dates", "one column", "tabs"],
)
def test_unquoted_names_with_commas_next_to_decimal_commas(text: str, tmp_path: Path) -> None:
    path = tmp_path / "trials.csv"
    path.write_text(text, encoding="utf-8")
    returns = read_returns(str(path)).returns
    assert str(returns.columns[0]).startswith("ma(5,10")
    assert returns.iloc[:, 0].tolist() == [0.01, -0.02, 0.03]


@pytest.mark.parametrize("date_format", ["%d %b %Y", "%b %d %Y", "%d-%b-%y"])
def test_file_that_starts_in_may(date_format: str, tmp_path: Path) -> None:
    frame = noise()
    frame.index = pd.date_range("2024-05-20", periods=len(frame), name="date")
    table = read_returns(save(frame, tmp_path, date_format=date_format))
    np.testing.assert_allclose(table.returns.to_numpy(), frame.to_numpy())


def test_large_files_say_that_they_take_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("overfit_audit.cli._LARGE", 1000)
    assert main(["audit", save(noise(), tmp_path), *FAST]) == 0
    assert "--n-boot 500 is faster" in capsys.readouterr().err


@pytest.mark.parametrize("options", [[], ["--json"], ["--markdown"]])
def test_few_draws_are_explained_without_a_python_warning(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], options: list[str]
) -> None:
    path = save(noise(), tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert main(["audit", path, "--n-boot", "999", "--pbo-blocks", "4", *options]) == 0
    captured = capfd.readouterr()
    note = "Bootstrap draws: 999. That is fine for a first look"
    assert note in (captured.err if options else captured.out)
    assert main(["audit", path, *FAST, *options]) == 0
    captured = capfd.readouterr()
    assert "Bootstrap draws" not in captured.out + captured.err


def test_standard_input(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(noise().to_csv()))
    assert answer(capsys, "-").startswith("standard input: 120 rows from 2024-01-01")


def test_index_col_by_name(tmp_path: Path) -> None:
    frame = noise()
    path = save(frame.reset_index()[[*frame.columns, "date"]], tmp_path, index=False)
    with pytest.raises(ValueError, match="column 'date' holds text such as '2024-01-01'"):
        read_returns(path)
    assert read_returns(path, index_col="date").first == "2024-01-01"
    with pytest.raises(ValueError, match="there is no column 'day'"):
        read_returns(path, index_col="day")


# A date column must never count as a strategy

DAYS = pd.bdate_range("2024-01-01", periods=120)
UNIX = 1_704_067_200 + 86_400 * np.arange(120)
DATE_COLUMNS = {
    "Unix seconds": UNIX,
    "Unix milliseconds": UNIX * 1000,
    "Unix nanoseconds": UNIX * 10**9,
    "Unix seconds with a fraction": UNIX + 0.25,
    "year, month, day": DAYS.strftime("%Y%m%d").astype(int),
    "day numbers of a spreadsheet": 45_292 + np.arange(120),
    "spreadsheet times": 45_292 + np.arange(120) / 24,
    "bar numbers": np.arange(120),
}


def equity(n_obs: int = 120) -> pd.DataFrame:
    return (100.0 * (1.0 + noise(n_obs)).cumprod()).reset_index(drop=True).round(4)


@pytest.mark.parametrize("newest_first", [False, True])
@pytest.mark.parametrize("dates", DATE_COLUMNS.values(), ids=DATE_COLUMNS.keys())
def test_numeric_dates_are_not_audited(
    dates: Any, newest_first: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = equity()
    frame.insert(0, "ts", dates)
    if newest_first:
        frame = frame.iloc[::-1]
    path = save(frame, tmp_path, index=False)
    for options in ([], ["--values", "equity"], ["--values", "equity", "--strict"]):
        message = refused(capsys, path, *options)
        assert "the column 'ts' looks like dates or row numbers" in message
        assert "call it 'date', or add --index-col ts on the command line." in message
        assert "account values" not in message

    # Each way out that the message names works, and the first two give the same answer.
    by_option = read_returns(path, index_col="ts", values="equity")
    renamed = save(frame.rename(columns={"ts": "date"}), tmp_path, index=False)
    by_name = read_returns(renamed, values="equity")
    pd.testing.assert_frame_equal(by_option.returns, by_name.returns)
    assert list(by_name.returns.columns) == [f"rule_{i}" for i in range(5)]
    if np.min(dates) > 0:  # bar number 0 is no account value
        path = save(frame, tmp_path, index=False)
        kept = read_returns(path, values="equity", all_strategies=True)
        assert list(kept.returns.columns) == ["ts", *by_name.returns.columns]


def test_the_calendar_does_not_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Noise next to Unix seconds used to end with PASS, and with 'ts' as the winner."""
    frame = equity(500)
    frame.insert(0, "ts", 1_700_000_000 + 86_400 * np.arange(500))
    arguments = ["audit", save(frame, tmp_path, index=False), "--values", "equity", "--strict"]
    assert main([*arguments, *FAST, "--n-boot", "2000"]) == 2
    assert main([*arguments, *FAST, "--n-boot", "2000", "--index-col", "ts"]) == 1
    assert "FAIL" in capsys.readouterr().err
    # The trap is real: only a user who insists gets there.
    assert main([*arguments, *FAST, "--n-boot", "2000", "--all-strategies"]) == 0
    assert "Audited: 'ts'" in capsys.readouterr().out


@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("dates", ["Unix seconds", "year, month, day"])
def test_dates_out_of_order_or_repeated_are_not_audited(
    dates: str, repeated: bool, tmp_path: Path
) -> None:
    frame = equity()
    order = np.arange(120) // 2 if repeated else np.random.default_rng(0).permutation(120)
    frame.insert(0, "trade_date", np.asarray(DATE_COLUMNS[dates])[order])
    path = save(frame, tmp_path, index=False)
    with pytest.raises(ValueError, match="'trade_date' looks like dates"):
        read_returns(path)
    with pytest.raises(ValueError, match="more than once" if repeated else "not in order"):
        read_returns(path, index_col="trade_date")


def test_dates_with_a_decimal_comma_are_not_audited(tmp_path: Path) -> None:
    frame = equity()
    seconds = 1_700_000_000.5 + 60 * np.arange(120)
    frame.insert(0, "ts", [f"{second:.1f}".replace(".", ",") for second in seconds])
    path = save(frame, tmp_path, index=False, sep=";", decimal=",")
    with pytest.raises(ValueError, match="'ts' looks like dates"):
        read_returns(path)


def test_a_strategy_called_index_is_not_a_row_counter(tmp_path: Path) -> None:
    frame = noise().reset_index()
    frame.insert(1, "index", np.tile([0, 1], 60))  # steps of one, but up and down
    path = save(frame, tmp_path, index=False)
    table = read_returns(path, index_col="date")
    assert list(table.returns.columns) == ["index", *noise().columns]
    assert table.notes == []
    frame["index"] = np.arange(120)[::-1]
    table = read_returns(save(frame, tmp_path, index=False), index_col="date")
    assert list(table.returns.columns) == list(noise().columns)
    assert table.notes == ["A column that only counts the rows was left out."]


def test_dates_behind_the_row_numbers_of_pandas(tmp_path: Path) -> None:
    frame = equity()
    frame.insert(0, "open time", DATE_COLUMNS["Unix milliseconds"])
    path = save(frame, tmp_path)  # to_csv() without index=False: an unnamed column comes first
    with pytest.raises(ValueError, match="'open time' looks like .* --index-col \"open time\""):
        read_returns(path)
    table = read_returns(path, index_col="open time", values="equity")
    assert list(table.returns.columns) == [f"rule_{i}" for i in range(5)]
    assert table.first == str(DATE_COLUMNS["Unix milliseconds"][1])
    assert "A column that only counts the rows was left out." in table.notes


def test_second_date_column(tmp_path: Path) -> None:
    frame = noise().assign(unix=UNIX)
    with pytest.raises(ValueError, match="'unix' looks like .* Take it out of the file"):
        read_returns(save(frame, tmp_path))
    months = noise().assign(month=noise().index.month)  # goes 1, 1, ..., 2, 2, ...
    with pytest.raises(ValueError, match="'month' looks like dates"):
        read_returns(save(months, tmp_path))


def test_strategies_are_not_taken_for_dates(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    steps = rng.normal(0.0004, 0.01, size=(250, 60))
    won = np.zeros((250, 3))
    won[[40, 90, 200], [0, 1, 2]] = 500
    columns = {
        "returns": pd.DataFrame(steps),
        "whole percent": pd.DataFrame(np.round(100 * steps) + (np.arange(250) == 5)[:, None]),
        "account in cents": pd.DataFrame(10_000 * np.cumprod(1 + steps, axis=0)).round(2),
        "account in whole units": pd.DataFrame(50_000 * np.cumprod(1 + steps, axis=0)).round(),
        "account of a billion": pd.DataFrame(2e9 * np.cumprod(1 + steps, axis=0)).round(-3),
        "account of 20 million": pd.DataFrame(20_240_000 * np.cumprod(1 + steps, axis=0)).round(),
        "one winning trade": pd.DataFrame(10_000 + np.cumsum(won, axis=0)),
        "one winning trade, large": pd.DataFrame(2e9 + 60_000 * np.cumsum(won, axis=0)),
    }
    for name, frame in columns.items():
        for text in ("%.10g", "%d") if (frame % 1 == 0).all(axis=None) else ("%.10g",):
            path = save(frame.add_prefix("rule_"), tmp_path, index=False, float_format=text)
            kind: Any = "returns" if frame.min().min() < 0 else "equity"
            table = read_returns(path, values=kind)
            assert table.returns.shape[1] == frame.shape[1], name
            assert table.first is None, name


def test_an_account_that_never_falls_needs_a_word(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = equity()
    frame.insert(0, "steady", 10_000 + 7 * np.arange(120))
    path = save(frame, tmp_path, index=False)
    assert "add --all-strategies" in refused(capsys, path, "--values", "equity")
    text = answer(capsys, path, "--values", "equity", "--all-strategies")
    assert "strategies: 6" in text


# Files that are refused


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "the file is empty"),
        ("a,b\n", "only one line"),
        ("PK\x00\x01", "not a plain text file"),
        ("date,a\n2024-01-01,0.1,0.2\n", "2 name(s) but the next one has 3 value(s)"),
        ("2024-01-01,0.01\n2024-01-02,0.02\n", "first line looks like data"),
        ("name,2024-01-01,2024-01-02\na,0.1,0.2\n", "on its side"),
        ("date\n2024-01-01\n2024-01-02\n", "no column of returns"),
        ("date,a\n2024-01-01,0.1\n2024-01-01,0.2\n", "2024-01-01 appears more than once"),
        ("date,a\n2024-01-03,0.1\n2024-01-01,0.2\n2024-01-02,0.1\n", "not in order of time"),
        ("date,a\n2024-01-01,0.1\n2024-01-02,0.2\nTotal,0.3\n", "row 3 has 'Total'"),
        ("a,b\n0.1,0.2\n0.1\n0.2,0.1\n", "column 'b' has 1 empty"),
        ("a\n0.1\n0.2\n", "at least 3 are needed"),
        ("a\nyes%\n0.2%\n", "percentages that are not numbers"),
    ],
)
def test_broken_files(
    text: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "broken.csv"
    path.write_text(text, encoding="utf-8")
    assert message in refused(capsys, str(path), "--n-trials", "1")


@pytest.mark.parametrize(
    "text",
    [
        "a,b\n0.01,0.02\n0.01,hello\n0.0,0.01\n0.02,world\n",
        "a;b\n0,01;0,02\n0,01;hello\n0,0;0,01\n0,02;world\n",
    ],
    ids=["decimal point", "decimal comma"],
)
def test_text_error_names_first_non_numeric_value(
    text: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "broken.csv"
    path.write_text(text, encoding="utf-8")
    assert "column 'b' holds text such as 'hello'" in refused(capsys, str(path))


def test_text_error_falls_back_when_all_values_are_readable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "broken.csv"
    # Mixing decimal signs leaves a text column even though each normalized value is numeric.
    path.write_text("a;b\n0,01;0,02\n0,01;0.03\n0,0;0,01\n0,02;0,04\n", encoding="utf-8")
    assert "column 'b' holds text such as '0,02'" in refused(capsys, str(path))


@pytest.mark.parametrize("values", ["returns", "equity"])
@pytest.mark.parametrize("sep", ["-", "/", "."])
def test_unsorted_dates_are_not_read_day_first(sep: str, values: Any, tmp_path: Path) -> None:
    # Read as year, day, month these three would be in order: 2 Jan, 1 Feb, 3 Mar.
    dates = [sep.join(date) for date in (("2024", "02", "01"), ("2024", "01", "02"))]
    dates.append(sep.join(("2024", "03", "03")))
    path = tmp_path / "unsorted.csv"
    rows = "".join(f"{date},{value}\n" for date, value in zip(dates, (1.1, 1.0, 1.2), strict=True))
    path.write_text("date,a\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError, match="not in order of time"):
        read_returns(str(path), values=values)


def test_missing_header(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert "looks like data" in refused(capsys, save(noise(), tmp_path, header=False, index=False))


@pytest.mark.parametrize("labels", [["5", "10", "20", "50", "100"], ["0.5", "1.5", "2", "3", "4"]])
def test_parameter_values_are_fine_as_names(labels: list[str], tmp_path: Path) -> None:
    path = save(noise().set_axis(labels, axis=1), tmp_path, index=False)
    assert list(read_returns(path).returns.columns) == labels


def test_binary_and_missing_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "trials.xlsx"
    path.write_bytes(b"PK\x03\x04\xff\xfe")
    assert "export it as CSV" in refused(capsys, str(path))
    assert "cannot open" in refused(capsys, str(tmp_path / "nothing.csv"))


def test_gap_names_the_column_and_the_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = noise()
    frame.iloc[3, 1] = np.nan
    frame.iloc[5:7, 2] = np.nan
    message = refused(capsys, save(frame, tmp_path))
    assert "column 'rule_1' has 1 empty or infinite value(s), the first at 2024-01-04" in message
    assert "(1 more column(s) have gaps too)" in message


def test_flat_columns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = save(noise().assign(never=0.0), tmp_path)
    assert "'never' never change" in refused(capsys, path)
    text = answer(capsys, path, "--drop-flat")
    assert "strategies: 5" in text
    assert "Left out because they never change: 'never'." in text
    only_flat = save(noise()[["rule_0"]] * 0.0, tmp_path)
    assert "--drop-flat" not in refused(capsys, only_flat, "--drop-flat", "--n-trials", "1")


# Account values instead of returns


@pytest.mark.parametrize("start", [1.0, 100_000.0])
def test_account_values_are_refused_and_converted(
    start: float, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = noise()
    equity = start * (1.0 + frame).cumprod()
    # The trap this guards against: taken as returns, noise looks like a triumph.
    assert audit(equity, n_boot=1000, pbo_blocks=4, values="returns").dsr.probability > 0.999
    path = save(equity, tmp_path)
    message = refused(capsys, path)
    assert "look like account values or prices" in message
    assert "--values equity" in message
    table = read_returns(path, values="equity")
    np.testing.assert_allclose(table.returns.to_numpy(), frame.to_numpy()[1:], atol=1e-9)
    assert table.first == "2024-01-02"
    assert "uses up the first row" in table.notes[0]


def test_running_profit_from_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = save((1000.0 * noise(n_obs=250, n_trials=3)).cumsum(), tmp_path)
    assert "add your starting capital" in refused(capsys, path)
    assert "zero or less" in refused(capsys, path, "--values", "equity")


def test_values_returns_insists(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steady = noise() + 1.0
    path = save(steady, tmp_path)
    assert "look like account values" in refused(capsys, path)
    assert "RESULT: " in answer(capsys, path, "--values", "returns")
    np.testing.assert_allclose(
        read_returns(path, values="returns").returns.to_numpy(), steady.to_numpy()
    )


def test_ordinary_returns_never_look_like_levels() -> None:
    rng = np.random.default_rng(1)
    for scale in (1e-4, 0.01, 1.0, 500.0):  # basis points, daily, percent, dollars
        for n_obs in (3, 30, 60, 1000):
            values = rng.standard_t(4, size=(n_obs, 200)) * scale
            assert not any(looks_like_levels(column) for column in values.T if n_obs >= 30)
    smooth = rng.normal(size=1001)
    assert not looks_like_levels(0.6 * smooth[:-1] + smooth[1:])  # smoothed fund returns
    assert not looks_like_levels(np.abs(rng.normal(0.0, 0.0002, 300)))  # a money market fund


# Counting the tries


def test_one_strategy_has_to_state_the_tries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = save(noise(n_trials=1), tmp_path)
    assert "How many variants did you try" in refused(capsys, path)
    text = answer(capsys, path, "--n-trials", "1")
    assert "Tries counted: 1. If you tried other variants first" in text
    assert "Better than zero? (DSR)" in text
    assert "price of the search" not in text


def test_missing_variants_need_a_variance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = noise(n_trials=1)
    path = save(frame, tmp_path)
    assert "--sr-variance no-skill" in refused(capsys, path, "--n-trials", "50")
    result = json.loads(
        answer(capsys, path, "--n-trials", "50", "--sr-variance", "no-skill", "--json")
    )
    assert result["dsr"]["sr_variance"] == pytest.approx(1.0 / (len(frame) - 1))
    result = json.loads(answer(capsys, path, "--n-trials", "50", "--sr-variance", "0.01", "--json"))
    assert result["dsr"]["sr_variance"] == 0.01

    text = answer(capsys, path, "--n-trials", "50", "--sr-variance", "no-skill")
    assert "Tries counted: 50, of which the file holds 1." in text
    assert "Assumed:" in text
    assert "PBO, SPA and StepM are left out." in text.replace("\n  ", " ")
    assert "p = " not in text


def test_too_few_tries(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = save(noise(), tmp_path)
    assert "less than the 5 strategies" in refused(capsys, path, "--n-trials", "2")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_obs", "n_trials", "shared"), [(250, 50, 0.0), (250, 50, 0.8), (60, 5, 0.0)]
)
def test_no_skill_variance_is_strict(n_obs: int, n_trials: int, shared: float) -> None:
    """At most 5 % of lucky winners may reach a DSR of 0.95 when only the winner is known."""
    from overfit_audit.sharpe import deflated_sharpe_ratio, sharpe_std_error

    rng = np.random.default_rng(0)
    passed = 0
    for _ in range(1000):
        own = rng.normal(size=(n_obs, n_trials))
        returns = np.sqrt(1 - shared) * own + np.sqrt(shared) * rng.normal(size=(n_obs, 1))
        best = returns[:, np.argmax(returns.mean(axis=0) / returns.std(axis=0, ddof=1))]
        variance = sharpe_std_error(0.0, n_obs) ** 2
        passed += deflated_sharpe_ratio(best, n_trials, variance).probability >= 0.95
    assert passed <= 50


@pytest.mark.parametrize(
    "arguments",
    [
        ["--n-trials", "0"],
        ["--n-trials", "many"],
        ["--sr-variance", "-1"],
        ["--sr-variance", "nan"],
        ["--periods-per-year", "0"],
        ["--json", "--markdown"],
        ["--values", "prices"],
        ["--strict", "--max-pbo", "50"],
        ["--strict", "--min-dsr", "nan"],
    ],
)
def test_bad_arguments(arguments: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["audit", save(noise(), tmp_path), *arguments])
    assert stopped.value.code == 2


# Pass or fail


def strong() -> pd.DataFrame:
    frame = noise(n_obs=600)
    frame["rule_3"] += 0.004
    return frame


def verdict(
    capsys: pytest.CaptureFixture[str], frame: pd.DataFrame, folder: Path, *options: str
) -> tuple[int, str]:
    """The exit code and the last line on standard error."""
    code = main(["audit", save(frame, folder), "--strict", *FAST, *options])
    return code, capsys.readouterr().err.splitlines()[-1]


def test_strict_passes_a_planted_signal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert verdict(capsys, strong(), tmp_path) == (0, "overfit-audit: PASS")


def test_strict_fails_luck_and_names_every_missed_bar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The PBO is exactly 0.5 here, and the bar says "below".
    code, line = verdict(capsys, noise(seed=1), tmp_path)
    assert code == 1
    assert re.fullmatch(
        r"overfit-audit: FAIL: DSR 0\.\d\d is below 0\.95; PBO 0\.500 is not below 0\.5; "
        r"SPA p-value 0\.\d{4} is not below 0\.05",
        line,
    )


def test_strict_json_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = save(noise(), tmp_path)
    plain = json.loads(answer(capsys, path, "--json"))
    assert "gate" not in plain
    assert main(["audit", path, "--strict", "--json", *FAST]) == 1
    captured = capsys.readouterr()
    gated = json.loads(captured.out)
    gate = gated.pop("gate")
    assert gated == plain
    assert gate["strict"] is True
    assert gate["passed"] is False
    assert captured.err == f"overfit-audit: FAIL: {'; '.join(gate['reasons'])}\n"
    # SPA has three p-values; the text and the gate use the consistent one.
    assert plain["spa"]["p_consistent"] < plain["spa"]["p_upper"]
    assert f"SPA p-value {plain['spa']['p_consistent']:.4f} is not below 0.05" in gate["reasons"]

    table = answer(capsys, path, "--markdown")
    assert main(["audit", path, "--strict", "--markdown", *FAST]) == 1
    assert capsys.readouterr().out == table

    path = save(strong(), tmp_path)
    assert main(["audit", path, "--strict", "--json", *FAST]) == 0
    gate = json.loads(capsys.readouterr().out)["gate"]
    assert gate["strict"] is True
    assert gate["passed"] is True
    assert gate["reasons"] == []
    assert gate["allow_skipped_pbo"] is False
    assert gate["allow_small_sample"] is False
    assert set(gate["checks"]) == {"rows", "dsr", "pbo", "spa"}
    assert all(check["result"] == "met" for check in gate["checks"].values())


def test_strict_and_the_text_agree() -> None:
    seen = set()
    for shift, benchmark in [(0.0, 0.0), (0.002, 0.0), (0.003, 0.0), (0.004, 0.02)]:
        for seed in range(6):
            frame = noise(n_obs=300, seed=seed)
            frame["rule_3"] += shift
            report = audit(frame, benchmark=benchmark, n_boot=1000, pbo_blocks=4)
            result = report.explain().splitlines()[0]
            assert (missed_bars(report) == []) == result.endswith("is an unlikely explanation.")
            seen.add(result)
    assert len(seen) == 3  # luck, checks that disagree, and a pass


def test_strict_at_the_exact_bar() -> None:
    report = audit(strong(), n_boot=1000, pbo_blocks=4)
    assert missed_bars(report) == []
    assert report.pbo is not None

    def with_values(dsr: float = 0.99, pbo: float = 0.1, spa: float = 0.01, rc: float = 0.01):
        return replace(
            report,
            dsr=replace(report.dsr, probability=dsr),
            pbo=replace(report.pbo, pbo=pbo),
            spa=replace(report.spa, p_lower=0.0, p_consistent=spa, p_upper=1.0),
            reality_check=replace(report.reality_check, p_value=rc),
        )

    assert missed_bars(with_values()) == []
    assert missed_bars(with_values(dsr=0.95)) == []  # "0.95 or more"
    assert missed_bars(with_values(dsr=0.9499)) == ["DSR 0.94 is below 0.95"]
    assert missed_bars(with_values(pbo=0.5)) == ["PBO 0.500 is not below 0.5"]  # "below 50%"
    assert missed_bars(with_values(pbo=0.4999)) == []
    assert missed_bars(with_values(spa=0.05)) == ["SPA p-value 0.0500 is not below 0.05"]
    assert missed_bars(with_values(spa=0.0499)) == []
    assert missed_bars(with_values(rc=0.05)) == []
    assert missed_bars(with_values(rc=0.05), max_rc_p=0.05) == [
        "Reality Check p-value 0.0500 is not below 0.05"
    ]


def test_strict_bars_can_be_moved(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    off = ["--min-dsr", "0", "--max-pbo", "1", "--max-spa-p", "1"]
    assert verdict(capsys, noise(), tmp_path, *off) == (
        0,
        "overfit-audit: PASS (bars moved: DSR 0.0 instead of 0.95, "
        "PBO 1.0 instead of 0.5, SPA 1.0 instead of 0.05)",
    )
    for option, value, reason in [
        ("--min-dsr", "0.5", r"DSR 0\.\d\d is below 0\.5"),
        ("--max-pbo", "0.25", r"PBO 0\.667 is not below 0\.25"),
        ("--max-spa-p", "0.1", r"SPA p-value 0\.\d{4} is not below 0\.1"),
        ("--max-rc-p", "0.1", r"Reality Check p-value 0\.\d{4} is not below 0\.1"),
    ]:
        code, line = verdict(capsys, noise(seed=2), tmp_path, *off, option, value)
        assert code == 1
        assert re.fullmatch(f"overfit-audit: FAIL: {reason}", line)


def test_strict_does_not_pass_a_skipped_pbo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocks = ["--pbo-blocks", "200"]  # 600 rows are fewer than 4 for each block
    code, line = verdict(capsys, strong(), tmp_path, *blocks)
    assert code == 1
    assert line.startswith("overfit-audit: FAIL: PBO was skipped, because 600 rows are too few")
    assert verdict(capsys, strong(), tmp_path, *blocks, "--allow-skipped-pbo")[0] == 0


def test_strict_names_a_variant_that_is_constant_in_a_half(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = strong()
    frame.iloc[:300, 4] = 0.0  # rule_4 starts to trade halfway through
    code, line = verdict(capsys, frame, tmp_path)
    assert code == 1
    assert line == (
        "overfit-audit: FAIL: PBO was skipped, because 'rule_4' did not vary in one half of its "
        "rows (--allow-skipped-pbo)"
    )
    assert verdict(capsys, frame, tmp_path, "--allow-skipped-pbo")[0] == 0


def test_strict_does_not_pass_a_small_sample(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = noise(n_obs=25)
    frame["rule_3"] += 0.03
    code, line = verdict(capsys, frame, tmp_path)
    assert code == 1
    assert line == "overfit-audit: FAIL: 25 rows are too few to judge (--allow-small-sample)"
    assert verdict(capsys, frame, tmp_path, "--allow-small-sample")[0] == 0


def test_strict_with_missing_variants_only_checks_the_dsr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = ["--n-trials", "50", "--sr-variance", "no-skill"]
    winner = strong()[["rule_3"]]
    assert verdict(capsys, winner, tmp_path, *missing) == (
        0,
        "overfit-audit: PASS (DSR only; the file holds 1 of 50 variants)",
    )
    code, line = verdict(capsys, noise()[["rule_3"]], tmp_path, *missing)
    assert code == 1
    assert line.startswith("overfit-audit: FAIL: DSR ")
    assert ";" not in line


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--min-dsr", "0"], "add --strict; without it, --min-dsr has no effect"),
        (["--allow-small-sample"], "add --strict"),
        (
            ["--strict", "--max-pbo", "0.4", "--n-trials", "50", "--sr-variance", "no-skill"],
            "--max-pbo needs the returns of all 50 variants you tried, and the file holds 5",
        ),
        (
            ["--strict", "--n-trials", "1000", "--sr-variance", "0"],
            "--sr-variance 0 says that all 1000 tries had the same Sharpe ratio",
        ),
        (["--strict", "--sr-variance", "0"], "--sr-variance 0 says that all 5 tries"),
        (["--strict", "--max-rc-p", "0.005"], "Use at least 2000"),
    ],
)
def test_strict_options_that_cannot_work(
    options: list[str], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert message in refused(capsys, save(noise(), tmp_path), *options)


def test_strict_needs_enough_draws_for_its_p_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = save(noise(), tmp_path)
    options = ["audit", path, "--strict", "--pbo-blocks", "4", "--n-boot"]
    assert main([*options, "199"]) == 2
    assert "--n-boot 199 is too few for --strict" in capsys.readouterr().err
    assert main([*options, "200"]) == 1
    # No p-value is below 0, so this bar cannot be met with any number of draws.
    assert main([*options, "200", "--max-spa-p", "0"]) == 1
    assert "SPA p-value" in capsys.readouterr().err
    # Without every variant the p-values do not count, so the draws do not matter.
    assert main([*options, "1", "--n-trials", "50", "--sr-variance", "no-skill"]) == 1
    # And without --strict a quick look stays possible.
    assert main(["audit", path, "--n-boot", "1"]) == 0


def test_strict_with_a_single_try(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    winner = strong()[["rule_3"]]
    assert verdict(capsys, winner, tmp_path, "--n-trials", "1") == (0, "overfit-audit: PASS")
    options = ["--n-trials", "1", "--strict", "--max-pbo", "0.4"]
    assert "you tried only one" in refused(capsys, save(winner, tmp_path), *options)


def test_strict_result_is_the_last_line_of_a_log(tmp_path: Path) -> None:
    # A CI log joins both streams; the report must not come after its result.
    path = save(noise(), tmp_path)
    done = subprocess.run(
        [sys.executable, "-m", "overfit_audit", "audit", path, "--strict", *FAST],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"},
    )
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1].startswith("overfit-audit: FAIL: ")


# What the text says


def unwrapped(text: str) -> str:
    return " ".join(text.split())


def test_explain_luck() -> None:
    report = audit(noise(), n_boot=1000, pbo_blocks=4)
    text = report.explain()
    assert text.startswith("RESULT: this could be luck.")
    assert "Better than the best of 5 lucky ones? (DSR)" in text
    assert "a year" not in text


def test_explain_every_bar_met() -> None:
    frame = noise(n_obs=600)
    frame["rule_3"] += 0.004
    text = audit(frame, n_boot=1000, pbo_blocks=8).explain()
    assert text.startswith("RESULT: luck in the search is an unlikely explanation.")
    assert "not proof that the strategy will make money" in unwrapped(text)
    assert "Passed: 'rule_3'." in unwrapped(text)
    single = audit(frame["rule_3"], n_boot=1000).explain()
    assert single.startswith("RESULT: luck is an unlikely explanation.")


def test_explain_checks_disagree() -> None:
    # The selected rule is strong, but a high benchmark makes SPA fail.
    frame = noise(n_obs=600)
    frame["rule_3"] += 0.004
    text = audit(frame, benchmark=0.02, n_boot=1000, pbo_blocks=8).explain()
    assert text.startswith("RESULT: the checks disagree, so treat it as unproven.")


def test_explain_too_little_data() -> None:
    frame = noise(n_obs=20)
    frame["rule_3"] += 0.05
    text = audit(frame, n_boot=1000).explain()
    assert text.startswith("RESULT: too little data to judge.")
    assert "it was skipped" in unwrapped(text)


@pytest.mark.parametrize("shift", [0.0, 0.004])
def test_every_text_has_the_limits_and_no_promise(shift: float) -> None:
    frame = noise(n_obs=600)
    frame["rule_3"] += shift
    text = unwrapped(audit(frame, n_boot=1000, pbo_blocks=8).explain(periods_per_year=252))
    for limit in LIMITS:
        assert limit in text
    for promise in ("validated", "has an edge", "is profitable", "guaranteed", "recommend"):
        assert promise not in text.lower()


def test_explain_zero_bootstrap_hits_and_zero_overfit_splits() -> None:
    report = audit(strong(), n_boot=1000, pbo_blocks=4)
    assert report.pbo is not None
    report = replace(
        report,
        spa=replace(report.spa, p_lower=0.0, p_consistent=0.0),
        pbo=replace(report.pbo, pbo=0.0),
    )
    text = unwrapped(report.explain())
    assert "would still come up in less than 1% of cases" in text
    assert "ranking on the other in 0% of them" in text


def test_explain_rounds_against_the_reader() -> None:
    from overfit_audit._explain import _p_value, _percent, _score

    assert _score(0.9499) == "0.94"
    assert _p_value(0.05001) == "0.0501"
    assert _p_value(0.05) == "0.0500"
    assert _percent(0.004) == "less than 1%"
    assert _percent(0.999) == "more than 99%"
    assert _percent(0.0) == "0%"


def test_explain_refuses_a_bad_year() -> None:
    report = audit(noise(), n_boot=1000, pbo_blocks=4)
    for value in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="periods_per_year"):
            report.explain(periods_per_year=value)


@pytest.mark.parametrize(
    ("index", "note"),
    [
        (pd.date_range("2015-01-01", periods=120, freq="MS", name="date"), "about 12 rows a year"),
        (pd.date_range("2023-01-01", periods=730, name="date"), "about 365 rows a year"),
        (
            pd.date_range("2024-01-01", periods=4800, freq=pd.Timedelta(hours=1), name="date"),
            "about 8,766 rows a year",
        ),
        (pd.bdate_range("2022-01-03", periods=750, name="date"), None),
        (pd.date_range("2024-01-01", periods=60, name="date"), None),
    ],
)
def test_periods_per_year_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], index: pd.DatetimeIndex, note: str | None
) -> None:
    frame = noise(n_obs=len(index))
    frame.index = index
    text = answer(capsys, save(frame, tmp_path), "--periods-per-year", "252")
    if note is None:
        assert "rows a year" not in text
    else:
        assert note in text
        assert "--periods-per-year says 252" in text


def test_periods_per_year_note_without_dates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = save(noise(n_obs=120), tmp_path, index=False)
    text = answer(capsys, path, "--periods-per-year", "252")
    assert "rows a year" not in text


def test_periods_per_year_note_goes_to_stderr_for_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = noise(n_obs=120)
    frame.index = pd.date_range("2015-01-01", periods=120, freq="MS", name="date")
    path = save(frame, tmp_path)
    plain = json.loads(answer(capsys, path, "--json"))
    assert main(["audit", path, "--periods-per-year", "252", "--json", *FAST]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == plain
    assert "about 12 rows a year" in captured.err
    assert main(["audit", path, "--periods-per-year", "252", "--markdown", *FAST]) == 0
    captured = capsys.readouterr()
    assert "rows a year" not in captured.out
    assert "about 12 rows a year" in captured.err


def _gate_json(capsys, frame, tmp_path, *options):
    code = main(["audit", save(frame, tmp_path), "--strict", "--json", *FAST, *options])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err.splitlines()[-1]


def test_gate_details_moved_bars(tmp_path, capsys):
    code, data, line = _gate_json(
        capsys,
        noise(),
        tmp_path,
        "--min-dsr",
        "0",
        "--max-pbo",
        "1",
        "--max-spa-p",
        "1",
    )
    gate = data["gate"]
    assert code == 0
    assert gate["passed"] is True
    assert gate["reasons"] == []
    checks = gate["checks"]
    for key, bar, default in [("dsr", 0, 0.95), ("pbo", 1, 0.5), ("spa", 1, 0.05)]:
        assert checks[key]["bar"] == bar
        assert checks[key]["default_bar"] == default
        assert checks[key]["result"] == "met"
    assert checks["dsr"]["value"] == data["dsr"]["probability"]
    assert checks["pbo"]["value"] == data["pbo"]["pbo"]
    assert checks["spa"]["value"] == data["spa"]["p_consistent"]
    assert "bars moved" in line


def test_gate_details_missing_variants(tmp_path, capsys):
    code, data, line = _gate_json(
        capsys,
        strong()[["rule_3"]],
        tmp_path,
        "--n-trials",
        "50",
        "--sr-variance",
        "no-skill",
    )
    assert code == 0
    checks = data["gate"]["checks"]
    assert checks["dsr"]["result"] == "met"
    for key in ("pbo", "spa"):
        assert checks[key]["result"] == "not_counted"
        assert checks[key]["value"] is None
        assert "1 of 50" in checks[key]["why"]
    assert "DSR only" in line
    assert "1 of 50" in line


def test_gate_details_small_sample(tmp_path, capsys):
    frame = noise(n_obs=25)
    frame["rule_3"] += 0.03
    code, data, line = _gate_json(capsys, frame, tmp_path)
    gate = data["gate"]
    assert code == 1
    assert gate["checks"]["rows"] == {"value": 25, "bar": 30, "default_bar": 30, "result": "missed"}
    assert gate["allow_small_sample"] is False
    assert line == "overfit-audit: FAIL: 25 rows are too few to judge (--allow-small-sample)"
    code, data, line = _gate_json(capsys, frame, tmp_path, "--allow-small-sample")
    assert code == 0
    assert data["gate"]["allow_small_sample"] is True
    assert data["gate"]["checks"]["rows"]["result"] == "not_counted"
    assert "allow-small-sample" in line


@pytest.mark.parametrize("constant_half", [False, True])
def test_gate_details_skipped_pbo(tmp_path, capsys, constant_half):
    frame = strong()
    options = ["--pbo-blocks", "200"]
    if constant_half:
        frame.iloc[:300, 4] = 0.0
        options = []
    code, data, _ = _gate_json(capsys, frame, tmp_path, *options)
    check = data["gate"]["checks"]["pbo"]
    assert code == 1
    assert check["result"] == "skipped"
    assert check["value"] is None
    assert ("rule_4" if constant_half else "too few") in check["why"]
    assert data["gate"]["allow_skipped_pbo"] is False
    code, data, line = _gate_json(capsys, frame, tmp_path, *options, "--allow-skipped-pbo")
    assert code == 0
    assert data["gate"]["allow_skipped_pbo"] is True
    assert data["gate"]["checks"]["pbo"]["result"] == "skipped"
    assert "allow-skipped-pbo" in line


@pytest.mark.parametrize(
    "case", ["noise", "strong", "small", "missing", "skipped", "allowed", "rc", "single"]
)
def test_gate_checks_agree_with_reasons(tmp_path, capsys, case):
    frame = strong() if case != "noise" else noise()
    options = []
    if case == "small":
        frame = noise(n_obs=25)
        frame["rule_3"] += 0.03
    elif case == "missing":
        frame = frame[["rule_3"]]
        options = ["--n-trials", "50", "--sr-variance", "no-skill"]
    elif case in ("skipped", "allowed"):
        options = ["--pbo-blocks", "200"]
        if case == "allowed":
            options.append("--allow-skipped-pbo")
    elif case == "rc":
        options = ["--max-rc-p", "0"]
    elif case == "single":
        frame = frame[["rule_3"]]
        options = ["--n-trials", "1"]

    code, data, line = _gate_json(capsys, frame, tmp_path, *options)
    gate = data["gate"]
    prefixes = []
    labels = {"dsr": "DSR", "pbo": "PBO", "spa": "SPA", "reality_check": "Reality Check"}
    for name, check in gate["checks"].items():
        if check["result"] == "missed":
            if name == "rows":
                prefixes.append(f"{check['value']} rows")
            else:
                prefixes.append(labels[name])
        elif check["result"] == "skipped" and not gate["allow_skipped_pbo"]:
            assert name == "pbo"
            prefixes.append("PBO was skipped")

    assert gate["passed"] == (not prefixes) == (code == 0)
    assert len(gate["reasons"]) == len(prefixes)
    assert all(
        reason.startswith(prefix) for reason, prefix in zip(gate["reasons"], prefixes, strict=True)
    )
    if prefixes:
        assert line == f"overfit-audit: FAIL: {'; '.join(gate['reasons'])}"
    else:
        assert line.startswith("overfit-audit: PASS")
    if case == "rc":
        check = gate["checks"]["reality_check"]
        assert check["bar"] == 0
        assert check["default_bar"] is None
        assert check["value"] == data["reality_check"]["p_value"]
        assert check["result"] == "missed"
    else:
        assert "reality_check" not in gate["checks"]
    if case == "single":
        assert gate["checks"]["pbo"]["result"] == "not_counted"
        assert "one variant" in gate["checks"]["pbo"]["why"]
        assert line == "overfit-audit: PASS"


def test_gate_details_unused_small_sample_override(tmp_path, capsys):
    code, data, line = _gate_json(capsys, strong(), tmp_path, "--allow-small-sample")
    gate = data["gate"]
    assert code == 0
    assert gate["allow_small_sample"] is True
    assert gate["checks"]["rows"]["result"] == "met"
    assert line == "overfit-audit: PASS"


def test_gate_details_moved_bar_for_skipped_pbo(tmp_path, capsys):
    code, data, line = _gate_json(
        capsys,
        strong(),
        tmp_path,
        "--pbo-blocks",
        "200",
        "--allow-skipped-pbo",
        "--max-pbo",
        "0.4",
        "--min-dsr",
        "0",
    )
    assert code == 0
    check = data["gate"]["checks"]["pbo"]
    assert check["result"] == "skipped"
    assert check["bar"] == 0.4
    assert line == (
        "overfit-audit: PASS (bars moved: DSR 0.0 instead of 0.95; "
        "PBO skipped (--allow-skipped-pbo))"
    )
