"""Read a CSV file of returns for the command line.

The file has one row per period and one column per strategy variant. Harmless
differences are accepted and reported in ``notes`` (newest row first, percent
signs, semicolons, one empty first row). Everything that could change the answer
without the user noticing is refused with a ``ValueError`` that says what to fix.
"""

from __future__ import annotations

import csv
import io
import re
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from overfit_audit._validation import looks_like_levels

__all__ = ["ReturnsTable", "Values", "read_returns"]

Values = Literal["returns", "equity"]

_INDEX_NAMES = frozenset(
    {"", "date", "datetime", "day", "index", "month", "period", "time", "timestamp", "year"}
)
# Names that say what a column of whole numbers is, wherever it stands. "index" and "period" are
# not here: next to a date column they can be a market index or a strategy.
_DATE_NAMES = _INDEX_NAMES - {"", "index", "period"}
# What pandas and spreadsheets call a column that only counts the rows.
_COUNTER_NAME = re.compile(r"(index|unnamed: \d+)?", re.IGNORECASE)
# 1990 to 2100 in Unix seconds, and 1970 to 2100 in the day numbers of a spreadsheet.
_UNIX_SECONDS = (631_152_000, 4_102_444_800)
_SHEET_DAYS = (25_569, 73_051)
_DATE_LIKE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")
_YEAR_FIRST = r"\s*\d{4}"
# From 3.1 on, pandas reads every number exactly and deprecates the argument. Before that its
# default is off by one unit in the last place in most cells, which changes the fingerprint.
_EXACT_NUMBERS: dict[str, Any] = (
    {"float_precision": "round_trip"}
    if tuple(int(part) for part in pd.__version__.split(".")[:2]) < (3, 1)
    else {}
)


@dataclass(frozen=True)
class ReturnsTable:
    """Per-period returns read from a file, oldest row first."""

    returns: pd.DataFrame
    first: str | None = None
    last: str | None = None
    notes: list[str] = field(default_factory=list)
    rows_per_year: float | None = None


def _rows_per_year(order: pd.Series | None) -> float | None:
    """Estimate rows per year from the dates, or None when that is not possible."""
    if order is None or not pd.api.types.is_datetime64_any_dtype(order):
        return None
    seconds = abs((order.iloc[-1] - order.iloc[0]).total_seconds())
    if seconds < 90 * 24 * 60 * 60:
        return None
    years = seconds / (365.25 * 24 * 60 * 60)
    return (len(order) - 1) / years


def _names(labels: Sequence[object], limit: int = 5) -> str:
    shown = ", ".join(repr(str(label)) for label in labels[:limit])
    return shown + (f" and {len(labels) - limit} more" if len(labels) > limit else "")


def _read_text(path: str) -> str:
    if path == "-":
        text = sys.stdin.read()
    else:
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            text = "\x00"
    if "\x00" in text:
        raise ValueError("this is not a plain text file; export it as CSV (UTF-8) first")
    if not text.strip():
        raise ValueError("the file is empty")
    return text.lstrip("\r\n")


def _is_number(text: str, decimal: str) -> bool:
    try:
        float(text.replace(decimal, "."))
    except ValueError:
        return False
    return True


def _check_header(labels: list[str], frame: pd.DataFrame, decimal: str) -> None:
    """Refuse a file whose first line holds data, and a table with periods as columns."""
    if len(labels) > 2 and all(_DATE_LIKE.match(label) for label in labels[1:]):
        raise ValueError(
            "the column names are dates, so the table is on its side; it needs one row per "
            "period and one column per strategy"
        )
    hint = "the first line looks like data; add a line with a name for every column above it"
    if labels[0] and _DATE_LIKE.match(labels[0]):
        raise ValueError(hint)
    if not all(_is_number(label, decimal) for label in labels):
        return
    values = np.array([float(label.replace(decimal, ".")) for label in labels])
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        return
    low, high = frame.min().to_numpy(dtype=float), frame.max().to_numpy(dtype=float)
    margin = 0.5 * (high - low)
    inside = np.all((values >= low - margin) & (values <= high + margin))
    # Whole numbers are common variant names (a window of 20), unless the file holds prices.
    unlike_names = np.any(values < 0) or np.any(values % 1 != 0) or np.all(low > 0)
    if inside and unlike_names:
        raise ValueError(hint)


def _first_rows(text: str, delimiter: str) -> tuple[list[str], list[str]]:
    """Return the fields of the first line and of the next line that is not blank."""
    lines = csv.reader(io.StringIO(text), delimiter=delimiter, skipinitialspace=True)
    labels = [label.strip() for label in next(lines)]
    row = next((line for line in lines if line), None)
    if row is None:
        raise ValueError("the file has only one line; it needs names and then one row per period")
    return labels, row


def _holds_values(row: list[str]) -> bool:
    """Say whether every field after the first is a number, a percentage, a date or empty."""
    if any(";" in cell or "\t" in cell for cell in row):
        return False
    cells = [cell.strip().rstrip("% ") for cell in row[1:]]
    return all(not cell or _is_number(cell, ",") or _DATE_LIKE.match(cell) for cell in cells)


def _find_delimiter(text: str) -> str:
    """Find the delimiter that splits the names and the first row into equally many fields.

    Counting characters is not enough: names such as ``ma(5,10)`` and decimal
    commas hold commas that separate nothing. When several delimiters fit, those
    that leave readable values in the first row go first.
    """
    counts, clean = {}, set()
    for delimiter in ",;\t":
        labels, row = _first_rows(text, delimiter)
        counts[delimiter] = (len(labels), len(row))
        if _holds_values(row):
            clean.add(delimiter)
    fitting = {d: names for d, (names, values) in counts.items() if names == values > 1}
    if fitting:
        return max(fitting, key=lambda d: (d in clean, fitting[d]))
    if all(names == 1 for names, _ in counts.values()) and counts[","][1] > 1:
        return ";"  # one column of numbers with decimal commas
    return max(counts, key=lambda d: counts[d][0])


def _parse(text: str) -> tuple[pd.DataFrame, str]:
    delimiter = _find_delimiter(text)
    numbers = text.partition("\n")[2]  # names may hold commas, as in "ma(5,10)"
    decimal = "," if delimiter != "," and re.search(r"\d,\d", numbers) else "."
    labels, row = _first_rows(text, delimiter)
    if len(row) != len(labels):
        raise ValueError(
            f"the first line has {len(labels)} name(s) but the next one has {len(row)} value(s); "
            "every column needs a name (an empty one is fine for the date column)"
        )
    frame = pd.read_csv(
        io.StringIO(text),
        sep=delimiter,
        decimal=decimal,
        skipinitialspace=True,
        index_col=False,
        **_EXACT_NUMBERS,
    )
    _check_header(labels, frame, decimal)
    if not labels[0]:
        frame = frame.rename(columns={frame.columns[0]: ""})
    return frame, decimal


def _as_dates(column: pd.Series) -> pd.Series | None:
    """Parse a text column as dates, or return None when it does not hold dates.

    ``03/04/2024`` can mean two days, so the reading that puts the rows in order is
    taken. A date that starts with the year has one reading only: trying the other
    one could make unsorted rows look sorted. In a file that starts in May, pandas
    takes "May" for a full month name and then does not know "Jun", hence ``mixed``.
    """
    texts = column.astype(str)
    readings: list[dict[str, Any]] = [{}]
    if not texts.str.match(_YEAR_FIRST).any():
        readings.append({"dayfirst": True})
    if texts.str.contains(r"\bmay\b", case=False).any():
        readings.append({"format": "mixed"})
    best: pd.Series | None = None
    for reading in readings:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dates = pd.to_datetime(column, errors="coerce", utc=True, **reading)
        if dates.notna().all() and (
            dates.is_monotonic_increasing or dates.is_monotonic_decreasing
        ):
            return dates
        if best is None or dates.notna().sum() > best.notna().sum():
            best = dates
    if best is None or best.notna().mean() <= 0.5:
        return None
    bad = np.flatnonzero(best.isna().to_numpy())
    if bad.size:
        raise ValueError(
            f"row {bad[0] + 1} has {str(column.iloc[bad[0]])!r} in the date column "
            f"{str(column.name)!r}, which is not a date"
        )
    return best


def _within(numbers: np.ndarray, limits: tuple[int, int], unit: int = 1) -> bool:
    return bool(limits[0] * unit <= numbers.min() and numbers.max() < limits[1] * unit)


def _looks_like_dates(column: pd.Series) -> bool:
    """Say whether a column of numbers holds dates, times or row numbers.

    Whole numbers that rise (or fall) in every single row do, whatever they count: days as
    ``20240102``, Unix seconds, bars. Returns go up and down, and an account in whole units
    rests or loses now and then. Dates that are out of order or repeated are only recognised
    as ``20240102`` or as Unix time in full minutes.
    """
    if pd.api.types.is_bool_dtype(column) or not pd.api.types.is_numeric_dtype(column):
        return False
    numbers = column.dropna().to_numpy()
    if len(numbers) < 3 or not np.isfinite(numbers).all() or np.abs(numbers).max() >= 2.0**62:
        return False
    whole = bool(np.all(numbers % 1 == 0))
    numbers = numbers.astype(np.int64 if whole else np.float64)
    steps = np.diff(numbers)
    one_way = bool(np.all(steps > 0) or np.all(steps < 0))
    units = [1, 10**3, 10**6, 10**9]  # Unix time in seconds down to nanoseconds
    if not whole:
        clock = any(_within(numbers, _UNIX_SECONDS, unit) for unit in units)
        return one_way and (clock or _within(numbers, _SHEET_DAYS))
    if one_way or str(column.name).strip().lower() in _DATE_NAMES:
        return True
    if _within(numbers, (19_000_101, 21_010_101)):
        days = pd.to_datetime(pd.Series(numbers).astype(str), format="%Y%m%d", errors="coerce")
        return bool(days.notna().all())
    # An account of a billion in whole units is possible. It does not move by full minutes only.
    distinct = len(np.unique(numbers))
    return distinct >= max(3, len(numbers) / 2) and any(
        _within(numbers, _UNIX_SECONDS, unit) and np.all((numbers - numbers[0]) % (60 * unit) == 0)
        for unit in units
    )


def _is_row_counter(column: pd.Series) -> bool:
    if not _COUNTER_NAME.fullmatch(str(column.name).strip()):
        return False
    if not pd.api.types.is_integer_dtype(column):
        return False
    steps = np.diff(column.to_numpy())
    return len(steps) > 0 and bool(np.all(steps == 1) or np.all(steps == -1))


def _check_strategies(
    frame: pd.DataFrame, labels: pd.Series | None, index_col: str | None
) -> tuple[pd.DataFrame, list[str]]:
    """Refuse a column of dates among the strategies, and leave out one that counts the rows.

    A date column that counts as a strategy is one try too many, and as an account that never
    falls it wins the search. The audit would then praise the calendar.
    """
    notes: list[str] = []
    if index_col is not None:
        counters = [name for name in frame.columns if _is_row_counter(frame[name])]
        if counters and len(counters) < frame.shape[1]:
            frame = frame.drop(columns=counters)
            notes.append("A column that only counts the rows was left out.")
    dates = [name for name in frame.columns if _looks_like_dates(frame[name])]
    # Without another column there is nothing that this one could be the dates of.
    if not dates or (labels is None and frame.shape[1] == 1):
        return frame, notes
    name = str(dates[0])
    if index_col is not None or (labels is not None and str(labels.name).strip() != ""):
        fix = "Take it out of the file"
    else:
        shown = f'"{name}"' if re.search(r"[^\w.-]", name) else name
        fix = (
            "If it is the date column, make it the first column and call it 'date', or add "
            f"--index-col {shown} on the command line"
        )
    raise ValueError(
        f"the column {name!r} looks like dates or row numbers, not like a strategy. {fix}. If it "
        "really is a strategy, add --all-strategies"
    )


def _split_index(
    frame: pd.DataFrame, index_col: str | None
) -> tuple[pd.DataFrame, pd.Series | None, pd.Series | None]:
    """Return the value columns, the row labels as written and the labels to sort by."""
    if index_col is not None:
        if index_col not in frame.columns:
            raise ValueError(
                f"there is no column {index_col!r}; the columns are {_names(list(frame.columns))}"
            )
        name = index_col
    else:
        name = frame.columns[0]
    column = frame[name]
    order: pd.Series | None
    if pd.api.types.is_numeric_dtype(column):
        if index_col is None and str(name).strip().lower() not in _INDEX_NAMES:
            return frame, None, None
        order = column
    else:
        order = _as_dates(column)
        if order is None:
            if index_col is None and str(name) != "":
                return frame, None, None
            raise ValueError(f"the column {str(name)!r} holds neither dates nor numbers")
    return frame.drop(columns=[name]), column.astype(str), order


def _to_numbers(frame: pd.DataFrame, decimal: str) -> tuple[pd.DataFrame, bool]:
    percent = False
    columns: dict[object, np.ndarray] = {}
    for name in frame.columns:
        column = frame[name]
        if pd.api.types.is_bool_dtype(column) or not pd.api.types.is_numeric_dtype(column):
            texts = column.dropna().astype(str).str.strip()
            if not (len(texts) and texts.str.endswith("%").all()):
                numbers = pd.to_numeric(
                    texts.str.replace(decimal, ".", regex=False), errors="coerce"
                )
                bad = texts[numbers.isna()]
                example = bad.iloc[0] if len(bad) else (texts.iloc[0] if len(texts) else "")
                raise ValueError(
                    f"column {str(name)!r} holds text such as {example!r}; keep only the date "
                    "column and one column of numbers per strategy"
                )
            numbers = texts.str.rstrip("% ").str.replace(decimal, ".", regex=False)
            try:
                column = (numbers.astype(float) / 100.0).reindex(column.index)
            except ValueError:
                raise ValueError(
                    f"column {str(name)!r} holds percentages that are not numbers"
                ) from None
            percent = True
        columns[name] = column.to_numpy(dtype=np.float64)
    return pd.DataFrame(columns, columns=frame.columns), percent


def _check_values(frame: pd.DataFrame, rows: list[str]) -> None:
    array = frame.to_numpy()
    bad = ~np.isfinite(array)
    if bad.any():
        col = int(np.flatnonzero(bad.any(axis=0))[0])
        row = int(np.flatnonzero(bad[:, col])[0])
        others = int(bad.any(axis=0).sum()) - 1
        also = f" ({others} more column(s) have gaps too)" if others else ""
        raise ValueError(
            f"column {str(frame.columns[col])!r} has {int(bad[:, col].sum())} empty or infinite "
            f"value(s), the first at {rows[row]}{also}. Nothing is filled in for you: write 0 for "
            "a period without a position, and cut variants that start later to the periods that "
            "all of them share"
        )


def _to_returns(frame: pd.DataFrame, values: Values | None) -> tuple[pd.DataFrame, bool]:
    array = frame.to_numpy()
    if values == "returns":
        return frame, False
    if values is None:
        levels = [name for i, name in enumerate(frame.columns) if looks_like_levels(array[:, i])]
        if not levels:
            return frame, False
        chosen = array[:, frame.columns.get_loc(levels[0])]
        if chosen.min() > 0:
            fix = "add --values equity to turn them into returns"
        else:
            fix = (
                "add your starting capital to every value and use --values equity to turn them "
                "into returns"
            )
        raise ValueError(
            f"column(s) {_names(levels)} look like account values or prices, not returns. The main "
            f"checks would mistake even noise for a triumph. If they are, {fix}; if they really "
            "are returns, add --values returns"
        )
    low = array.min(axis=0)
    if np.any(low <= 0):
        name = frame.columns[int(np.flatnonzero(low <= 0)[0])]
        raise ValueError(
            f"column {str(name)!r} has account values of zero or less, so percentage returns do "
            "not exist. For a running profit that starts at 0, add your starting capital to "
            "every value first"
        )
    changes = array[1:] / array[:-1] - 1.0
    return pd.DataFrame(changes, columns=frame.columns), True


def read_returns(
    path: str,
    *,
    index_col: str | None = None,
    values: Values | None = None,
    drop_flat: bool = False,
    all_strategies: bool = False,
) -> ReturnsTable:
    """Read a CSV file into a ``T x N`` table of returns, oldest row first.

    Parameters
    ----------
    path : str
        File name, or ``-`` for standard input.
    index_col : str, optional
        Name of the date or time column. By default the first column is used when
        it holds dates, has no name, or is called something like ``date``. A column
        that looks like dates and is not used as such is refused.
    values : {"returns", "equity"}, optional
        What the numbers are. ``"equity"`` (account values or prices) is converted
        to simple returns. By default numbers are taken as returns, and refused
        when they look like account values.
    drop_flat : bool, default False
        Leave out columns that never change instead of refusing them.
    all_strategies : bool, default False
        Count a column as a strategy even when it looks like dates or row numbers,
        instead of refusing it.
    """
    notes: list[str] = []
    frame, decimal = _parse(_read_text(path))
    frame, labels, order = _split_index(frame, index_col)
    if not frame.shape[1]:
        raise ValueError("there is no column of returns next to the date column")
    if not all_strategies:
        frame, left_out = _check_strategies(frame, labels, index_col)
        notes += left_out
    frame, percent = _to_numbers(frame, decimal)
    if percent:
        notes.append("Percent signs were read as hundredths.")

    rows = (
        [f"row {i + 1}" for i in range(len(frame))]
        if labels is None
        else [str(label) for label in labels]
    )
    if order is not None:
        if order.isna().any():
            raise ValueError("the date column has empty cells")
        if order.duplicated().any():
            twice = rows[int(np.flatnonzero(order.duplicated().to_numpy())[0])]
            raise ValueError(
                f"{twice} appears more than once; the file needs one row per period. For a list "
                "of trades, add up the returns of each day first"
            )
        if order.is_monotonic_decreasing and len(order) > 1:
            frame = frame.iloc[::-1].reset_index(drop=True)
            rows.reverse()
            notes.append("The file starts with the newest row, so it was turned around.")
        elif not order.is_monotonic_increasing:
            raise ValueError("the rows are not in order of time; sort them by date first")

    if len(frame) > 1 and frame.iloc[0].isna().all():
        frame = frame.iloc[1:].reset_index(drop=True)
        rows = rows[1:]
        notes.append("The first row was empty in every column and was left out.")
    _check_values(frame, rows)

    frame, converted = _to_returns(frame, values)
    if converted:
        rows = rows[1:]
        notes.append("Account values were turned into returns, which uses up the first row.")
    if len(frame) < 3:
        raise ValueError(f"the file has {len(frame)} row(s) of returns; at least 3 are needed")

    array = frame.to_numpy()
    flat = [name for i, name in enumerate(frame.columns) if np.ptp(array[:, i]) == 0]
    if flat:
        if not drop_flat or len(flat) == frame.shape[1]:
            fix = "" if len(flat) == frame.shape[1] else "; add --drop-flat to leave them out"
            raise ValueError(
                f"column(s) {_names(flat)} never change, as when a variant never traded, so they "
                f"have no Sharpe ratio{fix}"
            )
        frame = frame.drop(columns=flat)
        notes.append(f"Left out because they never change: {_names(flat)}.")
    has_labels = labels is not None
    return ReturnsTable(
        returns=frame,
        first=rows[0] if has_labels else None,
        last=rows[-1] if has_labels else None,
        notes=notes,
        rows_per_year=_rows_per_year(order),
    )
