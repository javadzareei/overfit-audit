"""Experimental adapter for Freqtrade backtest and hyperopt export files.

This module reads only Freqtrade's documented output file formats (``.zip`` and
``.json`` backtest exports, ``.last_result.json`` pointers, and ``.fthypt``
JSON-lines hyperopt files). Freqtrade (GPL-3.0) is **not** a dependency of
``overfit-audit`` and no Freqtrade code is copied here.

Format compatibility
--------------------
The parsers and test fixtures in ``tests/fixtures/freqtrade/`` follow the
backtest and hyperopt export schemas of ``freqtrade/freqtrade`` branch
``develop``, version ``2026.11-dev``, commit
``fffb57865e6030b7f5154dbea1f35ac2d2d23b98`` (specifically the layouts written
by ``freqtrade/optimize/optimize_reports/bt_storage.py``,
``freqtrade/optimize/optimize_reports/optimize_reports.py``,
``freqtrade/data/btanalysis/bt_fileutils.py``,
``freqtrade/optimize/hyperopt/hyperopt.py``, and
``freqtrade/optimize/hyperopt/hyperopt_optimizer.py``).

References
----------
Freqtrade documentation: Backtesting and Hyperopt result formats
(https://www.freqtrade.io/en/stable/backtesting/,
https://www.freqtrade.io/en/stable/hyperopt/).
"""

from __future__ import annotations

import json
import math
import os
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["daily_returns", "load_backtest", "load_hyperopt"]

_LAST_RESULT_FILENAME = ".last_result.json"

#: ``fthypt_fileversion`` value this loader is written against. Freqtrade
#: stamps it on every epoch record when saving hyperopt results
#: (``freqtrade/optimize/hyperopt/hyperopt.py``).
_KNOWN_FTHYPT_FILEVERSION = 2

#: Largest export file, or uncompressed ``.zip`` member, the loaders will read.
#: A real backtest or hyperopt export is far smaller; the cap only stops a
#: hostile or corrupt file from exhausting memory.
MAX_EXPORT_BYTES = 1 << 30
_READ_CHUNK = 1 << 20
_RESERVED_HYPEROPT_KEYS = frozenset(
    {"epoch", "loss", "is_best", "is_initial_point", "is_random"}
)


def _too_large(what: str, size: int) -> ValueError:
    return ValueError(
        f"{what} is {size} bytes, larger than the {MAX_EXPORT_BYTES}-byte limit "
        "for Freqtrade exports (overfit_audit.adapters.freqtrade.MAX_EXPORT_BYTES)"
    )


def _read_file_text(path: Path) -> str:
    size = path.stat().st_size
    if size > MAX_EXPORT_BYTES:
        raise _too_large(str(path), size)
    with path.open("rb") as fh:
        data = fh.read(MAX_EXPORT_BYTES + 1)
    if len(data) > MAX_EXPORT_BYTES:
        raise _too_large(str(path), len(data))
    return data.decode("utf-8")


def _read_zip_member_text(zf: zipfile.ZipFile, name: str, archive: Path) -> str:
    info = zf.getinfo(name)
    what = f"{name!r} inside {archive}"
    if info.file_size > MAX_EXPORT_BYTES:
        raise _too_large(what, info.file_size)
    chunks: list[bytes] = []
    total = 0
    with zf.open(info) as member:
        while True:
            chunk = member.read(_READ_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_EXPORT_BYTES:
                raise _too_large(what, total)
            chunks.append(chunk)
    return b"".join(chunks).decode("utf-8")


def _follow_pointer(pointer: Path, latest: str) -> Path:
    """Resolve a ``latest_backtest`` entry, which must name a file beside the pointer.

    Freqtrade writes only the export's file name here. Absolute paths and
    paths that leave the pointer's directory (``..`` or a symlink pointing
    elsewhere) are refused, so a pointer file cannot make the loader read an
    arbitrary file; pass such a file to :func:`load_backtest` directly.
    """
    rel = latest.strip()
    if not rel:
        raise ValueError(f"{pointer} has an empty 'latest_backtest' entry")
    if Path(rel).is_absolute():
        raise ValueError(
            f"{pointer} has an absolute 'latest_backtest' path {rel!r}; it must name "
            "a file in the same directory (pass that file to load_backtest directly)"
        )
    base = pointer.parent.resolve()
    resolved = (pointer.parent / rel).resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        raise ValueError(
            f"{pointer} has a 'latest_backtest' path {rel!r} outside {base}; it must "
            "name a file in the same directory (pass that file to load_backtest "
            "directly)"
        ) from None
    if not resolved.is_file():
        raise FileNotFoundError(f"{pointer} points to missing backtest file: {resolved}")
    return resolved


def _resolve_backtest_path(path: str | os.PathLike[str]) -> Path:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"backtest path does not exist: {target}")

    if target.is_dir():
        pointer = target / _LAST_RESULT_FILENAME
        if not pointer.is_file():
            raise FileNotFoundError(
                f"directory {target} does not contain {_LAST_RESULT_FILENAME}"
            )
        target = pointer

    if target.name == _LAST_RESULT_FILENAME:
        pointer_data = json.loads(_read_file_text(target))
        if not isinstance(pointer_data, dict) or not isinstance(
            pointer_data.get("latest_backtest"), str
        ):
            raise ValueError(
                f"{target} must be a JSON object with a string 'latest_backtest' field"
            )
        return _follow_pointer(target, pointer_data["latest_backtest"])

    if not target.is_file():
        raise FileNotFoundError(f"backtest file does not exist: {target}")
    return target


def _load_backtest_payload(target: Path) -> dict[str, Any]:
    suffix = target.suffix.lower()
    if suffix == ".zip":
        try:
            with zipfile.ZipFile(target, "r") as zf:
                names = zf.namelist()
                preferred = target.with_suffix(".json").name
                if preferred in names:
                    raw = _read_zip_member_text(zf, preferred, target)
                    data = json.loads(raw)
                else:
                    candidates = [
                        name
                        for name in names
                        if name.endswith(".json")
                        and not name.endswith("_config.json")
                        and not name.endswith(".meta.json")
                        and "/" not in name
                    ]
                    matches: list[dict[str, Any]] = []
                    for name in candidates:
                        parsed = json.loads(_read_zip_member_text(zf, name, target))
                        if isinstance(parsed, dict) and isinstance(parsed.get("strategy"), dict):
                            matches.append(parsed)
                    if len(matches) != 1:
                        raise ValueError(
                            f"could not locate a unique backtest result JSON inside {target}; "
                            f"expected {preferred!r}"
                        )
                    data = matches[0]
        except zipfile.BadZipFile as exc:
            raise ValueError(
                f"invalid Freqtrade backtest file {target}: not a readable zip archive"
            ) from exc
    elif suffix == ".json":
        data = json.loads(_read_file_text(target))
        # Also allow a custom-named pointer JSON with latest_backtest.
        if (
            isinstance(data, dict)
            and "strategy" not in data
            and isinstance(data.get("latest_backtest"), str)
        ):
            resolved = _follow_pointer(target, data["latest_backtest"])
            if resolved.resolve() == target.resolve():
                raise ValueError(f"pointer file {target} refers to itself")
            return _load_backtest_payload(resolved)
    else:
        raise ValueError(
            f"unsupported backtest file extension {target.suffix!r}; "
            "expected '.zip', '.json', or '.last_result.json'"
        )

    if not isinstance(data, dict) or not isinstance(data.get("strategy"), dict):
        raise ValueError(
            f"invalid Freqtrade backtest file {target}: expected a JSON object with a "
            "'strategy' mapping"
        )
    return data


def _trades_to_dataframe(trades: Any, strategy_name: str) -> pd.DataFrame:
    if not isinstance(trades, list):
        raise ValueError(
            f"strategy {strategy_name!r} must have a list of trade records under 'trades'"
        )
    if not trades:
        return pd.DataFrame(
            {
                "open_date": pd.Series(dtype="datetime64[ns, UTC]"),
                "close_date": pd.Series(dtype="datetime64[ns, UTC]"),
                "profit_abs": pd.Series(dtype="float64"),
            }
        )
    df = pd.DataFrame(trades)
    for col in ("open_date", "close_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    return df


def load_backtest(path: str | os.PathLike[str]) -> dict[str, pd.DataFrame]:
    """Load trade tables for each strategy from a Freqtrade backtest export.

    Supports ``.zip`` exports (containing ``<stem>.json``), raw ``.json``
    exports, ``.last_result.json`` pointer files, or a directory containing
    ``.last_result.json``.

    Parameters
    ----------
    path : str or os.PathLike
        Path to a Freqtrade backtest ``.zip``, ``.json``, ``.last_result.json``
        pointer, or directory containing ``.last_result.json``.

    Returns
    -------
    dict of str to pandas.DataFrame
        Mapping from strategy name to a DataFrame of trade records with
        ``open_date`` and ``close_date`` parsed as UTC timestamps.

    Raises
    ------
    FileNotFoundError
        If ``path`` or the target of ``.last_result.json`` does not exist.
    ValueError
        If the file format or JSON structure is not a valid Freqtrade backtest
        export.

    References
    ----------
    Freqtrade backtest storage format (``freqtrade/freqtrade``, branch
    ``develop``, version ``2026.11-dev``, commit
    ``fffb57865e6030b7f5154dbea1f35ac2d2d23b98``).
    """
    target = _resolve_backtest_path(path)
    payload = _load_backtest_payload(target)
    strategies = payload["strategy"]
    result: dict[str, pd.DataFrame] = {}
    for strategy_name, stats in strategies.items():
        if not isinstance(stats, dict) or "trades" not in stats:
            raise ValueError(
                f"strategy {strategy_name!r} in {target} is missing a 'trades' entry"
            )
        result[str(strategy_name)] = _trades_to_dataframe(stats["trades"], str(strategy_name))
    return result


def daily_returns(
    trades: pd.DataFrame,
    starting_balance: float,
    tz: str = "UTC",
) -> pd.Series:
    """Compute daily realised simple returns from a Freqtrade trades DataFrame.

    For each calendar day ``d`` in timezone ``tz`` between the first and last
    trade close date (inclusive), let ``PnL_d`` be the sum of ``profit_abs`` for
    trades closed on day ``d`` (0 on days with no closes), and let
    ``E_{d-1} = starting_balance + sum_{k < d} PnL_k`` be the equity at the
    start of day ``d``. The daily return is ``r_d = PnL_d / E_{d-1}``.

    Parameters
    ----------
    trades : pandas.DataFrame
        Trade records as returned by :func:`load_backtest`. Must contain
        ``close_date`` and ``profit_abs`` columns. Rows with ``is_open == True``
        (when that column is present) are excluded as unrealised.
    starting_balance : float
        Positive starting account balance in stake currency.
    tz : str, default "UTC"
        IANA timezone name used to assign each trade's ``close_date`` to a
        calendar day.

    Returns
    -------
    pandas.Series
        Per-day simple returns indexed by contiguous calendar dates (named
        ``"date"``) from the first to the last close date, with ``0.0`` on days
        without trade closes. Empty float Series when there are no closed
        trades.

    Raises
    ------
    ValueError
        If ``starting_balance`` is not finite and positive, required columns
        are missing, closed trades have missing ``close_date`` or non-finite
        ``profit_abs``, the time zone is unknown, or start-of-day equity becomes non-positive.

    References
    ----------
    Freqtrade backtest trade schema (``freqtrade/freqtrade``, branch
    ``develop``, version ``2026.11-dev``, commit
    ``fffb57865e6030b7f5154dbea1f35ac2d2d23b98``).
    """
    if (
        isinstance(starting_balance, (bool, np.bool_))
        or not isinstance(starting_balance, (int, float, np.integer, np.floating))
        or not math.isfinite(float(starting_balance))
        or float(starting_balance) <= 0.0
    ):
        raise ValueError(
            f"starting_balance must be a finite positive number, got {starting_balance!r}"
        )
    balance = float(starting_balance)

    if not isinstance(trades, pd.DataFrame):
        raise ValueError("trades must be a pandas DataFrame")
    missing = {"close_date", "profit_abs"} - set(trades.columns)
    if missing:
        raise ValueError(f"trades is missing required column(s): {sorted(missing)}")

    closed = trades
    if "is_open" in closed.columns:
        is_open_mask = closed["is_open"].fillna(False).astype(bool)
        closed = closed.loc[~is_open_mask]

    if closed.empty:
        return pd.Series(
            dtype=np.float64,
            index=pd.DatetimeIndex([], name="date"),
            name="daily_return",
        )

    profit_abs = closed["profit_abs"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(profit_abs)):
        raise ValueError("trades['profit_abs'] contains NaN or infinite values")

    close_ts = pd.to_datetime(closed["close_date"])
    if close_ts.isna().any():
        raise ValueError("closed trades contain missing close_date values")
    if close_ts.dt.tz is None:
        close_ts = close_ts.dt.tz_localize("UTC")
    try:
        close_local = close_ts.dt.tz_convert(tz)
    except KeyError as exc:
        # Both zoneinfo and pytz use KeyError subclasses for unknown zones.
        raise ValueError(f"Unknown time zone: {tz!r}") from exc
    close_day = close_local.dt.normalize().dt.tz_localize(None)

    first_day = close_day.min()
    last_day = close_day.max()
    all_days = pd.date_range(first_day, last_day, freq="D", name="date")

    daily_pnl = (
        pd.Series(profit_abs, index=close_day)
        .groupby(level=0)
        .sum()
        .reindex(all_days, fill_value=0.0)
    )
    prior_pnl = daily_pnl.cumsum().shift(1, fill_value=0.0)
    start_equity = balance + prior_pnl
    if (start_equity <= 0.0).any():
        raise ValueError(
            "start-of-day equity became non-positive; daily realised return is undefined"
        )

    returns = daily_pnl / start_equity
    returns.name = "daily_return"
    return returns


def _flatten_params(mapping: dict[str, Any], prefix: str = "param") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        col = f"{prefix}.{key}"
        if isinstance(value, dict):
            flat.update(_flatten_params(value, prefix=col))
        else:
            flat[col] = value
    return flat


def load_hyperopt(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Load epoch summaries and flattened parameters from a Freqtrade ``.fthypt`` file.

    Each non-empty line in a ``.fthypt`` file is a JSON object representing one
    hyperopt epoch. The returned DataFrame has one row per epoch with:

    - ``epoch`` (from ``current_epoch``) and ``loss``
    - top-level boolean flags present (``is_best``, ``is_initial_point``,
      ``is_random``)
    - flattened parameter columns prefixed with ``param.`` (from
      ``params_details`` when present, otherwise from ``params_dict``)
    - scalar summary metrics present under ``results_metrics`` (e.g.
      ``total_trades``, ``profit_total``, ``profit_total_abs``, ``sharpe``,
      ``sortino``, ``calmar``, ``profit_factor``, ``max_drawdown_account``,
      ``wins``, ``losses``)

    Parameters
    ----------
    path : str or os.PathLike
        Path to a Freqtrade ``.fthypt`` JSON-lines file.

    Returns
    -------
    pandas.DataFrame
        One row per hyperopt epoch in file order.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file is empty or any line is not a valid hyperopt epoch JSON
        object containing ``current_epoch`` and ``loss``.

    References
    ----------
    Freqtrade hyperopt ``.fthypt`` version 2 format (``freqtrade/freqtrade``,
    branch ``develop``, version ``2026.11-dev``, commit
    ``fffb57865e6030b7f5154dbea1f35ac2d2d23b98``).
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"hyperopt file does not exist: {target}")
    size = target.stat().st_size
    if size > MAX_EXPORT_BYTES:
        raise _too_large(str(target), size)

    rows: list[dict[str, Any]] = []
    warned_versions: set[str] = set()
    with target.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_no} of {target}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"line {line_no} of {target} must be a JSON object")
            version = record.get("fthypt_fileversion")
            if (
                version is not None
                and version != _KNOWN_FTHYPT_FILEVERSION
                and repr(version) not in warned_versions
            ):
                warned_versions.add(repr(version))
                warnings.warn(
                    f"{target} has fthypt_fileversion {version!r}, but this "
                    f"loader is written for version "
                    f"{_KNOWN_FTHYPT_FILEVERSION}; reading it anyway, "
                    "results may be wrong if the format changed",
                    UserWarning,
                    stacklevel=2,
                )
            if "current_epoch" not in record or "loss" not in record:
                raise ValueError(
                    f"line {line_no} of {target} is missing 'current_epoch' or 'loss'"
                )

            try:
                epoch = int(record["current_epoch"])
                loss = float(record["loss"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"line {line_no} of {target} has an invalid 'current_epoch' or 'loss' "
                    f"(current_epoch={record['current_epoch']!r}, loss={record['loss']!r})"
                ) from exc
            row: dict[str, Any] = {"epoch": epoch, "loss": loss}
            for flag in ("is_best", "is_initial_point", "is_random"):
                if flag in record:
                    row[flag] = bool(record[flag])

            params_details = record.get("params_details")
            params_dict = record.get("params_dict")
            if isinstance(params_details, dict) and params_details:
                row.update(_flatten_params(params_details, prefix="param"))
            elif isinstance(params_dict, dict) and params_dict:
                row.update(_flatten_params(params_dict, prefix="param"))

            metrics = record.get("results_metrics")
            if isinstance(metrics, dict):
                for key, value in metrics.items():
                    if key in _RESERVED_HYPEROPT_KEYS or str(key).startswith("param."):
                        continue
                    if value is None or isinstance(value, (bool, int, float)):
                        row[str(key)] = value

            if "profit_total" not in row:
                profit = record.get("total_profit")
                if isinstance(profit, bool):
                    raise ValueError(
                        f"line {line_no} of {target} expects numeric 'total_profit', got bool"
                    )
                if isinstance(profit, (int, float)):
                    row["profit_total"] = float(profit)

            rows.append(row)

    if not rows:
        raise ValueError(f"hyperopt file {target} contains no epoch records")

    return pd.DataFrame(rows)
