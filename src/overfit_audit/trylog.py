"""Content-addressed folder log of every strategy try in a search.

Every audit depends on how many variants were tried and on their returns.
``TryLog`` stores one immutable JSON file per unique try in ``<dir>/tries/``
so parallel runs need no lock, a killed writer leaves only an ignored hidden
``.tmp`` file, and duplicate adds change no number. Removed tries keep a
tombstone in ``<dir>/removed/`` and leave the original file untouched.
"""

from __future__ import annotations

import datetime as dt
import errno
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from overfit_audit._json import _json_float
from overfit_audit._validation import _real_returns, refuse_disorder

if TYPE_CHECKING:
    from overfit_audit.report import AuditReport

__all__ = [
    "REMOVED_SCHEMA",
    "TRY_LOG_LIMIT",
    "TRY_SCHEMA",
    "TryEntry",
    "TryLog",
    "TryLogSummary",
]

TRY_SCHEMA = "overfit-audit-try/1"
REMOVED_SCHEMA = "overfit-audit-removed/1"
TRY_LOG_LIMIT = (
    "A try log cannot see runs made before logging started or outside this folder, and it is "
    "not proof against deliberate editing or omission. Exact duplicates count once; near "
    "copies still count separately."
)

_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_FILE_RE = re.compile(r"^([0-9a-f]{64})\.json$")
_NO_HARDLINK_ERRNOS = frozenset(
    code
    for name in ("EXDEV", "EPERM", "ENOSYS", "EOPNOTSUPP", "EINVAL")
    if (code := getattr(errno, name, None)) is not None
)

_Studentize = Literal["sample", "resample"]
_Seed = int | np.random.Generator | None
_GridKey = tuple[str, str | None, tuple[Any, ...] | int]


def _normalize_float(value: float, where: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{where} must contain only finite numbers; got {value!r}")
    return 0.0 if value == 0.0 else float(value)


def _canonical_json_value(value: Any, where: str) -> Any:
    """Convert ``value`` into strictly JSON-safe canonical Python types."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return _normalize_float(value, where)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
            if not isinstance(key, str):
                raise ValueError(f"{where} keys must be strings; got {type(key).__name__}")
            out[key] = _canonical_json_value(item, f"{where}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(item, where) for item in value]
    raise ValueError(
        f"{where} contains unsupported type {type(value).__name__}; "
        "use JSON types (dict, list, str, int, float, bool, None)"
    )


def _canonical_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        raise ValueError(f"params must be a mapping or None, got {type(params).__name__}")
    result = _canonical_json_value(params, "params")
    assert isinstance(result, dict)
    return result


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode("utf-8")


def _extract_returns(
    returns: Any,
) -> tuple[list[float], str, str | None, list[Any] | None]:
    """Validate and extract values plus index metadata for one try."""
    if isinstance(returns, pd.DataFrame):
        raise ValueError(
            "pass one strategy's returns as a 1-D array, list, or pandas Series, not a DataFrame"
        )
    if isinstance(returns, pd.Series):
        refuse_disorder(returns)
        arr = _real_returns(returns.to_numpy(), "returns")
        idx = returns.index
        if isinstance(idx, pd.DatetimeIndex):
            index_type = "datetime"
            index_freq = None
            index_values: list[Any] | None = [pd.Timestamp(ts).isoformat() for ts in idx]
        elif isinstance(idx, pd.PeriodIndex):
            index_type = "period"
            index_freq = str(idx.freqstr) if idx.freqstr is not None else None
            index_values = [str(period) for period in idx]
        elif (
            isinstance(idx, pd.RangeIndex)
            and idx.start == 0
            and idx.step == 1
            and len(idx) == len(arr)
        ):
            index_type = "none"
            index_freq = None
            index_values = None
        else:
            index_type = "labels"
            index_freq = None
            index_values = [_canonical_json_value(label, "index") for label in idx]
    else:
        arr = _real_returns(returns, "returns")
        index_type = "none"
        index_freq = None
        index_values = None

    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"returns must be one-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        bad = int(np.count_nonzero(~np.isfinite(arr)))
        raise ValueError(
            f"returns contains {bad} NaN or infinite value(s); drop or fill them before logging"
        )
    values = [0.0 if float(v) == 0.0 else float(v) for v in arr]
    return values, index_type, index_freq, index_values


def _default_name(params: dict[str, Any], try_id: str) -> str:
    if not params:
        return f"try_{try_id[:8]}"
    parts = [f"{k}={json.dumps(v, sort_keys=True, ensure_ascii=False)}" for k, v in params.items()]
    return ",".join(parts)


def _fsync_dir(directory: Path) -> None:
    if os.name == "nt":
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _atomic_write_once(dest: Path, data: bytes) -> bool:
    """Write ``data`` to ``dest`` atomically without replacing an existing file.

    Returns ``True`` when this call created ``dest``, ``False`` if it already existed.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return False
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".tmp", dir=dest.parent)
    tmp_path = Path(tmp_name)
    created = False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp_path, dest)
            created = True
        except FileExistsError:
            created = False
        except OSError as exc:
            if exc.errno not in _NO_HARDLINK_ERRNOS:
                raise
            # Fallback for filesystems without hard links; content-addressed files are immutable.
            os.replace(tmp_path, dest)
            created = True
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
    if created:
        _fsync_dir(dest.parent)
    return created


def _is_constant(values: tuple[float, ...]) -> bool:
    if not values:
        return True
    first = values[0]
    return all(v == first for v in values[1:])


def _single_sharpe(values: tuple[float, ...]) -> float:
    """Per-period Sharpe ratio matching ``trial_sharpes`` (scaled, ``ddof=1``)."""
    arr = np.asarray(values, dtype=np.float64)
    _, exponent = np.frexp(np.max(np.abs(arr)))
    scaled = np.ldexp(arr, -exponent)
    sd = float((scaled - scaled[0]).std(ddof=1))
    return float(scaled.mean() / sd)


def _build_index(
    index_type: str, index_freq: str | None, index: list[Any] | None, length: int
) -> pd.Index:
    if index_type == "datetime":
        assert index is not None
        return pd.DatetimeIndex(index)
    if index_type == "period":
        assert index is not None
        return pd.PeriodIndex(index, freq=index_freq)
    if index_type == "labels":
        assert index is not None
        return pd.Index(index)
    return pd.RangeIndex(length)


def _grid_key(entry: TryEntry) -> _GridKey:
    if entry.index_type == "none":
        return ("none", None, len(entry.values))
    assert entry.index is not None
    return (entry.index_type, entry.index_freq, entry.index)


def _mismatch_reason(entry: TryEntry, ref_key: _GridKey) -> str:
    ref_type = ref_key[0]
    if entry.index_type != ref_type:
        return "different_index_type"
    if ref_type in ("datetime", "period"):
        return "different_dates"
    if ref_type == "labels":
        return "different_index"
    return "different_length"


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read try-log file {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"try-log file {path.name} must contain a JSON object")
    return data


@dataclass(frozen=True)
class TryEntry:
    """One recorded try loaded from a ``TryLog`` folder."""

    id: str
    name: str
    kind: str
    params: dict[str, Any]
    index_type: str
    index_freq: str | None
    index: tuple[Any, ...] | None
    values: tuple[float, ...]
    meta: dict[str, Any]
    created_at_ns: int

    def to_series(self) -> pd.Series:
        """Return this try's returns as a ``pandas.Series`` with its original index."""
        idx = _build_index(
            self.index_type,
            self.index_freq,
            list(self.index) if self.index is not None else None,
            len(self.values),
        )
        return pd.Series(list(self.values), index=idx, name=self.name, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this try entry to a JSON-safe dictionary."""
        return {
            "schema": TRY_SCHEMA,
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "params": dict(self.params),
            "index_type": self.index_type,
            "index_freq": self.index_freq,
            "index": list(self.index) if self.index is not None else None,
            "values": [_json_float(v) for v in self.values],
            "meta": dict(self.meta),
            "created_at_ns": self.created_at_ns,
        }


@dataclass(frozen=True)
class TryLogSummary:
    """Counts and limits attached to an ``AuditReport`` produced from a ``TryLog``."""

    n_active: int
    n_aligned: int
    n_unaligned: int
    n_flat: int
    n_too_short: int
    n_removed: int
    n_sharpes_in_variance: int
    excluded: tuple[dict[str, str], ...]
    limit_note: str = TRY_LOG_LIMIT

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe copy of the try-log summary."""
        return {
            "n_active": self.n_active,
            "n_aligned": self.n_aligned,
            "n_unaligned": self.n_unaligned,
            "n_flat": self.n_flat,
            "n_too_short": self.n_too_short,
            "n_removed": self.n_removed,
            "n_sharpes_in_variance": self.n_sharpes_in_variance,
            "excluded": [dict(item) for item in self.excluded],
            "limit_note": self.limit_note,
        }


def _summary_note(summary: TryLogSummary) -> str | None:
    parts: list[str] = []
    n_excluded = summary.n_unaligned + summary.n_flat + summary.n_too_short
    if n_excluded:
        reason_counts = Counter(item["reason"] for item in summary.excluded)
        details = ", ".join(
            f"{count} {reason.replace('_', ' ')}" for reason, count in sorted(reason_counts.items())
        )
        word = "try" if n_excluded == 1 else "tries"
        extra_sharpes = summary.n_sharpes_in_variance - summary.n_aligned
        parts.append(
            f"{n_excluded} {word} could not join the aligned table ({details}) and stayed in "
            f"n_trials={summary.n_active}; {extra_sharpes} of {n_excluded} contributed a Sharpe "
            "ratio to sr_variance, so PBO, SPA and StepM are left out."
        )
    if summary.n_removed:
        word = "try was" if summary.n_removed == 1 else "tries were"
        parts.append(
            f"{summary.n_removed} {word} removed from this log (tombstone kept in removed/) "
            "and excluded from n_trials."
        )
    return " ".join(parts) if parts else None


class TryLog:
    """Append-only folder log of every strategy try evaluated in a search.

    Parameters
    ----------
    path : str or pathlib.Path
        Directory holding ``tries/<sha256>.json`` and ``removed/<sha256>.json``.
        The directory is created on the first :meth:`add` call, never on read.

    Notes
    -----
    The same parameters and returns (including dates or index labels) hash to
    the same SHA-256 ID and are stored and counted once. The same parameters
    with different returns create a new try. Removal writes a tombstone file
    under ``removed/`` and keeps the original file in ``tries/``.

    References
    ----------
    Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2014).
    The probability of backtest overfitting. Journal of Computational Finance
    20(4), 39-69.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.tries_dir = self.path / "tries"
        self.removed_dir = self.path / "removed"

    def add(
        self,
        returns: Any,
        *,
        params: Mapping[str, Any] | None = None,
        name: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> str:
        """Record one try atomically and return its SHA-256 ID.

        Adding an already-recorded try (same ``params`` and same ``returns``)
        is a no-op and returns the existing ID. If the try was previously
        removed, its tombstone stays intact and the same ID is returned.
        """
        values, index_type, index_freq, index_values = _extract_returns(returns)
        clean_params = _canonical_params(params)
        clean_meta = _canonical_params(meta)

        identity_payload = {
            "kind": "returns",
            "params": clean_params,
            "index_type": index_type,
            "index_freq": index_freq,
            "index": index_values,
            "values": values,
        }
        try_id = hashlib.sha256(_canonical_json_bytes(identity_payload)).hexdigest()
        dest = self.tries_dir / f"{try_id}.json"
        if dest.is_file():
            return try_id

        label = name if name is not None else _default_name(clean_params, try_id)
        if not isinstance(label, str) or not label.strip():
            raise ValueError("name must be a non-empty string or None")

        record = {
            "schema": TRY_SCHEMA,
            "id": try_id,
            "name": label,
            "kind": "returns",
            "params": clean_params,
            "index_type": index_type,
            "index_freq": index_freq,
            "index": index_values,
            "values": values,
            "meta": clean_meta,
            "created_at_ns": time.time_ns(),
        }
        _atomic_write_once(dest, _canonical_json_bytes(record) + b"\n")
        return try_id

    def remove(self, try_id: str, *, reason: str = "") -> Path:
        """Mark ``try_id`` as removed by writing a tombstone under ``removed/``.

        The original try file in ``tries/`` is kept so the removal leaves a trace.
        Calling ``remove`` again for the same ID keeps the first tombstone.
        """
        if not isinstance(try_id, str) or not _ID_RE.fullmatch(try_id):
            raise ValueError("try_id must be a 64-character lowercase hex SHA-256 string")
        if not (self.tries_dir / f"{try_id}.json").is_file():
            raise ValueError(f"try {try_id!r} was not found in {self.tries_dir}")
        if not isinstance(reason, str):
            raise ValueError(f"reason must be a string, got {type(reason).__name__}")
        dest = self.removed_dir / f"{try_id}.json"
        payload = {
            "schema": REMOVED_SCHEMA,
            "id": try_id,
            "removed_at": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "reason": reason,
        }
        _atomic_write_once(dest, _canonical_json_bytes(payload) + b"\n")
        return dest

    def removed_ids(self) -> set[str]:
        """Return the set of try IDs that have a tombstone in ``removed/``."""
        if not self.removed_dir.is_dir():
            return set()
        found: set[str] = set()
        for entry in sorted(os.scandir(self.removed_dir), key=lambda item: item.name):
            match = _HEX_FILE_RE.fullmatch(entry.name)
            if match is None or not entry.is_file():
                continue
            data = _read_json_file(Path(entry.path))
            if data.get("schema") != REMOVED_SCHEMA or data.get("id") != match.group(1):
                raise ValueError(f"invalid tombstone file {entry.name}")
            found.add(match.group(1))
        return found

    def entries(self, *, include_removed: bool = False) -> list[TryEntry]:
        """Load recorded tries ordered by ``(created_at_ns, id)``.

        Hidden or temporary files left behind by an interrupted writer are ignored.
        """
        if not self.tries_dir.is_dir():
            return []
        removed = set() if include_removed else self.removed_ids()
        loaded: list[TryEntry] = []
        for item in sorted(os.scandir(self.tries_dir), key=lambda d: d.name):
            match = _HEX_FILE_RE.fullmatch(item.name)
            if match is None or not item.is_file():
                continue
            try_id = match.group(1)
            if try_id in removed:
                continue
            data = _read_json_file(Path(item.path))
            if (
                data.get("schema") != TRY_SCHEMA
                or data.get("id") != try_id
                or data.get("kind") != "returns"
            ):
                raise ValueError(f"invalid try record in {item.name}")
            raw_index = data.get("index")
            raw_values = data.get("values")
            if not isinstance(raw_values, list):
                raise ValueError(f"try record {item.name} has non-list values")
            loaded.append(
                TryEntry(
                    id=try_id,
                    name=str(data.get("name", f"try_{try_id[:8]}")),
                    kind=str(data["kind"]),
                    params=dict(data.get("params", {})),
                    index_type=str(data.get("index_type", "none")),
                    index_freq=data.get("index_freq"),
                    index=tuple(raw_index) if isinstance(raw_index, list) else None,
                    values=tuple(float(v) for v in raw_values),
                    meta=dict(data.get("meta", {})),
                    created_at_ns=int(data.get("created_at_ns", 0)),
                )
            )
        loaded.sort(key=lambda e: (e.created_at_ns, e.id))
        return loaded

    def prepare(self) -> tuple[pd.DataFrame, int, float | None, TryLogSummary, list[str]]:
        """Align active tries on the dominant grid and return audit inputs plus summary."""
        if not self.path.exists():
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(self.path))
        if not self.path.is_dir():
            raise ValueError(f"{self.path} is not a directory")
        removed = self.removed_ids()
        active = self.entries(include_removed=False)
        n_removed = len(removed)

        candidates: list[TryEntry] = []
        excluded: list[dict[str, str]] = []
        n_flat = 0
        n_too_short = 0

        for entry in active:
            if len(entry.values) < 3:
                n_too_short += 1
                excluded.append({"id": entry.id, "name": entry.name, "reason": "too_short"})
            elif _is_constant(entry.values):
                n_flat += 1
                excluded.append({"id": entry.id, "name": entry.name, "reason": "flat"})
            else:
                candidates.append(entry)

        if not candidates:
            raise ValueError(
                f"no varying tries with at least 3 periods in {self.path} "
                f"({len(active)} active, {n_flat} flat, {n_too_short} too short, "
                f"{n_removed} removed)"
            )

        grid_counts: Counter[_GridKey] = Counter(_grid_key(e) for e in candidates)
        first_seen: dict[_GridKey, tuple[int, str]] = {}
        for entry in candidates:
            key = _grid_key(entry)
            if key not in first_seen:
                first_seen[key] = (entry.created_at_ns, entry.id)
        ref_key = min(
            grid_counts,
            key=lambda key: (-grid_counts[key], first_seen[key]),
        )

        aligned: list[TryEntry] = []
        n_unaligned = 0
        for entry in candidates:
            if _grid_key(entry) == ref_key:
                aligned.append(entry)
            else:
                n_unaligned += 1
                excluded.append(
                    {
                        "id": entry.id,
                        "name": entry.name,
                        "reason": _mismatch_reason(entry, ref_key),
                    }
                )

        name_counts = Counter(entry.name for entry in aligned)
        columns: dict[str, list[float]] = {}
        for entry in aligned:
            col_name = (
                entry.name if name_counts[entry.name] == 1 else f"{entry.name} [{entry.id[:8]}]"
            )
            columns[col_name] = list(entry.values)

        ref_type, ref_freq, ref_idx = ref_key
        if ref_type == "none":
            assert isinstance(ref_idx, int)
            df_index = _build_index("none", None, None, ref_idx)
        else:
            assert isinstance(ref_idx, tuple)
            df_index = _build_index(ref_type, ref_freq, list(ref_idx), len(ref_idx))
        frame = pd.DataFrame(columns, index=df_index, dtype=np.float64)

        n_trials = len(active)
        if n_trials == len(aligned):
            sr_variance: float | None = None
            n_sharpes = len(aligned)
        else:
            sharpes = [
                _single_sharpe(entry.values)
                for entry in active
                if len(entry.values) >= 2 and not _is_constant(entry.values)
            ]
            n_sharpes = len(sharpes)
            sr_variance = float(np.var(sharpes, ddof=1)) if len(sharpes) >= 2 else 0.0

        summary = TryLogSummary(
            n_active=n_trials,
            n_aligned=len(aligned),
            n_unaligned=n_unaligned,
            n_flat=n_flat,
            n_too_short=n_too_short,
            n_removed=n_removed,
            n_sharpes_in_variance=n_sharpes,
            excluded=tuple(excluded),
        )
        notes: list[str] = []
        note = _summary_note(summary)
        if note is not None:
            notes.append(note)
        notes.append(TRY_LOG_LIMIT)
        return frame, n_trials, sr_variance, summary, notes

    def to_dataframe(self) -> pd.DataFrame:
        """Return the aligned tries as a ``pandas.DataFrame`` (columns = trials)."""
        frame, _, _, _, _ = self.prepare()
        return frame

    def audit(
        self,
        selected: Hashable | int | None = None,
        benchmark: Any = 0.0,
        n_boot: int = 2000,
        pbo_blocks: int = 16,
        seed: _Seed = 0,
        *,
        values: Literal["returns"] | None = None,
        studentize: _Studentize = "sample",
    ) -> AuditReport:
        """Audit every active try in this log using :func:`overfit_audit.report.audit`.

        When all active tries share the same grid and vary across periods, every
        statistical field matches ``audit(table, seed=seed)`` for the same table.
        Unaligned, flat, or short tries still count in ``n_trials``, and their
        Sharpe ratios enter ``sr_variance`` where defined.
        """
        from overfit_audit.report import audit as run_audit

        frame, n_trials, sr_variance, summary, log_notes = self.prepare()
        extra_trials = n_trials if n_trials > frame.shape[1] else None
        report = run_audit(
            frame,
            selected=selected,
            benchmark=benchmark,
            n_trials=extra_trials,
            n_boot=n_boot,
            pbo_blocks=pbo_blocks,
            seed=seed,
            sr_variance=sr_variance,
            values=values,
            studentize=studentize,
        )
        return replace(
            report,
            notes=[*report.notes, *log_notes],
            try_log=summary.to_dict(),
        )
