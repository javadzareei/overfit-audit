"""Command line: audit a CSV file of returns without writing Python.

``overfit-audit example FILE`` writes a small made-up file to try, and
``overfit-audit audit FILE`` audits a file. Exit codes: 0 when the audit ran,
whatever it found, and 2 when nothing was audited. With ``--strict``, 0 means that
every bar was met and 1 that at least one was missed.
"""

from __future__ import annotations

import argparse
import difflib
import errno
import json
import math
import os
import stat
import sys
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from overfit_audit import __version__
from overfit_audit._example import example_returns
from overfit_audit._explain import DSR_BAR, P_VALUE_BAR, PBO_BAR
from overfit_audit._gate import missed_bars
from overfit_audit._table import ReturnsTable, _rows_per_year, read_returns
from overfit_audit._validation import on_its_side
from overfit_audit.report import AuditReport, audit
from overfit_audit.sharpe import sharpe_std_error
from overfit_audit.trylog import TryLog

__all__ = ["main"]

_DOCS = "https://github.com/javadzareei/overfit-audit/blob/main/docs/command-line.md"
_NO_SKILL = "no-skill"
# Returns times bootstrap draws from which the audit takes more than about 15 seconds.
_LARGE = 1_500_000_000
# Below this many draws, stepm() warns that its cutoffs are noisy.
_FEW_DRAWS = 1000
# Options of the gate; those that need the returns of every variant come first.
_FULL_SEARCH_OPTIONS = ("max_pbo", "max_spa_p", "max_rc_p")
_GATE_OPTIONS = (*_FULL_SEARCH_OPTIONS, "min_dsr", "allow_skipped_pbo", "allow_small_sample")
# With B draws, luck meets a p-value bar of a in up to a + 1/B of cases. The gate accepts
# an excess of a tenth of the bar, which takes 10 / a draws.
_DRAWS_FOR_A_BAR = 10


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number above 0")
    return value


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number above 0")
    return value


def _share(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number between 0 and 1")
    return value


def _variance(text: str) -> float | str:
    if text == _NO_SKILL:
        return text
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"{text!r} is neither a number nor {_NO_SKILL!r}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="overfit-audit",
        description="How much of your best backtest is luck? Statistical checks for a CSV file "
        "of returns.",
        epilog=f"Guide: {_DOCS}",
    )
    parser.add_argument("--version", action="version", version=f"overfit-audit {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    example = commands.add_parser(
        "example",
        help="write a small made-up file to try",
        description="Write a CSV file with made-up daily returns of 40 trading rules on a random "
        "walk. No rule in it has any skill.",
    )
    example.add_argument("file", metavar="FILE", help="file to write; must not exist yet")

    run = commands.add_parser(
        "audit",
        help="audit a CSV file of returns or a try-log folder",
        description="Audit a CSV file with one row per period and one column per strategy variant "
        "you tried, or a TryLog folder recorded with TryLog. The first line of a CSV holds the "
        "names; a date column is optional.",
        epilog="The result describes the backtest. It does not predict or guarantee future "
        f"results. Guide: {_DOCS}",
    )
    run.add_argument(
        "file", metavar="FILE", help="CSV file, try-log folder, or - for standard input"
    )
    run.add_argument(
        "--n-trials",
        type=_positive_int,
        metavar="N",
        help="how many variants you tried in all, including the ones you threw away "
        "(default: the number of columns; required when the file has only one)",
    )
    run.add_argument(
        "--sr-variance",
        type=_variance,
        metavar="V",
        help="needed when you tried more variants than the file holds: the variance of the "
        f"per-row Sharpe ratios of all of them, or '{_NO_SKILL}' to assume what variants without "
        "any skill would show",
    )
    run.add_argument(
        "--selected",
        metavar="NAME",
        help="column to audit (default: the one with the highest Sharpe ratio)",
    )
    run.add_argument(
        "--values",
        choices=("returns", "equity"),
        help="what the numbers are; 'equity' turns account values or prices into returns "
        "(default: returns, refused when they look like account values)",
    )
    run.add_argument("--index-col", metavar="NAME", help="name of the date column")
    run.add_argument(
        "--all-strategies",
        action="store_true",
        help="count a column as a strategy even when it looks like dates or row numbers "
        "(default: refused)",
    )
    run.add_argument(
        "--drop-flat",
        action="store_true",
        help="leave out columns that never change, such as variants that never traded",
    )
    run.add_argument(
        "--periods-per-year",
        type=_positive_float,
        metavar="P",
        help="also show Sharpe ratios per year, for example 252 for trading days",
    )
    run.add_argument(
        "--n-boot",
        type=_positive_int,
        default=2000,
        metavar="N",
        help="bootstrap draws (default: %(default)s)",
    )
    run.add_argument(
        "--pbo-blocks",
        type=_positive_int,
        default=16,
        metavar="N",
        help="blocks for PBO, an even number from 4; needs 4 rows each (default: %(default)s)",
    )
    run.add_argument(
        "--seed", type=int, default=0, help="seed of the bootstrap (default: %(default)s)"
    )
    run.add_argument(
        "--studentize",
        choices=("sample", "resample"),
        default="sample",
        help="'resample' makes SPA and StepM more careful in short histories, at about twice "
        "their run time (default: %(default)s, the numbers of earlier versions)",
    )
    gate = run.add_argument_group(
        "pass or fail",
        "For scripts and CI: end with PASS or FAIL and exit code 0 or 1. PASS means that the bars "
        "were met, not that the strategy will make money.",
    )
    gate.add_argument(
        "--strict", action="store_true", help="exit with 1 when a bar is missed; the rest need this"
    )
    gate.add_argument(
        "--min-dsr", type=_share, metavar="X", help=f"lowest DSR that passes (default: {DSR_BAR})"
    )
    gate.add_argument(
        "--max-pbo", type=_share, metavar="X", help=f"PBO must be below this (default: {PBO_BAR})"
    )
    gate.add_argument(
        "--max-spa-p",
        type=_share,
        metavar="X",
        help=f"SPA p-value must be below this (default: {P_VALUE_BAR})",
    )
    gate.add_argument(
        "--max-rc-p",
        type=_share,
        metavar="X",
        help="Reality Check p-value must be below this (default: not checked)",
    )
    gate.add_argument(
        "--allow-skipped-pbo",
        action="store_const",
        const=True,
        help="do not fail when PBO was skipped: too few rows, or a variant constant in a half",
    )
    gate.add_argument(
        "--allow-small-sample",
        action="store_const",
        const=True,
        help="do not fail because of too few rows",
    )
    output = run.add_mutually_exclusive_group()
    output.add_argument(
        "--markdown", action="store_true", help="print the table with all numbers as Markdown"
    )
    output.add_argument("--json", action="store_true", help="print every result as JSON")
    return parser


def _write_example(path: str) -> None:
    # "x" refuses an existing file, so nobody loses data to a typo.
    with Path(path).open("x", encoding="utf-8", newline="") as handle:
        example_returns().to_csv(handle, lineterminator="\n")
    _write_output(
        f"Wrote {path}: made-up daily returns of 40 trading rules on a random walk.\n"
        "None of them has any skill. See what the audit says about the best one:\n\n"
        f"  overfit-audit audit {path} --periods-per-year 252"
    )


def _count_trials(args: argparse.Namespace, table: ReturnsTable) -> tuple[int, float | None]:
    """Return the number of tries and the variance to use, or say what is missing."""
    n_obs, n_columns = table.returns.shape
    if args.n_trials is None and n_columns == 1:
        raise ValueError(
            "the file holds one strategy. How many variants did you try before you chose it? Add "
            "--n-trials with that number, or --n-trials 1 if it is the only one you ever tried"
        )
    tries = n_columns if args.n_trials is None else args.n_trials
    if tries < n_columns:
        raise ValueError(
            f"--n-trials {tries} is less than the {n_columns} strategies in the file; every "
            "column counts as a try"
        )
    if args.sr_variance == _NO_SKILL:
        table.notes.append(
            f"Assumed: how far the Sharpe ratios of all {tries} tries lie apart is what variants "
            f"without any skill show in {n_obs} rows. This is usually on the strict side."
        )
        return tries, sharpe_std_error(0.0, n_obs) ** 2
    if tries > n_columns and args.sr_variance is None:
        raise ValueError(
            f"you tried {tries} variants but the file holds {n_columns}. The best answer comes "
            f"from a file with all {tries}. Without them, add --sr-variance {_NO_SKILL} to assume "
            "that the others had no skill, or --sr-variance with the variance of the per-row "
            f"Sharpe ratios of all {tries}"
        )
    return tries, args.sr_variance


def _position(name: str | None, table: ReturnsTable) -> int | None:
    if name is None:
        return None
    names = [str(column) for column in table.returns.columns]
    if name in names:
        return names.index(name)
    close = difflib.get_close_matches(name, names, n=3)
    hint = f"; did you mean {' or '.join(map(repr, close))}?" if close else ""
    raise ValueError(f"there is no strategy {name!r} in the file{hint}")


def _heading(args: argparse.Namespace, table: ReturnsTable, report: AuditReport) -> str:
    source = "standard input" if args.file == "-" else args.file
    span = f" from {table.first} to {table.last}" if table.first is not None else ""
    if report.n_trials == report.n_observed_trials:
        tries = f"{report.n_trials}, one for each column. Tried more? Add --n-trials."
        if report.n_observed_trials == 1:
            tries = "1. If you tried other variants first, count them with --n-trials."
    else:
        holder = "the aligned table" if report.try_log is not None else "the file"
        tries = f"{report.n_trials}, of which {holder} holds {report.n_observed_trials}."
    how = "" if args.selected is not None or report.n_observed_trials == 1 else (
        ", the highest Sharpe ratio in the file"
    )
    return "\n".join(
        [
            f"{source}: {report.n_obs} rows{span}, strategies: {report.n_observed_trials}",
            f"Tries counted: {tries}",
            f"Audited: {str(report.selected)!r}{how}",
            *table.notes,
        ]
    )


def _write_output(*lines: str) -> None:
    """Flush here so a closed pipe is handled before interpreter shutdown."""
    try:
        print(*lines, sep="\n", flush=True)
    except OSError as error:
        # Windows can report EINVAL for a pipe whose reader has gone away.
        if not isinstance(error, BrokenPipeError) and not (
            sys.platform == "win32"
            and error.errno == errno.EINVAL
            and stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode)
        ):
            raise
        if sys.__stdout__ is not None and sys.stdout is sys.__stdout__:
            # Python will try to flush the buffered bytes again on exit.
            with open(os.devnull, "w") as sink:
                os.dup2(sink.fileno(), sys.stdout.fileno())


def _gate_options(args: argparse.Namespace, tries: int, n_columns: int) -> dict[str, Any]:
    """Return the options of the gate that were given, or say why they cannot work."""
    given = {name: getattr(args, name) for name in _GATE_OPTIONS}
    given = {name: value for name, value in given.items() if value is not None}
    flags = {name: "--" + name.replace("_", "-") for name in given}
    if given and not args.strict:
        raise ValueError(f"add --strict; without it, {', '.join(flags.values())} has no effect")
    if tries > n_columns:
        idle = [flags[name] for name in _FULL_SEARCH_OPTIONS if name in given]
        if idle:
            raise ValueError(
                f"{', '.join(idle)} needs the returns of all {tries} variants you tried, and the "
                f"file holds {n_columns}. Without them only the DSR can be checked"
            )
    if tries == 1 and "max_pbo" in given:
        raise ValueError("--max-pbo compares variants, and you tried only one")
    if args.strict and tries > 1 and args.sr_variance == 0:
        raise ValueError(
            f"--sr-variance 0 says that all {tries} tries had the same Sharpe ratio, so the search "
            f"would cost nothing; --strict does not accept it. Use {_NO_SKILL!r} if you do not "
            "know the variance"
        )
    if args.strict and tries == n_columns:
        bars = [given.get("max_spa_p", P_VALUE_BAR), given.get("max_rc_p", 0.0)]
        draws = max((math.ceil(_DRAWS_FOR_A_BAR / bar) for bar in bars if bar > 0), default=1)
        if args.n_boot < draws:
            raise ValueError(
                f"--n-boot {args.n_boot} is too few for --strict: with so few draws, luck meets "
                f"the p-value bar too often. Use at least {draws}, or leave it out"
            )
    return given


def _read_try_log(
    args: argparse.Namespace,
) -> tuple[ReturnsTable, int, float | None, dict[str, Any], list[str]]:
    incompatible = []
    for attr, flag in (
        ("index_col", "--index-col"),
        ("values", "--values"),
        ("all_strategies", "--all-strategies"),
        ("drop_flat", "--drop-flat"),
        ("n_trials", "--n-trials"),
        ("sr_variance", "--sr-variance"),
    ):
        value = getattr(args, attr)
        if value not in (None, False):
            incompatible.append(flag)
    if incompatible:
        raise ValueError(
            f"{', '.join(incompatible)} cannot be used with a try-log folder; "
            "the log supplies its own dates, trial count and Sharpe variance"
        )
    frame, tries, sr_variance, summary, log_notes = TryLog(args.file).prepare()
    first: str | None = None
    last: str | None = None
    rows_per_year: float | None = None
    if isinstance(frame.index, (pd.DatetimeIndex, pd.PeriodIndex)) and len(frame.index):
        first = str(frame.index[0])
        last = str(frame.index[-1])
        if isinstance(frame.index, pd.DatetimeIndex):
            rows_per_year = _rows_per_year(pd.Series(frame.index))
    table = ReturnsTable(
        returns=frame,
        first=first,
        last=last,
        notes=[],
        rows_per_year=rows_per_year,
    )
    return table, tries, sr_variance, summary.to_dict(), log_notes


def _audit(args: argparse.Namespace) -> int:
    is_log = args.file != "-" and Path(args.file).is_dir()
    try_log_data: dict[str, Any] | None = None
    log_notes: list[str] = []
    if is_log:
        table, tries, sr_variance, try_log_data, log_notes = _read_try_log(args)
    else:
        table = read_returns(
            args.file,
            index_col=args.index_col,
            values=args.values,
            drop_flat=args.drop_flat,
            all_strategies=args.all_strategies,
        )
        tries, sr_variance = _count_trials(args, table)
    gate = _gate_options(args, tries, table.returns.shape[1])
    if is_log and args.strict and tries > 1 and sr_variance == 0:
        raise ValueError(
            f"the logged tries have identical Sharpe ratios (sr_variance=0) across {tries} tries; "
            "--strict does not accept a zero search variance"
        )
    if table.returns.size * args.n_boot > _LARGE:
        print(
            f"overfit-audit: working on {table.returns.shape[1]} strategies with "
            f"{table.returns.shape[0]} rows each; this can take a minute or more. For a first "
            "look, --n-boot 500 is faster.",
            file=sys.stderr,
        )
    if args.n_boot < _FEW_DRAWS:
        table.notes.append(
            f"Bootstrap draws: {args.n_boot}. That is fine for a first look, but the StepM result "
            "is noisy; use the default for the final answer."
        )
    if on_its_side(table.returns, 0.0) is not None:
        table.notes.append(
            f"The file has {table.returns.shape[1]} strategies and only {table.returns.shape[0]} "
            "rows. If it is on its side, with one strategy per row, turn it first: this answer is "
            "about another question."
        )
    if (
        args.periods_per_year is not None
        and table.rows_per_year is not None
        and abs(table.rows_per_year - args.periods_per_year) / args.periods_per_year > 0.25
    ):
        table.notes.append(
            f"The dates have about {table.rows_per_year:,.0f} rows a year, and "
            f"--periods-per-year says {args.periods_per_year:g}. "
            f"The yearly figures below use {args.periods_per_year:g}."
        )
    with warnings.catch_warnings():
        # The notes above say it in plain words.
        warnings.filterwarnings("ignore", message="StepM with n_boot", category=UserWarning)
        warnings.filterwarnings("ignore", message=r"returns has \d+ columns", category=UserWarning)
        report = audit(
            table.returns,
            selected=_position(args.selected, table),
            n_trials=tries,
            n_boot=args.n_boot,
            pbo_blocks=args.pbo_blocks,
            seed=args.seed,
            sr_variance=sr_variance,
            # read_returns has already refused or converted account values; TryLog checks them here.
            values=None if is_log else "returns",
            studentize=args.studentize,
        )
    if try_log_data is not None:
        report = replace(report, notes=[*report.notes, *log_notes], try_log=try_log_data)
    reasons = missed_bars(report, **gate) if args.strict else None
    _show(args, table, report, reasons)
    if reasons is None:
        return 0
    print(f"overfit-audit: {'FAIL: ' + '; '.join(reasons) if reasons else 'PASS'}", file=sys.stderr)
    return 1 if reasons else 0


def _show(
    args: argparse.Namespace, table: ReturnsTable, report: AuditReport, reasons: list[str] | None
) -> None:
    if not (args.json or args.markdown):
        _write_output(
            _heading(args, table, report),
            "",
            report.explain(periods_per_year=args.periods_per_year),
            f"\nAll numbers: --markdown or --json. Guide: {_DOCS}",
        )
        return
    for note in table.notes:
        print(f"overfit-audit: {note}", file=sys.stderr)
    if report.n_trials > report.n_observed_trials:
        print(
            "overfit-audit: PBO, Reality Check, SPA and StepM only saw the "
            f"{report.n_observed_trials} of {report.n_trials} variants in the file, so they look "
            "better than they should.",
            file=sys.stderr,
        )
    if args.json:
        result = report.to_dict()
        if reasons is not None:
            result["gate"] = {"strict": True, "passed": not reasons, "reasons": reasons}
        _write_output(json.dumps(result, indent=2, allow_nan=False))
    else:
        _write_output(report.to_markdown())


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "audit":
            return _audit(args)
        _write_example(args.file)
    except FileExistsError:
        print(f"overfit-audit: {args.file} exists already; choose another name", file=sys.stderr)
        return 2
    except OSError as error:
        reason = error.strerror or str(error)
        print(f"overfit-audit: cannot open {args.file}: {reason}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"overfit-audit: {args.file}: {error}", file=sys.stderr)
        return 2
    return 0
