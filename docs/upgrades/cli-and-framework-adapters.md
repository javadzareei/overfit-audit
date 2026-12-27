# Upgrade plan: a command line, a CI gate, and adapters for backtesting.py and vectorbt

Status: both parts are done, except for Parquet input; help with that is welcome. Tracks issues #39 (command line) and #5 (adapters). This plan joins them
because together they let someone audit a parameter search without writing any Python.

## Why

overfit-audit is a library only. To use it today you need to build a `T x N` table of per-period returns
yourself and call `audit()` from Python. Two changes remove most of that work:

- A command line, so a shell script, notebook cell or CI job can run an audit on a CSV file and stop when the
  best result is not distinguishable from luck.
- Adapters that build the returns table from the two most common Python backtesting libraries, the way
  `overfit_audit.adapters.freqtrade` already does for Freqtrade.

## What users get

```console
$ overfit-audit audit trials.csv
(the Markdown report that audit(...).to_markdown() prints today)

$ overfit-audit audit trials.csv --n-trials 300 --json > audit.json

$ overfit-audit audit trials.csv --strict --min-dsr 0.95 --max-pbo 0.5
...
overfit-audit: FAIL: dsr 0.48 is below 0.95; pbo 0.58 is above 0.50
$ echo $?
1
```

And in Python:

```python
from overfit_audit.adapters import vectorbt as vbt_adapter
trials = vbt_adapter.returns_table(portfolio)   # T x N DataFrame, one column per parameter set
report = audit(trials)
```

## Non-goals

- No new runtime dependency. The command line uses `argparse`. The adapters must not import backtesting.py or
  vectorbt at module import time and must not list them as dependencies (an optional test extra is fine).
- No new statistics. The command line only exposes what `audit()` already computes.
- The CLI never says a strategy "has an edge". A pass means only that the chosen thresholds were met.

## Part A: the command line (issue #39)

**What was built (A1 and A2), and where it differs from the plan below.** The reasons are in #115; the guide is
[docs/command-line.md](../command-line.md).

- The default output is `AuditReport.explain()`, plain words with the limits. The Markdown table needs `--markdown`.
- `overfit-audit example FILE` writes a made-up file for a first run.
- The reader lives in `src/overfit_audit/_table.py`. It refuses numbers that look like account values unless
  `--values` says what they are, and asks for `--n-trials` when the file has one column.
- `--sr-variance V` or `--sr-variance no-skill` covers a file that does not hold every variant.
- `--selected` always takes a name, so `--selected-position` is not needed.
- Not built: Parquet input. Welcome.

**A3 to A5 are built too**, in `src/overfit_audit/_gate.py`. The gate uses the bars in `src/overfit_audit/_explain.py`, so
the text and the exit code agree. That leads to these differences:

- `--max-spa-p` is on, at 0.05, because the text counts SPA as well. `--max-rc-p` is off, as planned.
- PBO and the p-values have to be below their bar; meeting it exactly is a miss.
- With variants missing from the file only the DSR decides, and asking for another bar by name ends with exit code 2.
- An option of the gate without `--strict` ends with exit code 2, so nobody believes in a gate that is off.

### A1. Entry point

1. Add `src/overfit_audit/cli.py` with `main(argv: list[str] | None = None) -> int`.
2. Add `src/overfit_audit/__main__.py` so `python -m overfit_audit` works.
3. Register the script in `pyproject.toml`:

   ```toml
   [project.scripts]
   overfit-audit = "overfit_audit.cli:main"
   ```

4. Add `overfit-audit --version`, printing `overfit_audit.__version__`.

### A2. `overfit-audit audit PATH`

Arguments, each mapping to a parameter of `audit()` in `src/overfit_audit/report.py`:

| Flag | Maps to | Notes |
|---|---|---|
| `PATH` | `returns` | CSV by default. `.parquet` only if pandas can read it (pyarrow installed); otherwise exit 2 with a message that says so. `-` reads CSV from standard input. |
| `--index-col NAME` | (reading) | Column holding the time index; default: first column if it parses as dates, else no index. |
| `--selected NAME` | `selected` | Column label. A bare integer is a label too unless `--selected-position` is given, to avoid the int/label ambiguity described in the `audit()` docstring. |
| `--n-trials N` | `n_trials` | Required reminder in help text: the number of variants tried, including discarded ones. |
| `--benchmark X` | `benchmark` | A number, or `col:NAME` to use a column of the file (that column is then removed from the trials). |
| `--n-boot`, `--pbo-blocks`, `--seed` | same names | Same defaults as `audit()`. |
| `--json` | `AuditReport.to_dict()` | Print JSON instead of Markdown. Use the package's own JSON helper (`_json.py`) so non-finite numbers are handled the same way as elsewhere. |

Read the file with pandas, then validate before calling `audit()`: reject non-numeric columns by name, and
never fill or drop NaN values silently (CONTRIBUTING.md). Error messages go to standard error.

### A3. `--strict` and thresholds

- `--strict` turns on the gate. Without it, the exit code is 0 whenever the audit ran.
- Thresholds, with documented defaults that match the README's "How to read the numbers" section:
  `--min-dsr` (default 0.95), `--max-pbo` (default 0.5), `--max-spa-p` (optional, off by default),
  `--max-rc-p` (optional, off by default).
- PBO can be skipped by `audit()` (see `AuditReport.pbo_note`). In strict mode a skipped PBO with
  `--max-pbo` set fails, unless `--allow-skipped-pbo` is given. Say why in the output.
- When `AuditReport.small_sample_warning` is set, print it, and in strict mode fail unless
  `--allow-small-sample` is given.
- The last line on standard error is one summary: `overfit-audit: PASS` or `overfit-audit: FAIL: <reasons>`.
  With `--json`, also add a `"gate"` object (`{"strict": true, "passed": false, "reasons": [...]}`) to the
  printed JSON.

Exit codes, documented in the README:

| Code | Meaning |
|---|---|
| 0 | audit ran; with `--strict`, every threshold passed |
| 1 | `--strict` and at least one threshold failed |
| 2 | usage, file or data error (nothing was audited) |

### A4. Tests (`tests/test_cli.py`)

- Run `main([...])` in-process on a small synthetic CSV written to `tmp_path` (a random walk like
  `examples/quickstart.py`, with a fixed seed and a small `--n-boot` so the suite stays fast).
- Markdown output equals `audit(...).to_markdown()` for the same inputs.
- `--json` output parses and equals `to_dict()` plus the `gate` key.
- `--strict` fails on the random-walk table and passes on a table with a planted, strong signal.
- Skipped PBO and small-sample cases, with and without the `--allow-*` flags.
- Exit code 2 for a missing file, a non-numeric column, NaN values and `--selected` naming no column.
- One subprocess test that runs `python -m overfit_audit --version`, so the entry point is covered.

### A5. Docs

- A **Command line** section in `README.md` after **Quick start**, with the three examples above.
- A GitHub Actions snippet in `docs/report.md` that runs the gate on a CSV produced by an earlier step.

## Part B: adapters (issue #5)

**What was built, and where it differs from the plan below.** The guides are [equity.md](../equity.md),
[backtesting_py.md](../backtesting_py.md) and [vectorbt.md](../vectorbt.md).

- `backtesting_py.returns_table()` also takes the heatmap itself, so an audit after `optimize()` is two lines.
- All three functions have `drop_flat`, because many grids hold combinations that never trade.
- The vectorbt adapter does not use `returns_from_equity()`: vectorbt already has the returns.
- There is no `adapters-test` extra. The tests use stand-ins with the shapes of the versions named in the guides, and the
  guides' examples were run with the real libraries. A CI job with the real ones is welcome.

Both adapters live next to `src/overfit_audit/adapters/freqtrade.py`, follow its style (read-only, clear
`ValueError` messages, size limits where files are read) and are listed in
`src/overfit_audit/adapters/__init__.py`.

### B1. A generic helper first (small, do this first)

Add `overfit_audit.adapters.equity.returns_from_equity(curves)`:

- Input: a mapping of trial label to an equity (portfolio value) `pandas.Series` indexed by time.
- Output: a `T x N` DataFrame of simple per-period returns on the union of the indexes, with one column per
  trial, in the order given.
- Refuse (do not fill) curves whose indexes disagree, unless `align="inner"` is passed, which keeps only
  shared timestamps and says how many rows were dropped in a warning.
- Refuse non-positive equity values with a clear message.

Both adapters below reduce to this helper, and users of other frameworks can call it directly.

### B2. vectorbt (`adapters/vectorbt.py`)

vectorbt runs a parameter grid as one portfolio with one column per parameter combination, so its returns are
already the table `audit()` wants.

- `returns_table(portfolio)`: call `portfolio.returns()` (duck-typed: any object with a `returns()` method
  that gives a DataFrame), flatten a column MultiIndex into readable labels such as `fast=10|slow=50`, and
  validate the result.
- Document the vectorbt version tested in `docs/vectorbt.md` (new file) and note that the open-source
  `vectorbt` and the commercial `vectorbt pro` may differ.

### B3. backtesting.py (`adapters/backtesting_py.py`)

backtesting.py's `Backtest.optimize(..., return_heatmap=True)` returns one summary number per parameter set,
not a return series, so it is not enough for `audit()` on its own. Be honest about this in the docs.

- `returns_table(backtest, params_list)`: for each parameter dict, call `backtest.run(**params)` and read the
  equity curve from the result (`stats["_equity_curve"]["Equity"]`), then pass all curves to
  `returns_from_equity()`. Duck-typed: no import of `backtesting`.
- `params_from_heatmap(heatmap)`: turn the heatmap index (a MultiIndex of parameter values) into the list of
  parameter dicts, so users can re-run exactly the grid they searched. Document that `n_trials` must still
  count every combination tried, and that re-running a very large grid is slow.
- New page `docs/backtesting_py.md` with a full example.

### B4. Tests

- Synthetic fake objects that mimic each library's interface (a class with `returns()`, a class with `run()`
  returning a dict with `_equity_curve`), so the default test run needs neither library.
- Optional tests marked `@pytest.mark.optional` that use the real libraries when installed, behind a new
  `adapters-test` extra. CI may run them in a separate job; they must never be required for a contributor's
  local run.

## How to split the work

| Part | Depends on | Size |
|---|---|---|
| A1 + A2, entry point and `audit` command | nothing | small to medium |
| A3, strict gate and exit codes | A2 | small |
| A5, docs and CI snippet | A3 | small |
| B1, `returns_from_equity` | nothing | small |
| B2, vectorbt adapter | B1 | small |
| B3, backtesting.py adapter | B1 | small to medium |

Please comment on the tracking issue with the part you are taking.

## Done when

- `pip install overfit-audit` gives an `overfit-audit` command with `audit`, `--json` and `--strict`, and the
  exit codes above, all covered by tests.
- The two adapters turn their library's results into the table `audit()` accepts, with docs pages and
  offline tests.
- `ruff check .` and `pytest -q` pass in under 60 seconds, and the runtime dependencies are still numpy,
  scipy and pandas.

## Risks

- **Misreading a pass.** Thresholds turn a statistical summary into yes/no. Keep the defaults conservative,
  print the reasons, and keep the README's wording that a pass is not proof of skill.
- **Undercounting trials.** The CLI cannot know how many variants were discarded. Make `--n-trials` prominent
  in help and docs, and print the value used in every report.
- **Library changes.** Both adapters rely on public result shapes. Pin the tested versions in their docs pages
  and keep the code duck-typed so small changes produce a clear error, not wrong numbers.
