# Changelog

All notable changes to `overfit-audit` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.0] - 2026-12-28

You can now build the SPA and StepM input table directly from per-observation losses, use the stricter
`studentize="resample"` option from `audit()` and the command line, and audit a CSV file in the browser.
Bootstrap runs are faster. A few inputs that used to be read silently are now refused or reported, listed under
"Fixed".

### Added

- `score_differences()` in `overfit_audit.bootstrap` builds the score-difference table for Reality Check, SPA and
  StepM from a losses table, a benchmark loss per observation, and optional group labels for observations that
  belong together. It averages within each group and refuses inputs it cannot line up safely: mismatched pandas
  indexes, missing group labels, and groups that return after another group has started.
  Guide: [docs/bootstrap.md](docs/bootstrap.md).
- `audit()` and the command line accept `studentize="resample"` for the SPA and StepM tests, and `explain()` says
  which option was used and when to switch.
- A documentation site built from `docs/`, including a page that audits a CSV file in the browser.
- The package now ships its inline type hints (`py.typed`).

### Changed

- Bootstrap index drawing works in larger batches, so Reality Check, SPA and StepM runs are faster.
- When no SPA resample reaches the observed statistic, the wording no longer implies an impossible result.
- `--periods-per-year` values that do not fit the dates are called out instead of passing silently.

### Fixed

- CPCV embargo now starts after the last test label ends.
- Masked and complex returns are rejected before float conversion instead of being read as plain numbers.
- Walk-forward folds emptied by label overlap are identified, and PBO is skipped with a note when one variant is
  constant in a half; constant trials are named with purge too.
- A corrupt Freqtrade zip export raises `ValueError`, and CSV validation errors name the first nonnumeric value.

## [0.8.0] - 2026-12-24

You can now see how often luck passes each check, make the SPA and StepM tests much harder to fool in short histories,
and see how much of a profit rests on a few good periods. No default changed: the same input gives the same numbers as
in 0.7.0. Two things can matter when you upgrade:

- `load_hyperopt` now warns when a Freqtrade result file has a version it was not written for. Code that turns warnings
  into errors stops there.
- Two outputs grow: `to_dict()` and `--json` have the new key `profit_concentration`, and for a trial with a profit
  `notes` has one more sentence. The Markdown report also has one more row. The text of `explain()` and of the command
  line stays the same.

### Added

- `spa(..., studentize="resample")` and `stepm(..., studentize="resample")` bring the false alarm rate much closer to
  5 % when the history is short or the search is wide: in our simulations at most 10 of 100 searches without skill
  passed the SPA test, and up to 42 with the default. It takes about twice as long and finds real skill less often in
  short histories. `audit()` still uses the default. [docs/bootstrap.md](docs/bootstrap.md#studentize-every-resample)
  says when to use it.
- [docs/false-alarms.md](docs/false-alarms.md) shows how often each check calls pure luck a discovery, measured in
  240,000 simulated searches. All bars of `audit()` together let luck pass in fewer than 8 of 100 searches.
- `profit_concentration()` says how many of the best periods hold a strategy's whole profit, next to the number that
  normally distributed returns would give, and `audit()` reports it for the selected trial. Guide:
  [docs/concentration.md](docs/concentration.md).
- `effective_n(..., signed=True)` counts the long and the short version of a rule as two trials. The default still
  counts them as one, which is too few for the deflated Sharpe ratio ([#23](https://github.com/javadzareei/overfit-audit/issues/23)).
- The README shows a recording of the quick start.

### Changed

- `load_hyperopt` warns once when a `.fthypt` file carries a `fthypt_fileversion` other than 2, and reads it anyway.
- The guides warn against a longer `mean_block` as a stricter test: in short histories it makes SPA and StepM reject
  more often, not less.
- The source package on PyPI no longer contains the benchmark scripts and the recording.
- The release workflow records the network calls of its build and test jobs (Harden-Runner in audit mode).

## [0.7.0] - 2026-12-23

You can now audit a whole backtesting.py or vectorbt parameter search in two lines, and let a script or CI job stop
when the best result looks like luck. One call can now stop or give another p-value: a benchmark given as a one-column
DataFrame is matched to the returns by its index, see "Fixed". Two outputs grow: `to_dict()` and `--json` have the new
key `sharpe_vs_benchmark`, and `audit()` with a benchmark series reports one more comparison.

### Added

- Adapters for backtesting.py and vectorbt: `returns_table()` turns a whole parameter search into the table that
  `audit()` reads, and `returns_from_equity()` does it for equity curves from any other tool.
  Guides: [backtesting.py](docs/backtesting_py.md), [vectorbt](docs/vectorbt.md), [equity curves](docs/equity.md).
- `overfit-audit audit FILE --strict` ends with PASS or FAIL and exit code 0 or 1 for scripts and CI. The bars can be
  moved, and `--json` holds the result as `gate`.
- `lookahead.delay_scan` repeats a backtest with every position taken 0 to 3 bars late and says whether the Sharpe
  ratio drops more sharply than chance explains, which is what a strategy does that uses a price too early.
- `sharpe.sharpe_difference` tests whether two strategies have the same Sharpe ratio (Ledoit-Wolf with Newey-West
  weights, or Memmel), and `audit()` reports it when the benchmark is a series.
- `costs.break_even_cost` gives the transaction cost at which a strategy's mean return and Sharpe ratio fall to zero or
  to a target, from returns before costs and turnover.

### Fixed

- A benchmark given as a one-column DataFrame is matched to the returns by its index in `audit()`, `reality_check`,
  `spa` and `stepm`, as a Series already was. Before, its index was ignored, so rows in another order gave a wrong
  p-value; now an index that does not match is refused.
- The CLI exits quietly when a reader such as `head` closes the output pipe early. Thanks to @Aahil-Riyaz.

## [0.6.0] - 2026-12-22

You can now audit a CSV file without writing Python. One change can stop code that ran before: `audit()`
refuses numbers that look like account values or prices. Convert them to returns first, or pass
`values="returns"` if they really are returns.

### Added

- Command line: `overfit-audit audit trials.csv` audits a CSV file and explains the result and its limits in
  plain words, and `overfit-audit example trials.csv` writes a file to try. The same text is available as
  `AuditReport.explain()`. [docs/command-line.md](docs/command-line.md) is a five-minute guide.
- `stepm` and `audit()` warn when `n_boot` is below 1,000, because the StepM cutoffs are noisy then. The
  calculation still runs. Thanks to @NANA-YMS.

### Changed

- `audit()` refuses numbers that look like account values or prices instead of calling noise a triumph; pass
  `values="returns"` if they really are returns.

### Fixed

- `freqtrade.daily_returns` reports an unknown time zone as a `ValueError` that names the zone.

## [0.5.0] - 2026-12-22

One change can stop code that ran before: `audit()` with `n_trials` larger than the number of return columns now
needs `sr_variance`. Compute it from the Sharpe ratios of all trials, not only the ones you pass.

### Fixed

- `audit()` refuses a subset of a larger search unless `sr_variance` from all
  trials is given, so the DSR is no longer inflated when only the best trials
  are passed. `docs/sharpe.md` shows how to get the variance.

### Changed

- The package version is set in one place, `src/overfit_audit/__init__.py`; `pyproject.toml` reads it at build time, and the release workflow checks the tag against the built wheel.
- CI pins every GitHub Action to a commit, checks out without saved credentials, lints the workflows with zizmor, type-checks with mypy and reports test coverage.

## [0.4.0] - 2026-12-18

### Added

- `random_trade_null` reports `min_candidates`, the smallest entry window across trades.
- `cscv(..., purge=k)` excludes k bars on each side of each boundary between sample halves.
- `WalkForward.split` and `CombinatorialPurgedKFold.split` take a `label_end`
  argument, the last row each label uses, and remove training rows whose label
  span overlaps a test label span. This works next to the fixed-row `purge`.
- `effective_n(..., bias_correction=True)` corrects the eigenvalue count for
  the upward bias of sample correlations. Pass `bias_correction=False` for the
  earlier uncorrected count.
- `overfit_audit.trials.benjamini_hochberg` adjusts a family of per-trial
  p-values for false discovery rate control. It keeps the input order and
  rejects values outside [0, 1].

### Changed

- `check_warmup` accepts seeded sampling with `n_starts` and compares duplicate starts once.
- `sharpe_ratio` requires three observations. Sharpe and CSCV reject nearly constant returns.
- Bootstrap means draw indices in bounded batches, preserving seeded results and generator state.
- `WalkForward` now rejects `purge >= train_size` instead of yielding an empty training window.
- `effective_n` with `method="eigen"` now corrects squared sample correlations
  for their small-sample bias, so independent trials count as close to their
  number even with short histories (before, 250 trials over 250 rows counted as
  about half). The secondary DSR in `audit()` uses this count, so it can change.
- `reality_check`, `spa` and `stepm` match a pandas benchmark to pandas returns
  by index label rather than by position, and refuse indexes with different
  labels.
- CI tests the oldest dependency versions `pyproject.toml` allows (Python 3.10 with numpy 1.24,
  scipy 1.10, pandas 2.0 and arch 7.0) and pandas 3 on Python 3.13.
- SECURITY.md describes what the Claude Code plugin skills do and run.
- `nulls.garch11` now runs the GARCH recursion on log returns and returns
  simple returns `exp(x) - 1`, so no return falls below -100% and price paths
  stay positive with heavy tails or high volatility. Draws for a given seed
  differ slightly from earlier versions.
- `check_future_perturbation` scales each future row by one factor instead of
  each cell by its own, so OHLC order within a row is kept, and numeric
  columns keep their dtype (integers are rounded and clipped to their range).
- The stationary bootstrap builds its resample indices in place, which cuts
  their peak memory by about half. Draws for a given seed are unchanged.
- When CSCV drops the oldest rows to fit whole blocks, the Markdown report
  says how many next to the PBO estimate (`oldest rows dropped = N`).
- Package metadata lists Python 3.10 to 3.13 as supported versions.

### Fixed

- Both time-series splitters accept targets and groups in `get_n_splits`, so scikit-learn's
  `GridSearchCV` and `RandomizedSearchCV` can use them as `cv`.
- `check_truncation`, `check_future_perturbation` and `check_warmup` report `n_compared` as a plain
  `int` on every pandas version. On pandas 2.0 it was a NumPy integer, so
  `json.dumps(report.to_dict())` failed.
- The Freqtrade adapter refuses a `latest_backtest` pointer that is absolute
  or leads outside the pointer's directory, and refuses export files and
  `.zip` members larger than `MAX_EXPORT_BYTES` (1 GiB unpacked) before
  reading them into memory.
- Report labels and look-ahead values use one JSON form for non-finite
  numbers: NaN becomes `null` and infinities become `"inf"` or `"-inf"`.
  Labels that are NaN or NumPy floats no longer break `to_dict()`.

### Documentation

- `simulate_trades` docs say that a gap through the stop still fills at the
  stop level, and that overlapping trades are all counted, so results can look
  better than live trading.
- Clarify that `StepMResult.critical_values` follows step order, including a
  possible final stopping step, and test the mapping. (#52)
- A reproducible point-in-time audit cookbook in
  `examples/point_in_time_cookbook/`.
- Docs explain MinTRL, the PBO rank convention and the sample variance used,
  and why automatic bootstrap block lengths can be short.
- The offline Freqtrade demo covers 96 days across four synthetic trials and
  aligns returns to a verified coverage window.
- The README lists all related tools.
- `examples/plots.py` draws a histogram of the quickstart's CSCV rank logits
  without a display, marking the out-of-sample median, PBO and split count, and
  `docs/pbo.md` explains it. Matplotlib stays optional.

### Project

- Issue forms, a pull request template, a governance document, a weekly
  Dependabot check for GitHub Actions, a pinned PyPI publish action, a current
  status section in the roadmap and a CONTRIBUTORS.md file.

## [0.3.0] - 2026-12-16

### Changed

- **Migration:** integers passed to `audit(selected=...)` now always mean a
  zero-based position, even when the DataFrame has integer labels. If your
  code previously selected by an integer label, pass that column's position
  explicitly or rename it to a unique non-integer label before selecting it. (#28)
- **Migration:** direct `cscv` calls now require at least two trial columns.
  Guard single-trial inputs before calling it, or use `audit`, which already
  skips PBO for one trial. (#30)
- `effective_n` warns when used with multiple trials and only two periods,
  while retaining both methods' previous numerical results. (#30)

### Documentation

- Explain the finite-resampling conventions used by Reality Check, StepM, and
  the random-trade null. (#27)
- Fix GitHub math formatting in the Sharpe, split, and trial guides. (#29)

## [0.2.2] - 2026-12-16

### Added

- Add a runnable offline Freqtrade Hyperopt audit example with sample exports and documentation.
- Make first contribution steps easier to find and show the effective number of trials in the quick start.

### Fixed

- Reject boolean `total_profit` values when using the hyperopt profit fallback.
- Escape literal backslashes in Markdown report cells so a following pipe stays inside the cell.

## [0.2.1] - 2026-12-14

Documentation and packaging only; no change to the library code.

### Added

- `ROADMAP.md` with the release scope, possible future work and good first
  issues, and `SECURITY.md` with how to report a vulnerability.
- Repository and Changelog links in the package metadata, shown on PyPI.

### Changed

- README: opens with the question the library answers, a short example with
  its real output, badges and a "Who it is for" section. All links are
  absolute, so they work on the PyPI project page.

### Removed

- `AGENTS.md` and `docs/SPEC.md` from the repository. Neither was part of the
  published package.

## [0.2.0] - 2026-12-12

### Added

- Claude Code plugin: `.claude-plugin/` and three skills (`audit-search`,
  `check-lookahead`, `trade-null`) that run the audits from Claude Code.
- `overfit_audit.nulls`: same-shape random-trade null test (`simulate_trades`,
  `draw_entries`, `random_trade_null`, and frozen result dataclass `TradeNull`)
  that holds price drift, calendar window, side, stop, target, holding limit,
  and round-trip cost fixed while randomising only entry times.
- `overfit_audit.report.audit`: when `T` is below the new module constant
  `SMALL_SAMPLE_T` (30), the report adds one note saying that the Reality
  Check, SPA and StepM p-values are unreliable at this length, and sets the
  new `AuditReport.small_sample_warning` field (also in `to_dict()`). No input
  is refused and no p-value changes. `docs/bootstrap.md` and the docstrings of
  `reality_check`, `spa` and `stepm` give the small-sample rejection rates.

### Changed

- `overfit_audit.sharpe`: `annualise` and `deannualise` raise `ValueError`
  when `periods_per_year` is not finite or not positive;
  `deflated_sharpe_ratio` refuses a `bool` for `n_trials`.
- `overfit_audit.splits.WalkForward`: `anchored` must be a `bool`.
- `overfit_audit.adapters.freqtrade.load_hyperopt`: a null or invalid
  `current_epoch` or `loss` raises `ValueError` naming the line.
- `overfit_audit.nulls`: null values within `numpy.isclose` of the observed
  statistic (`rtol=1e-9`, `atol=1e-12`) count as ties.
- `overfit_audit.nulls`: a price `DatetimeIndex` must be strictly increasing
  (sorted oldest first, no duplicate timestamps); otherwise `ValueError`.
- `overfit_audit.nulls`: missing values in `entry`, `side`, `stop` and
  `max_bars` raise `ValueError` naming the column and row; `target` accepts
  only `NaN` for "no target".
- `overfit_audit.nulls.random_trade_null`: entries are drawn and statistics
  summed in a fixed trade order, so results do not depend on the row order of
  `trades`.

## [0.1.0] - 2026-12-05

First public release.

### Added

- `overfit_audit.sharpe`: per-period Sharpe ratio, sample moments (Pearson
  kurtosis), Mertens standard error, Probabilistic Sharpe Ratio (PSR), Minimum
  Track Record Length (MinTRL), exact and paper-approximate expected maximum
  standard normal, Deflated Sharpe Ratio (DSR), and `annualise`/`deannualise`.
- `overfit_audit.trials`: `trial_sharpes` and `effective_n` (eigenvalue
  participation ratio and complete-linkage correlation clustering).
- `overfit_audit.pbo`: vectorised combinatorially symmetric cross-validation
  (`cscv`) returning PBO, rank logits, degradation fit, and out-of-sample loss
  probability (`PBOResult`).
- `overfit_audit.bootstrap`: Politis-White-Patton `optimal_block_length`,
  stationary bootstrap resampling, White's `reality_check`, Hansen's `spa`,
  and Romano-Wolf `stepm`.
- `overfit_audit.splits`: scikit-learn compatible `WalkForward` (rolling or
  anchored with purge) and `CombinatorialPurgedKFold` (with purge, embargo, and
  `paths()`).
- `overfit_audit.lookahead`: `check_truncation`, `check_future_perturbation`,
  and `check_warmup` signal audits returning `LookaheadReport`.
- `overfit_audit.nulls`: synthetic return generators (`gbm`, `garch11`,
  `block_bootstrap`) and `false_positive_rate` with exact 95% Clopper-Pearson
  confidence intervals.
- `overfit_audit.report`: end-to-end `audit()` function and `AuditReport` with
  `to_markdown()` and JSON-safe `to_dict()`.
- `overfit_audit.adapters.freqtrade`: experimental readers (`load_backtest`,
  `daily_returns`, `load_hyperopt`) for Freqtrade's documented export formats.
- Module documentation under `docs/`, quick-start example
  `examples/quickstart.py`, `CONTRIBUTING.md`, and `CITATION.cff`.

[Unreleased]: https://github.com/javadzareei/overfit-audit/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/javadzareei/overfit-audit/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/javadzareei/overfit-audit/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/javadzareei/overfit-audit/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/javadzareei/overfit-audit/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/javadzareei/overfit-audit/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/javadzareei/overfit-audit/releases/tag/v0.4.0
[0.3.0]: https://github.com/javadzareei/overfit-audit/releases/tag/v0.3.0
[0.2.2]: https://github.com/javadzareei/overfit-audit/releases/tag/v0.2.2
[0.2.1]: https://github.com/javadzareei/overfit-audit/releases/tag/v0.2.1
[0.2.0]: https://github.com/javadzareei/overfit-audit/releases/tag/v0.2.0
[0.1.0]: https://github.com/javadzareei/overfit-audit/releases/tag/v0.1.0
