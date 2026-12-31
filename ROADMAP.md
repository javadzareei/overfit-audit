# overfit-audit roadmap

Version `0.9.0` (the current release) covers the deflated Sharpe ratio and related Sharpe statistics, effective trial counts,
probability of backtest overfitting (CSCV), White's Reality Check, Hansen's SPA, Romano-Wolf StepM,
purged walk-forward and combinatorial purged cross-validation, look-ahead checks, null models and a
same-shape random-trade null, a one-call `audit()` report, a command line for CSV files with a pass or fail result for CI,
adapters for backtesting.py and vectorbt, a comparison of two Sharpe ratios, the break-even transaction cost, profit concentration, an experimental
Freqtrade reader and a Claude Code plugin.

<!-- status:start -->
## Current status

Last reviewed: 2026-12-30. This section lists the open issues and pull requests on that date, so you can see what is known, what is being worked on and where help is welcome. The issue tracker is always more current: [open issues](https://github.com/javadzareei/overfit-audit/issues), [good first issues](https://github.com/javadzareei/overfit-audit/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22), [help wanted](https://github.com/javadzareei/overfit-audit/issues?q=is%3Aopen+is%3Aissue+label%3A%22help+wanted%22).

### In progress

Pull requests under review or being revised:

- [#60](https://github.com/javadzareei/overfit-audit/pull/60) Draw only the requested number of rows in block_bootstrap
- [#68](https://github.com/javadzareei/overfit-audit/pull/68) Cap cscv n_blocks at 16 so the split count cannot exhaust memory
- [#72](https://github.com/javadzareei/overfit-audit/pull/72) Refuse subset sr_variance in audit() for larger searches
- [#100](https://github.com/javadzareei/overfit-audit/pull/100) Add optional Newey-West standard errors for PSR, DSR and MinTRL
- [#133](https://github.com/javadzareei/overfit-audit/pull/133) Test the adapters against the real libraries every week
- [#146](https://github.com/javadzareei/overfit-audit/pull/146) Fix StepM warning location for audit callers
- [#174](https://github.com/javadzareei/overfit-audit/pull/174) Refuse a column of numeric dates among the strategies (draft)
- [#191](https://github.com/javadzareei/overfit-audit/pull/191) Show how often real skill is missed (draft)
- [#192](https://github.com/javadzareei/overfit-audit/pull/192) Design note: auditing eval scores and hyperparameter searches
- [#195](https://github.com/javadzareei/overfit-audit/pull/195) Add --benchmark to the command line
- [#197](https://github.com/javadzareei/overfit-audit/pull/197) Refresh ROADMAP.md: regenerate the status section and drop finished work
- [#198](https://github.com/javadzareei/overfit-audit/pull/198) Compare the Freqtrade fixtures with the released 2026.11 format
- [#203](https://github.com/javadzareei/overfit-audit/pull/203) Add the Harvey-Liu haircut Sharpe ratio
- [#204](https://github.com/javadzareei/overfit-audit/pull/204) Say in the report how it was made

### Known problems

Confirmed bugs. A fix is welcome for any of them; comment on the issue first so two people do not do the same work.

- [#166](https://github.com/javadzareei/overfit-audit/issues/166) A numeric date column with an unknown name is audited as a strategy, and --strict can pass because of it - pull request #174 open
- [#171](https://github.com/javadzareei/overfit-audit/issues/171) Five small fixes: masked and complex input, damaged zip exports, empty walk-forward folds, "0% of cases" (help wanted, good first issue)

### Good first issues

Small, self-contained tasks with acceptance criteria, suitable for a first contribution.

- [#7](https://github.com/javadzareei/overfit-audit/issues/7) Document how results compare with other implementations (documentation)
- [#35](https://github.com/javadzareei/overfit-audit/issues/35) CONTRIBUTING and CI: add mypy and ruff format --check (documentation)
- [#48](https://github.com/javadzareei/overfit-audit/issues/48) Link the related tools from every README (documentation)
- [#51](https://github.com/javadzareei/overfit-audit/issues/51) block_bootstrap draws a longer index vector than it needs - pull request #60 open
- [#67](https://github.com/javadzareei/overfit-audit/issues/67) Cap cscv n_blocks so the split count cannot exhaust memory (help wanted) - pull request #68 open
- [#78](https://github.com/javadzareei/overfit-audit/issues/78) Move CI off GitHub Actions that target the deprecated Node.js 20 (help wanted)

### Help wanted

Larger tasks where outside help is especially welcome.

- [#10](https://github.com/javadzareei/overfit-audit/issues/10) Try the offline Freqtrade demo and report friction
- [#40](https://github.com/javadzareei/overfit-audit/issues/40) Autocorrelation-adjusted PSR, DSR and MinTRL - pull request #100 open
- [#41](https://github.com/javadzareei/overfit-audit/issues/41) Hansen's model confidence set
- [#43](https://github.com/javadzareei/overfit-audit/issues/43) Harvey-Liu-Zhu haircut Sharpe ratio - pull request #203 open
- [#130](https://github.com/javadzareei/overfit-audit/issues/130) Test the adapters against the real backtesting.py and vectorbt every week - pull request #133 open
- [#163](https://github.com/javadzareei/overfit-audit/issues/163) Browser page: the first visit can take over a minute without a sign of life
- [#168](https://github.com/javadzareei/overfit-audit/issues/168) Command line: compare with a benchmark such as buy-and-hold (--benchmark) - pull request #195 open
- [#173](https://github.com/javadzareei/overfit-audit/issues/173) Say whether the data could have shown a real edge at all, when a search misses the bars
- [#175](https://github.com/javadzareei/overfit-audit/issues/175) A PASS from --strict does not say which bars were used and which checks did not count
- [#176](https://github.com/javadzareei/overfit-audit/issues/176) Let a report say how it was made: version, seed, benchmark and which table - pull request #204 open
- [#180](https://github.com/javadzareei/overfit-audit/issues/180) Command line: read Parquet files

### Other planned improvements

Accepted ideas and maintenance work that is not scheduled yet.

- [#38](https://github.com/javadzareei/overfit-audit/issues/38) Freqtrade fixtures come from a develop build, and load_hyperopt does not check the format version
- [#115](https://github.com/javadzareei/overfit-audit/issues/115) Proposal: a first useful answer in five minutes, from a CSV file
- [#148](https://github.com/javadzareei/overfit-audit/issues/148) Is the best of many prompts or hyperparameter sets just luck? (design)
- [#172](https://github.com/javadzareei/overfit-audit/issues/172) Keep a log of every try, so that the audit always sees the whole search
- [#181](https://github.com/javadzareei/overfit-audit/issues/181) The picked variant also has a drawdown that looks too small (design)
- [#182](https://github.com/javadzareei/overfit-audit/issues/182) A report in one HTML file, to send to somebody else (design)

<!-- status:end -->

## Possible future work

- Adapters for more backtesting tools, when somebody asks for one.
- More worked examples and plots in the documentation.

Nothing here is promised for a date. Open an issue to discuss a new module or API change before
implementing it (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Good first issues

The small, self-contained tasks for a first contribution live in the status section above
(under **Good first issues**) so that they cannot go stale here; the issue tracker is always
more current. A conventions page lives at [docs/conventions.md](docs/conventions.md).
