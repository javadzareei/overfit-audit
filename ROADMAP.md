# overfit-audit roadmap

Version `0.9.0` (the current release) covers the deflated Sharpe ratio and related Sharpe statistics, effective trial counts,
probability of backtest overfitting (CSCV), White's Reality Check, Hansen's SPA, Romano-Wolf StepM,
purged walk-forward and combinatorial purged cross-validation, look-ahead checks, null models and a
same-shape random-trade null, a one-call `audit()` report, a command line for CSV files with a pass or fail result for CI,
adapters for backtesting.py and vectorbt, a comparison of two Sharpe ratios, the break-even transaction cost, profit concentration, an experimental
Freqtrade reader and a Claude Code plugin.

<!-- status:start -->
## Current status

Last reviewed: 2026-12-24. This section lists the open issues and pull requests on that date, so you can see what is known, what is being worked on and where help is welcome. The issue tracker is always more current: [open issues](https://github.com/javadzareei/overfit-audit/issues), [good first issues](https://github.com/javadzareei/overfit-audit/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22), [help wanted](https://github.com/javadzareei/overfit-audit/issues?q=is%3Aopen+is%3Aissue+label%3A%22help+wanted%22).

### In progress

Pull requests under review or being revised:

- [#60](https://github.com/javadzareei/overfit-audit/pull/60) Draw only the requested number of rows in block_bootstrap
- [#68](https://github.com/javadzareei/overfit-audit/pull/68) Cap cscv n_blocks at 16 so the split count cannot exhaust memory
- [#72](https://github.com/javadzareei/overfit-audit/pull/72) Refuse subset sr_variance in audit() for larger searches
- [#100](https://github.com/javadzareei/overfit-audit/pull/100) Add optional Newey-West standard errors for PSR, DSR and MinTRL
- [#133](https://github.com/javadzareei/overfit-audit/pull/133) Test the adapters against the real libraries every week
- [#139](https://github.com/javadzareei/overfit-audit/pull/139) Build the docs/ pages into a documentation site in CI

### Good first issues

Small, self-contained tasks with acceptance criteria, suitable for a first contribution.

- [#7](https://github.com/javadzareei/overfit-audit/issues/7) Document how results compare with other implementations (documentation)
- [#35](https://github.com/javadzareei/overfit-audit/issues/35) CONTRIBUTING and CI: add mypy and ruff format --check (documentation)
- [#36](https://github.com/javadzareei/overfit-audit/issues/36) DSR report note: say that sr_variance comes only from the columns passed in (documentation)
- [#48](https://github.com/javadzareei/overfit-audit/issues/48) Link the related tools from every README (documentation)
- [#51](https://github.com/javadzareei/overfit-audit/issues/51) block_bootstrap draws a longer index vector than it needs - pull request #60 open
- [#67](https://github.com/javadzareei/overfit-audit/issues/67) Cap cscv n_blocks so the split count cannot exhaust memory (help wanted) - pull request #68 open
- [#78](https://github.com/javadzareei/overfit-audit/issues/78) Move CI off GitHub Actions that target the deprecated Node.js 20 (help wanted)

### Help wanted

Larger tasks where outside help is especially welcome.

- [#10](https://github.com/javadzareei/overfit-audit/issues/10) Try the offline Freqtrade demo and report friction
- [#40](https://github.com/javadzareei/overfit-audit/issues/40) Autocorrelation-adjusted PSR, DSR and MinTRL - pull request #100 open
- [#41](https://github.com/javadzareei/overfit-audit/issues/41) Hansen's model confidence set
- [#43](https://github.com/javadzareei/overfit-audit/issues/43) Harvey-Liu-Zhu haircut Sharpe ratio
- [#44](https://github.com/javadzareei/overfit-audit/issues/44) Break-even transaction cost
- [#46](https://github.com/javadzareei/overfit-audit/issues/46) Hosted documentation with rendered math (documentation) - pull request #139 open
- [#130](https://github.com/javadzareei/overfit-audit/issues/130) Test the adapters against the real backtesting.py and vectorbt every week - pull request #133 open

### Other planned improvements

Accepted ideas and maintenance work that is not scheduled yet.

- [#38](https://github.com/javadzareei/overfit-audit/issues/38) Freqtrade fixtures come from a develop build, and load_hyperopt does not check the format version
- [#115](https://github.com/javadzareei/overfit-audit/issues/115) Proposal: a first useful answer in five minutes, from a CSV file
- [#145](https://github.com/javadzareei/overfit-audit/issues/145) audit(): warn earlier, or use the resampled standard deviations, for SPA and StepM

<!-- status:end -->

## Possible future work

- Lower peak memory in the stationary bootstrap for long histories.
- Adapters for more backtesting tools, when somebody asks for one.
- More worked examples and plots in the documentation.
- A documentation page on the conventions behind each statistic and how they differ between
  implementations.

Nothing here is promised for a date. Open an issue to discuss a new module or API change before
implementing it (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Good first issues

### Lower the memory use of `stationary_bootstrap_indices`

`stationary_bootstrap_indices` builds three `n_boot x n_obs` arrays at once (about 1.2 GB for
`n_obs = 5000`, `n_boot = 10000`). Draw the indices in batches so peak memory stays near the batch size,
and say in the pull request whether results for a given seed stay identical.

### Add an example that audits a Freqtrade hyperopt run end to end

Add a runnable, offline example with tiny synthetic Freqtrade output files that builds the trial return
table and prints `audit(...).to_markdown()`. Link it from `docs/freqtrade.md`.

### Add a plotting example for PBO

An example script (matplotlib, not a package dependency) that draws the rank-logit histogram and the
in-sample against out-of-sample scatter from `pbo(...)`, with the images added to `docs/pbo.md`.

### Document how results compare with other implementations

A `docs/conventions.md` page listing the conventions used for each statistic, with formulas and
references.
