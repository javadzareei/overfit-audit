# Changelog

All notable changes to `overfit-audit` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/javadzareei/overfit-audit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/javadzareei/overfit-audit/releases/tag/v0.1.0
