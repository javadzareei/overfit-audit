# overfit-audit 0.1 specification

This document fixes the scope, API and acceptance tests of version 0.1. Code is
written fresh from the cited papers. Anything not listed here is out of scope
for 0.1.

## 1. Conventions (all modules)

- **Input shape.** Trial returns are a `T x N` matrix: rows are periods (oldest
  first), columns are trials (strategy variants). Accept NumPy arrays and pandas
  DataFrames; when a DataFrame is given, use its column labels as trial names
  in results, otherwise use `"trial_0"`, `"trial_1"`, ... A single series
  (1-D array or Series) is one trial.
- **Units.** Sharpe ratios are per period, never annualised inside the library.
  Kurtosis is Pearson (normal = 3).
- **Validation.** Use `overfit_audit._validation.as_returns_1d` / `as_returns_2d`.
  NaN, infinite values, too few rows and constant series raise `ValueError`
  with a message that says what to fix. Never fill or drop data silently.
- **Randomness.** Every function that draws random numbers takes
  `seed: int | numpy.random.Generator | None = None` and uses
  `numpy.random.default_rng(seed)`. Same seed, same result.
- **Results.** Return frozen dataclasses with a `to_dict()` method (JSON-safe:
  floats, ints, strings, lists). No printing, no logging at INFO or above, no
  global state.
- **Dependencies.** Runtime: numpy, scipy, pandas only. `arch` may be used in
  tests as an independent reference, never at runtime.
- **Style.** Python >= 3.10, full type hints, NumPy-style docstrings that state
  the formula and cite the paper, `ruff check` clean, vectorised NumPy where the
  loop count can exceed ~1e4.
- **Tests.** pytest, deterministic, no network. The whole suite should run in
  under 60 s on one CPU; mark longer Monte Carlo checks `@pytest.mark.slow`
  (they still run in CI).

## 2. `sharpe` (done, owned by the core maintainers)

`sharpe_ratio`, `moments`, `sharpe_std_error`, `psr_from_stats`,
`probabilistic_sharpe_ratio`, `min_track_record_length`,
`expected_max_standard_normal` (`"exact"` numerical integral, `"approx"` paper
closed form), `expected_max_sharpe`, `dsr_from_stats`, `deflated_sharpe_ratio`
(returns `DeflatedSharpe`), `annualise`, `deannualise`. Do not change this
module or its tests without an explicit request; import from it freely.

## 3. `trials`: effective number of independent trials

```python
trial_sharpes(returns) -> pandas.Series                 # per-period Sharpe of each column
effective_n(returns, method="eigen" | "clusters", threshold=0.5) -> EffectiveTrials
```

- `"eigen"`: participation ratio of the eigenvalues of the correlation matrix,
  `N_eff = (sum l)^2 / sum(l^2)`; 1 for perfectly correlated trials, N for
  uncorrelated ones.
- `"clusters"`: complete-linkage hierarchical clustering on the distance
  `sqrt((1 - rho) / 2)`, cut so that every pair inside a cluster has correlation
  >= `threshold`; `N_eff` = number of clusters. Use `scipy.cluster.hierarchy`.
- `EffectiveTrials(n_eff: float, n_trials: int, method: str, labels: list[int] | None)`.
- One column: `n_eff = 1` for both methods (do not call the linkage routine).
- Bias warning (put it in the docstring and docs): the participation ratio of a
  *sample* correlation matrix is biased low unless N is much smaller than T
  (independent trials give about 0.5 N at T = N = 250 and 0.2 N at T = 250,
  N = 1000). A smaller N makes the DSR more optimistic, so `effective_n` is a
  secondary diagnostic, never the default N for deflation.
- Tests: identical columns -> 1; independent columns -> close to N (eigen within
  10 % for T=2000, N=20); two blocks of highly correlated columns -> 2 clusters;
  1 <= N_eff <= N always; one column -> 1.

## 4. `pbo`: probability of backtest overfitting (CSCV)

Bailey, Borwein, Lopez de Prado and Zhu (2017), "The probability of backtest
overfitting", Journal of Computational Finance 20(4).

```python
cscv(returns, n_blocks=16, metric="sharpe" | Callable[[ndarray], ndarray]) -> PBOResult
```

- Split the rows into `n_blocks` (even, >= 4) contiguous blocks of equal size;
  when `T` is not a multiple, drop the **oldest** `T mod n_blocks` rows and
  report how many were dropped.
- For every one of the `C(S, S/2)` ways to choose half the blocks as
  in-sample (IS): compute `metric` for every trial on IS and on the complement
  (OOS); select the IS-best trial (ties -> lowest column index); take its OOS
  relative rank `w = rank / (N + 1)` (average ranks for ties, rank 1 = worst)
  and logit `lambda = ln(w / (1 - w))`.
- `PBOResult` fields: `pbo` (share of splits with `lambda <= 0`), `logits`
  (ndarray), `n_splits`, `n_blocks`, `rows_dropped`, `is_best` (index chosen per
  split), `is_perf`, `oos_perf` (of the chosen trial per split),
  `degradation_slope` and `degradation_intercept` (OLS of `oos_perf` on
  `is_perf`), `prob_oos_loss` (share of splits with `oos_perf < 0`).
- `metric="sharpe"` uses per-period Sharpe (mean / std, ddof=1) vectorised over
  columns. A callable receives a `rows x N` array and returns `N` values.
- Must handle `n_blocks=16` with N = 1000 trials in well under 10 s (vectorise
  the per-block sums once; build IS/OOS statistics from block sums).
- Tests: hand-checked tiny case (S=4, N=3, values chosen by hand); pure noise
  (N=50 iid normal columns, T=320, S=16): the mean PBO over 10 seeds lies in
  [0.35, 0.65] (a single seed varies too much: about 20 % of seeds fall outside
  [0.3, 0.7]); one column with a strong edge
  among noise -> PBO < 0.05; custom metric equals built-in for Sharpe;
  validation errors for odd `n_blocks` and `T < n_blocks`.

## 5. `bootstrap`: data-snooping tests

White (2000) "A reality check for data snooping", Econometrica 68(5);
Hansen (2005) "A test for superior predictive ability", JBES 23(4);
Romano and Wolf (2005) "Stepwise multiple testing as formalized data snooping",
Econometrica 73(4); Politis and Romano (1994) stationary bootstrap;
Politis and White (2004) with Patton, Politis and White (2009) correction for
the block length.

```python
optimal_block_length(x) -> float                          # Politis-White, stationary bootstrap
stationary_bootstrap_indices(n_obs, n_boot, mean_block, seed=None) -> ndarray  # re-export from _resample
reality_check(returns, benchmark=0.0, n_boot=2000, mean_block=None, seed=None) -> RealityCheckResult
spa(returns, benchmark=0.0, n_boot=2000, mean_block=None, seed=None) -> SPAResult
stepm(returns, benchmark=0.0, alpha=0.05, n_boot=2000, mean_block=None, seed=None) -> StepMResult
```

- Performance of trial k at time t: `d_kt = r_kt - b_t`, where `benchmark` is a
  scalar or a length-T series. Higher is better (note `arch` uses losses).
- `mean_block=None` -> `optimal_block_length` averaged over the columns of `d`,
  at least 1.
- `reality_check`: statistic `max_k sqrt(T) * mean(d_k)`, bootstrap of the
  re-centred maximum, p-value.
- `spa`: Hansen's studentised statistic with lower, consistent and upper
  p-values (`p_lower`, `p_consistent`, `p_upper`).
- `stepm`: Romano-Wolf StepM at level `alpha`; returns the names of trials
  that significantly beat the benchmark (in order of discovery) and the
  critical values per step.
- Result dataclasses carry the statistic(s), p-value(s), `n_boot`,
  `mean_block`, and trial names.
- Tests: strong edge -> all p-values < 0.01 and StepM finds it; pure noise ->
  p-values > 0.1 on average over seeds; agreement with `arch.bootstrap.SPA`
  and `arch.bootstrap.StepM` (losses = -returns) within 0.03 on p-values for
  a moderate case with `n_boot=5000` and the same block length;
  `optimal_block_length` within 1 % of `arch.bootstrap.optimal_block_length`
  (`stationary` column). The index generator and `as_rng` live in
  `overfit_audit._resample` (done, tested); use them in `bootstrap` and `nulls`.

## 6. `splits`: time-series splits without leakage

Lopez de Prado (2018), Advances in Financial Machine Learning, ch. 7 and 12.

```python
WalkForward(train_size, test_size, step=None, anchored=False, purge=0)
CombinatorialPurgedKFold(n_groups=6, n_test_groups=2, purge=0, embargo=0)
```

- Both follow the scikit-learn splitter protocol: `split(X, y=None, groups=None)`
  yields `(train_idx, test_idx)` integer arrays; `get_n_splits(X=None)`.
- `WalkForward`: sizes in rows (int). Rolling (fixed-length train) or anchored
  (train starts at 0). `step` defaults to `test_size`. `purge` removes that many
  rows from the end of each train window (for labels that look ahead).
  Incomplete final test windows are dropped.
- `CombinatorialPurgedKFold`: N contiguous groups, every choice of k groups as
  test; purge rows before each test group, embargo rows after it, from train.
  `paths(n_obs)` returns the `phi = k / N * C(N, k)` backtest paths as lists of
  `(split_index, test_idx)` covering every row exactly once per path.
- Tests (property-style, many sizes): train and test disjoint; every train row
  is before every test row in `WalkForward`; purge and embargo gaps respected;
  the number of splits and paths matches the formulas; each CPCV path covers
  all rows once.

## 7. `lookahead`: audits of signal functions

A *signal function* takes a pandas DataFrame (rows in time order, any columns)
and returns a Series or DataFrame with the same index: the value at row i is
what the strategy knows after row i.

```python
check_truncation(fn, data, cuts=None, n_cuts=40, seed=0, rtol=1e-9, atol=1e-12) -> LookaheadReport
check_future_perturbation(fn, data, cuts=None, n_cuts=20, seed=0, rtol=1e-9, atol=1e-12) -> LookaheadReport
check_warmup(fn, data, starts, last=1, rtol=1e-6, atol=1e-12) -> LookaheadReport
```

- Truncation: run on `data.iloc[:c]` for many cuts `c`; every output row before
  `c` must equal the full-run output (NaN equals NaN).
- Future perturbation: keep rows `< c`, replace rows `>= c` with a random
  permutation of themselves scaled by random factors in [0.5, 1.5] for numeric
  columns; outputs before `c` must not change.
- Warm-up: run on `data.iloc[s:]`; the last `last` outputs must match the full
  run within tolerance (detects recursive indicators that depend on history
  length).
- `LookaheadReport(ok: bool, n_compared: int, failures: list[Failure])`, where
  `Failure(check, cut, row_label, column, full_value, other_value)`; at most the
  first 100 failures are kept; `raise_if_failed()` raises `AssertionError` with
  a readable summary.
- Tests: `close.shift(-1)` caught by both truncation and perturbation; a
  centred rolling mean caught; a full-sample z-score caught; a trailing rolling
  mean passes; an EMA with `adjust=False` flagged by `check_warmup` with a short
  start and passing with a long one.

## 8. `nulls`: no-skill markets and false-positive calibration

```python
gbm(n_obs, n_assets=1, mu=0.0, sigma=0.01, corr=None, seed=None) -> ndarray
garch11(n_obs, omega=1e-6, alpha=0.08, beta=0.9, df=5.0, seed=None) -> ndarray
block_bootstrap(returns, n_obs=None, mean_block=20.0, demean=True, seed=None) -> ndarray
false_positive_rate(pipeline, generator, n_series=300, seed=0) -> FalsePositiveRate
```

- Generators return per-period simple returns (T x n_assets, or T for one
  asset). `garch11` uses standardised Student-t innovations (unit variance).
  `block_bootstrap` resamples rows with the stationary bootstrap and, with
  `demean=True`, removes each column's mean first (a null of zero drift that
  keeps volatility clustering and cross-correlation).
- `false_positive_rate`: calls `generator(rng)` then `pipeline(sample)` ->
  bool (did the procedure claim a discovery?) `n_series` times; returns
  `FalsePositiveRate(rate, n_hits, n_series, ci_low, ci_high)` with an exact
  Clopper-Pearson 95 % interval.
- Tests: generator moments (mean, variance, GARCH persistence) within Monte
  Carlo tolerance; demeaned bootstrap has mean ~0; Clopper-Pearson equals
  `scipy.stats.binomtest(...).proportion_ci(method="exact")`; a pipeline
  "PSR > 0.95" on `gbm` gives a rate whose interval contains 0.05.

## 9. `report`: one audit of a whole search

```python
audit(returns, selected=None, benchmark=0.0, n_trials=None, n_boot=2000,
      pbo_blocks=16, seed=0) -> AuditReport
```

- `selected`: column name or index of the chosen trial; default the column
  with the highest per-period Sharpe.
- `n_trials`: total number of trials tried, which can exceed the number of
  columns supplied (variants discarded without keeping returns); default the
  number of columns. Must be >= number of columns.
- Contents: selected trial name, its Sharpe, PSR(0), DSR with raw `n_trials`
  (the main figure, used by the notes) and, as a secondary line marked
  "optimistic when N is not much smaller than T", DSR with
  `effective_n(method="eigen")` scaled by `n_trials / N` when `n_trials > N`, PBO (skipped with a note when `T < 4 * pbo_blocks` or N < 2),
  Reality Check and SPA p-values, StepM survivors.
- `AuditReport.to_markdown()`: one table plus short plain-language notes, e.g.
  "DSR 0.62 < 0.95: the selected Sharpe ratio is not distinguishable from the
  best of 300 no-skill trials." No claim beyond what the numbers say.
- `to_dict()` JSON-safe.

## 10. `adapters.freqtrade` (experimental)

Freqtrade (GPL-3.0) is not a dependency and no Freqtrade code is copied; only
its documented output files are read.

```python
load_backtest(path) -> dict[str, pandas.DataFrame]       # strategy name -> trades
daily_returns(trades, starting_balance, tz="UTC") -> pandas.Series
load_hyperopt(path) -> pandas.DataFrame                  # one row per epoch
```

- `load_backtest` reads a backtest export (`.zip` with the result JSON inside,
  or the `.json` itself, or the `.last_result.json` pointer) and returns the
  `trades` of each strategy as a DataFrame with parsed timestamps.
- `daily_returns`: realised P&L per close date divided by the equity at the
  start of that day (starting balance plus earlier realised P&L); days without
  closes are 0.
- `load_hyperopt` reads a `.fthypt` file (JSON lines) and returns epoch number,
  loss, parameters (flattened) and the summary metrics present.
- Record in the module docstring which Freqtrade version's output format the
  fixtures follow, from Freqtrade's source on GitHub. Fixtures are small,
  synthetic, hand-made files in `tests/fixtures/freqtrade/`.
- Tests: loaders on the fixtures; `daily_returns` against a hand computation.

## 11. Documentation and packaging

- `README.md`: what it answers, install, a full quick start on synthetic data,
  a short "how to read the numbers" section, citation list, the AI-assistance
  note below, license.
- `docs/<module>.md` for each module: formulas (plain Markdown math), parameter
  meaning, pitfalls, references.
- `examples/quickstart.py`: synthetic search of 200 moving-average variants on
  `gbm` prices, then `audit(...)`; runs in under 30 s.
- `CHANGELOG.md`, `CONTRIBUTING.md`, `CITATION.cff`.
- AI-assistance note (README): "Parts of this library were written with the
  help of AI assistants (Anthropic Claude and OpenAI Codex wrote code, Google
  Gemini reviewed the formulas) and reviewed by the maintainer; every formula
  is tested against published values or an independent implementation."
- `src/overfit_audit/__init__.py` exports the modules `sharpe`, `trials`, `pbo`,
  `bootstrap`, `splits`, `lookahead`, `nulls`, `report`, `adapters` and the
  function `audit` (from `report`); `__version__ = "0.1.0"` when released.
