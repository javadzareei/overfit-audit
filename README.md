# overfit-audit

[![PyPI](https://img.shields.io/pypi/v/overfit-audit)](https://pypi.org/project/overfit-audit/)
[![Python](https://img.shields.io/pypi/pyversions/overfit-audit)](https://pypi.org/project/overfit-audit/)
[![CI](https://github.com/javadzareei/overfit-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/javadzareei/overfit-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/javadzareei/overfit-audit/blob/main/LICENSE)

**You tried 200 strategies and kept the best one. How much of its Sharpe ratio is luck?**

`overfit-audit` answers that with the standard statistics from the backtest-overfitting literature
(deflated Sharpe ratio, probability of backtest overfitting, White's Reality Check, Hansen's SPA,
Romano-Wolf StepM), plus checks for look-ahead leaks and purged walk-forward splits. It needs only
numpy, scipy and pandas. Status: alpha (`0.4.0`).

```bash
pip install overfit-audit
```

### 30-second example

Search 200 moving-average crossover rules on a **pure random walk** (there is no edge to find), keep the
best one, and audit the search ([full script](https://github.com/javadzareei/overfit-audit/blob/main/examples/quickstart.py)):

```python
# Excerpt: `trials` holds the 200 return series built in the full script.
report = audit(pd.DataFrame(trials), n_boot=2000, pbo_blocks=16, seed=0)
print(report.to_markdown())
```

To run it yourself, copy the Quick start code further down or
download the full script.

The best rule looks decent on its own (per-period Sharpe 0.0405, about 0.64 annualised). The audit says
it is luck:

| Check | Value | Reads as |
| --- | --- | --- |
| Deflated Sharpe ratio (200 trials) | 0.48 | below 0.95: not distinguishable from the best of 200 no-skill trials |
| Probability of backtest overfitting | 0.58 | the in-sample winner was below the out-of-sample median in 58% of splits |
| Reality Check p-value | 0.49 | no evidence any rule beats the benchmark |
| StepM survivors | 0 | no rule survives the multiple-testing correction |

Run the same audit on your own `T x N` table of strategy returns (rows are periods, columns are the
variants you tried).

### Who it is for

- You compare strategies or tune parameters. Freqtrade has an experimental adapter.
  For backtesting.py, vectorbt and other frameworks, pass a table of per-period returns
  with one column per trial and one row per time period.
- You read Bailey and López de Prado and want tested implementations instead of copying formulas from a
  paper.
- You teach or study empirical finance and want examples that show selection bias at work.

## What it answers

When you evaluate dozens or hundreds of strategy variants and keep the best
one, standard backtest metrics overstate true skill. `overfit-audit` estimates
how much of an observed backtest result is selection luck and checks for
common validation bugs:

| Module | Question | Methods | Docs |
| --- | --- | --- | --- |
| `sharpe` | Is the Sharpe ratio above zero, or above what the best of *N* no-skill trials would show? | Probabilistic Sharpe ratio (PSR), deflated Sharpe ratio (DSR), minimum track record length (MinTRL) | [docs/sharpe.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/sharpe.md) |
| `trials` | How many effectively independent trials are in the search? | Per-period trial Sharpes, eigenvalue participation ratio, correlation clustering | [docs/trials.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/trials.md) |
| `pbo` | How often does the in-sample winner underperform out of sample? | Combinatorially symmetric cross-validation (CSCV), PBO, rank logits, degradation fit | [docs/pbo.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/pbo.md) |
| `bootstrap` | Does any trial beat a benchmark after accounting for data snooping and serial correlation? | Politis-White optimal block length, White's Reality Check, Hansen's SPA, Romano-Wolf StepM | [docs/bootstrap.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/bootstrap.md) |
| `splits` | How do I split time series without label leakage? | Rolling/anchored purged `WalkForward`, `CombinatorialPurgedKFold` with embargo and backtest paths; both usable as `cv` in scikit-learn grid search | [docs/splits.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/splits.md) |
| `lookahead` | Does a signal function peek into the future or depend on history length? | Truncation check, future perturbation check, warm-up sensitivity check | [docs/lookahead.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/lookahead.md) |
| `nulls` | How often does my whole research pipeline claim a discovery on no-skill data, or do my trade entries beat random timing? | GBM, Student-t GARCH(1,1), demeaned stationary block bootstrap, Clopper-Pearson false-positive rate, same-shape random-trade null (`random_trade_null`) | [docs/nulls.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/nulls.md) |
| `report` | Can I run the core multiple-testing checks together in one call? | `audit()` and `AuditReport` (`to_markdown()`, `to_dict()`) | [docs/report.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/report.md) |
| `adapters.freqtrade` | *(Experimental)* How do I audit Freqtrade backtests and hyperopt runs? | `load_backtest`, `daily_returns`, `load_hyperopt` (reads output files only; no Freqtrade dependency) | [docs/freqtrade.md](https://github.com/javadzareei/overfit-audit/blob/main/docs/freqtrade.md) |

## Install

Python 3.10 or newer is required.

```bash
pip install overfit-audit   # runtime dependencies only (numpy, scipy, pandas)
```

For development, from a clone of this repository:

```bash
pip install -e ".[dev]"     # adds pytest, arch (reference tests only), ruff, mypy
```

## Use from Claude Code

Install this repository as a Claude Code plugin:

```text
/plugin marketplace add javadzareei/overfit-audit
/plugin install overfit-audit@overfit-audit
```

Included skills:

- `audit-search`: Audits a table of strategy trial returns (`T x N`) with `overfit_audit.audit` and explains DSR, PBO, Reality Check, SPA, and StepM in plain words.
- `check-lookahead`: Runs truncation, future-perturbation, and warm-up checks from `overfit_audit.lookahead` on a signal function to catch look-ahead leakage and history-length sensitivity.
- `trade-null`: Tests a trade list against same-shape random entries in matching time windows with `overfit_audit.nulls.random_trade_null` to separate entry timing from market drift.

## Quick start

Generate synthetic zero-drift daily prices with `nulls.gbm`, search 200
moving-average crossover variants without look-ahead, and audit the full
return matrix with `audit(...)`:

```python
import numpy as np
import pandas as pd
from overfit_audit import audit, nulls
from overfit_audit.trials import effective_n

asset_returns = nulls.gbm(n_obs=1200, mu=0.0, sigma=0.01, seed=0)
prices = pd.Series(np.cumprod(1.0 + asset_returns))

fast_windows = range(5, 45, 2)     # 20 fast windows
slow_windows = range(50, 250, 20)  # 10 slow windows -> 200 variants
warmup = max(slow_windows)

trials = {}
for fast in fast_windows:
    f_ma = prices.rolling(fast).mean().to_numpy()
    for slow in slow_windows:
        s_ma = prices.rolling(slow).mean().to_numpy()
        pos = np.where(f_ma[warmup - 1 : -1] > s_ma[warmup - 1 : -1], 1.0, -1.0)
        trials[f"ma_{fast}_{slow}"] = pos * asset_returns[warmup:]

returns = pd.DataFrame(trials)
print(f"Effective independent trials: {effective_n(returns).n_eff:.2f} of {returns.shape[1]}")
report = audit(returns, n_boot=2000, pbo_blocks=16, seed=0)
print(report.to_markdown())
```

See [examples/quickstart.py](https://github.com/javadzareei/overfit-audit/blob/main/examples/quickstart.py) for the complete runnable
script (runs in a few seconds).

### Same-shape random-trade null

To test whether a strategy's entry timing beats chance without being fooled by
market drift, `nulls.random_trade_null` keeps the observed price path,
calendar window, side, stop, target, holding limit, and round-trip cost fixed,
and randomises only the entry bars:

```python
import numpy as np
import pandas as pd
from overfit_audit import nulls

rng = np.random.default_rng(0)
dates = pd.date_range("2023-01-01", periods=365, freq="D")
close = pd.Series(100.0 * np.cumprod(1.0 + nulls.gbm(365, mu=0.002, sigma=0.015, seed=rng)), index=dates)
high = close * (1.0 + np.abs(rng.normal(0.0, 0.006, len(close))))
low = close * (1.0 - np.minimum(np.abs(rng.normal(0.0, 0.006, len(close))), 0.5))

trades = pd.DataFrame({
    "entry": dates[[10, 40, 75, 110, 150, 195, 240, 290]],
    "side": ["long"] * 8,
    "stop": [0.02] * 8,
    "target": [0.04] * 8,
    "max_bars": [10] * 8,
})
result = nulls.random_trade_null(trades, high, low, close, window="month", n_sims=1000, cost=0.001, seed=0)
print(f"observed={result.observed:.3f}R, null_mean={result.null_mean:.3f}R, p={result.p_value:.3f}")
```

Conventions used across all modules:

- **Input shape**: `T x N` matrix with rows in chronological order (oldest
  first) and columns as trials.
- **Units**: Sharpe ratios are **per period**, never annualised silently. Use
  `sharpe.annualise` / `sharpe.deannualise` to convert.
- **Kurtosis**: **Pearson** kurtosis (normal = 3), not excess kurtosis.
- **Sample estimates**: the Sharpe ratio uses the sample standard deviation
  of returns. DSR uses the sample variance of the supplied trial Sharpe
  ratios. Both use `ddof=1`.
- **Serial dependence**: set `hac_lags` on `audit`, PSR, DSR or
  `sharpe.min_track_record_length_from_returns` for [Newey-West standard
  errors](docs/sharpe.md#serial-dependence). Zero retains the IID default.
- **MinTRL**: `min_track_record_length` returns `math.inf`
  when the observed Sharpe ratio is at or below the benchmark.
- **PBO**: the leftmost column wins an in-sample tie.
  Out-of-sample ties receive the average rank. With an odd number of trials,
  a winner ranked exactly at the median counts as overfit (`logit = 0`).
- **Validation**: NaN, infinite values, constant series, and too-short inputs
  raise `ValueError` instead of being silently dropped or filled.
- **Serialization**: report labels and lookahead values serialize NaN as JSON
  null and infinities as the strings "inf" and "-inf".

### Audit a Freqtrade Hyperopt run

Try the [offline Freqtrade example](https://github.com/javadzareei/overfit-audit/blob/main/docs/freqtrade.md#run-the-offline-demo): four synthetic Hyperopt epochs and matching backtest exports in, a Markdown audit out. It runs from a clone of this repository, with no Freqtrade install, exchange data, or keys.

## How to read the numbers

- **Per-period Sharpe & PSR(0)**: PSR(0) is the probability that the selected
  trial's true Sharpe ratio is positive *assuming it was the only trial you ever
  tested*. High PSR(0) is common for the winner of a large search on pure noise.
- **DSR (raw `n_trials`)**: Deflates the Sharpe test against the expected
  maximum of `n_trials` no-skill trials (`SR_0`), accounting for skewness and
  kurtosis. Values below 0.95 mean the selected Sharpe is not distinguishable
  from selection luck at the 95% level. Always include discarded variants in
  `n_trials`.
- **DSR (effective `N`)**: Shown as a secondary diagnostic using the eigenvalue
  participation ratio of the trial correlation matrix, corrected for the
  small-sample bias of sample correlations. The count is still noisy when `N`
  is not much smaller than `T`; use raw `n_trials` as the primary figure.
- **PBO (CSCV)**: Fraction of combinatorially symmetric splits in which the
  in-sample winner ranks at or below the out-of-sample median. Values near or
  above 0.50 indicate that in-sample ranking did no better than chance out of
  sample. Also check `prob_oos_loss` for absolute out-of-sample performance.
- **Reality Check & SPA p-values**: Stationary-bootstrap tests of whether the
  best trial beats the benchmark after accounting for both multiple testing and
  serial correlation. Hansen's consistent SPA p-value (`p_consistent`) is
  generally more powerful than White's Reality Check when poor variants are
  present; `p_lower` and `p_upper` bound it.
- **StepM survivors**: Trials that remain significant at familywise error rate
  `alpha` (default 0.05) under Romano-Wolf stepwise multiple testing.
- **Look-ahead & null calibration**: Passing statistical tests does not catch
  look-ahead leakage. Run `lookahead.check_truncation`,
  `check_future_perturbation`, and `check_warmup` on your signal code, and use
  `nulls.false_positive_rate` to verify that your end-to-end discovery pipeline
  hits its nominal false-positive rate on synthetic no-skill data.

## References

- Aronson, D. R. (2006). *Evidence-Based Technical Analysis: Applying the
  Scientific Method and Statistical Inference to Trading Signals*. John Wiley
  & Sons.
- Bailey, D. H. and Lopez de Prado, M. (2012). *The Sharpe ratio efficient
  frontier*. Journal of Risk 15(2), 3–44.
- Bailey, D. H. and Lopez de Prado, M. (2014). *The deflated Sharpe ratio:
  correcting for selection bias, backtest overfitting and non-normality*.
  Journal of Portfolio Management 40(5), 94–107.
- Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
  *The probability of backtest overfitting*. Journal of Computational Finance
  20(4), 39–69.
- Bollerslev, T. (1986, 1987). *Generalized autoregressive conditional
  heteroskedasticity*, Journal of Econometrics 31(3), 307–327; *A conditionally
  heteroskedastic time series model for speculative prices and rates of
  return*, Review of Economics and Statistics 69(3), 542–547.
- Clopper, C. J. and Pearson, E. S. (1934). *The use of confidence or fiducial
  limits illustrated in the case of the binomial*. Biometrika 26(4), 404–413.
- Hansen, P. R. (2005). *A test for superior predictive ability*. Journal of
  Business and Economic Statistics 23(4), 365–380.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*,
  Chapters 7 and 12. Wiley.
- Masters, T. (2020). *Permutation and Randomization Tests for Trading System
  Development: Algorithms in C++*. Independently Published.
- Mertens, E. (2002). *Comments on variance of the IID estimator in Lo (2002)*.
  Working paper.
- Patton, A., Politis, D. N. and White, H. (2009). *Correction to "Automatic
  block-length selection for the dependent bootstrap" by D. Politis and
  H. White*. Econometric Reviews 28(4), 372–375.
- Politis, D. N. and Romano, J. P. (1994). *The stationary bootstrap*. Journal
  of the American Statistical Association 89(428), 1303–1313.
- Politis, D. N. and White, H. (2004). *Automatic block-length selection for
  the dependent bootstrap*. Econometric Reviews 23(1), 53–70.
- Romano, J. P. and Wolf, M. (2005). *Stepwise multiple testing as formalized
  data snooping*. Econometrica 73(4), 1237–1282.
- White, H. (2000). *A reality check for data snooping*. Econometrica 68(5),
  1097–1126.

## AI-assistance note

Parts of this library were written with the help of AI assistants (Anthropic
Claude, OpenAI Codex and Google Gemini wrote code; Gemini also reviewed the
formulas) and
reviewed by the maintainer; every formula is tested against published values or
an independent implementation. OpenAI ChatGPT assisted with the
Benjamini-Hochberg implementation, documentation, and tests.

## Related tools

Companion projects for reproducible research and review:

- [vintagelog](https://github.com/javadzareei/vintagelog): point-in-time store for external data, so a
  backtest never sees a value before it was published.
- [rawseal](https://github.com/javadzareei/rawseal): crash-safe archive for raw event streams such as
  market data.
- [reprojob](https://github.com/javadzareei/reprojob): runs declarative jobs and records the inputs,
  outputs, and environment needed to reproduce them.
- [review-ledger](https://github.com/javadzareei/review-ledger): records independent reviews and
  summarizes disagreements.
- [coordledger](https://github.com/javadzareei/coordledger): coordinates work on a shared machine
  with a Git-backed checklist.
- [drive2git](https://github.com/javadzareei/drive2git): archives Google AI Studio chats from Drive
  into a Git branch.

## Contributing

New here? Ways to help:

- **Try the demo:** [Report what worked or where you got stuck](https://github.com/javadzareei/overfit-audit/issues/10). No pull request needed.
- [Good first issues nobody has opened a pull request for yet](https://github.com/javadzareei/overfit-audit/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22good%20first%20issue%22%20-linked%3Apr).
  Each one names the code to change and how to check the result.
- [Help wanted](https://github.com/javadzareei/overfit-audit/issues?q=is%3Aissue%20is%3Aopen%20label%3A%22help%20wanted%22%20-linked%3Apr): larger tasks. Please comment with your plan before
  you start.

Comment on the issue before you start so two people don't work on the same change. Read
[CONTRIBUTING.md](https://github.com/javadzareei/overfit-audit/blob/main/CONTRIBUTING.md) for setup
and checks, and report security problems as described in
[SECURITY.md](https://github.com/javadzareei/overfit-audit/blob/main/SECURITY.md). Every merged pull request is credited to its author in the GitHub release notes.

## License

MIT. See [LICENSE](https://github.com/javadzareei/overfit-audit/blob/main/LICENSE).
