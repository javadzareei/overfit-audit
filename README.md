# overfit-audit

Statistical checks for backtest overfitting, for anyone who searches over
trading strategies or parameters and wants to know whether the winner is real.

> Status: alpha (`0.1.0`). Runtime dependencies: `numpy`, `scipy`,
> and `pandas` only.

## What it answers

When you evaluate dozens or hundreds of strategy variants and keep the best
one, standard backtest metrics overstate true skill. `overfit-audit` estimates
how much of an observed backtest result is selection luck and checks for
common validation bugs:

| Module | Question | Methods | Docs |
| --- | --- | --- | --- |
| `sharpe` | Is the Sharpe ratio above zero, or above what the best of *N* no-skill trials would show? | Probabilistic Sharpe ratio (PSR), deflated Sharpe ratio (DSR), minimum track record length (MinTRL) | [docs/sharpe.md](docs/sharpe.md) |
| `trials` | How many effectively independent trials are in the search? | Per-period trial Sharpes, eigenvalue participation ratio, correlation clustering | [docs/trials.md](docs/trials.md) |
| `pbo` | How often does the in-sample winner underperform out of sample? | Combinatorially symmetric cross-validation (CSCV), PBO, rank logits, degradation fit | [docs/pbo.md](docs/pbo.md) |
| `bootstrap` | Does any trial beat a benchmark after accounting for data snooping and serial correlation? | Politis-White optimal block length, White's Reality Check, Hansen's SPA, Romano-Wolf StepM | [docs/bootstrap.md](docs/bootstrap.md) |
| `splits` | How do I split time series without label leakage? | Rolling/anchored purged `WalkForward`, `CombinatorialPurgedKFold` with embargo and backtest paths | [docs/splits.md](docs/splits.md) |
| `lookahead` | Does a signal function peek into the future or depend on history length? | Truncation check, future perturbation check, warm-up sensitivity check | [docs/lookahead.md](docs/lookahead.md) |
| `nulls` | How often does my whole research pipeline claim a discovery on no-skill data? | GBM, Student-t GARCH(1,1), demeaned stationary block bootstrap, Clopper-Pearson false-positive rate | [docs/nulls.md](docs/nulls.md) |
| `report` | Can I run the core multiple-testing checks together in one call? | `audit()` and `AuditReport` (`to_markdown()`, `to_dict()`) | [docs/report.md](docs/report.md) |
| `adapters.freqtrade` | *(Experimental)* How do I audit Freqtrade backtests and hyperopt runs? | `load_backtest`, `daily_returns`, `load_hyperopt` (reads output files only; no Freqtrade dependency) | [docs/freqtrade.md](docs/freqtrade.md) |

## Install

Python 3.10 or newer is required.

```bash
pip install overfit-audit   # runtime dependencies only (numpy, scipy, pandas)
```

For development, from a clone of this repository:

```bash
pip install -e ".[dev]"     # adds pytest, arch (reference tests only), ruff, mypy
```

## Quick start

Generate synthetic zero-drift daily prices with `nulls.gbm`, search 200
moving-average crossover variants without look-ahead, and audit the full
return matrix with `audit(...)`:

```python
import numpy as np
import pandas as pd
from overfit_audit import audit, nulls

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

report = audit(pd.DataFrame(trials), n_boot=2000, pbo_blocks=16, seed=0)
print(report.to_markdown())
```

See [examples/quickstart.py](examples/quickstart.py) for the complete runnable
script (runs in a few seconds).

Conventions used across all modules:

- **Input shape**: `T x N` matrix with rows in chronological order (oldest
  first) and columns as trials.
- **Units**: Sharpe ratios are **per period**, never annualised silently. Use
  `sharpe.annualise` / `sharpe.deannualise` to convert.
- **Kurtosis**: **Pearson** kurtosis (normal = 3), not excess kurtosis.
- **Validation**: NaN, infinite values, constant series, and too-short inputs
  raise `ValueError` instead of being silently dropped or filled.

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
  participation ratio of the trial correlation matrix. Because the sample
  participation ratio is biased downward unless `N << T`, effective-`N` DSR is
  optimistic when `N` is not much smaller than `T`; use raw `n_trials` as the
  primary figure.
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
an independent implementation.

## License

MIT. See [LICENSE](LICENSE).
