# overfit-audit

**You tried 200 strategies and kept the best one. How much of its Sharpe ratio is luck?**

`overfit-audit` answers that with the standard statistics from the backtest-overfitting literature:
the deflated Sharpe ratio, the probability of backtest overfitting, White's Reality Check, Hansen's SPA
and Romano-Wolf StepM, plus checks for look-ahead leaks and purged walk-forward splits. It needs only
numpy, scipy and pandas.

```bash
pip install overfit-audit
```

These pages describe every module, with its formulas, references and examples. The
[README on GitHub](https://github.com/javadzareei/overfit-audit#readme) has the 30-second example and the
quick start.

## Start here

- [Audit a CSV file from the command line](command-line.md): from installing the package to an answer about
  your own backtest, without writing Python.
- [Audit a CSV file in the browser](https://javadzareei.github.io/overfit-audit/try/): the same answer without
  installing anything. The file stays on your computer.
- [Whole-search overfitting audit](report.md): `audit()` runs the main checks in one call, in a notebook or in CI.
- [Conventions](conventions.md): the conventions behind each statistic, with small reproducible examples.

## Statistics

| Page | Question |
| --- | --- |
| [Sharpe ratio tests](sharpe.md) | Is the Sharpe ratio above zero, or above what the best of *N* no-skill trials would show? Do two strategies differ? |
| [Number of trials](trials.md) | How many effectively independent trials are in the search? |
| [Probability of backtest overfitting](pbo.md) | How often does the in-sample winner underperform out of sample? |
| [Bootstrap tests](bootstrap.md) | Does any trial beat a benchmark after accounting for data snooping and serial correlation? |
| [Trading costs](costs.md) | How much may trading cost before nothing is left? |
| [Null models](nulls.md) | How often does the whole research pipeline claim a discovery on no-skill data? |
| [Profit concentration](concentration.md) | How much of the profit rests on the few best periods? |
| [How often luck passes](false-alarms.md) | How often do the checks call a search without skill a discovery, for short and long histories? |

## Data and leakage

- [Purged splits](splits.md): split time series without label leakage, also as `cv` in scikit-learn.
- [Look-ahead checks](lookahead.md): does a signal function peek into the future, and does the edge survive
  a trade one bar late?

## Adapters

Turn the results of a backtesting framework into the table of per-period returns that the checks read.

- [backtesting.py](backtesting_py.md)
- [vectorbt](vectorbt.md)
- [Freqtrade](freqtrade.md)
- [Equity curves from any tool](equity.md)

## Help and source

The source, issues and the changelog are on [GitHub](https://github.com/javadzareei/overfit-audit), and
releases are on [PyPI](https://pypi.org/project/overfit-audit/). Questions and corrections are welcome as
[issues](https://github.com/javadzareei/overfit-audit/issues). Every page here has an edit link to its
Markdown file in `docs/`.
