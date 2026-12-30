# Freqtrade adapter (experimental)

`overfit_audit.adapters.freqtrade` reads Freqtrade's documented backtest and
hyperopt output files so you can pass their realised daily returns and search
sizes directly into `overfit_audit`.

> **Experimental & license note:** Freqtrade (GPL-3.0) is not a dependency of
> `overfit-audit` and no Freqtrade code is copied. This module reads only
> Freqtrade's documented JSON / ZIP / `.fthypt` export files.

## Format compatibility

The loaders follow the output schemas of Freqtrade's released tag `2026.11`.
Two of the fixtures in `tests/fixtures/freqtrade/` (the backtest export and the
hyperopt results) were produced by running the released `2026.11` itself; the
older `2026-01-15` fixtures were written by hand, as the folder's README
records. See the README for the commands and the totals.

Compared against the released tag `2026.11` (by reading its source): a released
`2026.11` stamps the same `fthypt_fileversion: 2` on every epoch line and writes
two more keys that `load_hyperopt` does not read (`params_not_optimized`,
`results_explanation`), so files from the release load identically. The
per-fixture provenance and the full key comparison live in
`tests/fixtures/freqtrade/README.md` in the repository.

## Functions

### `load_backtest(path) -> dict[str, pandas.DataFrame]`

Reads a Freqtrade backtest export and returns a mapping from strategy name to a
DataFrame of trades with `open_date` and `close_date` parsed as UTC timestamps.

Accepted paths:

- a backtest `.zip` archive (looks for `<stem>.json`, falling back to a unique
  result JSON inside the archive),
- a raw backtest `.json` file,
- a `.last_result.json` pointer file (resolves `latest_backtest` relative to
  its directory), or
- a directory containing `.last_result.json`.

A pointer's `latest_backtest` must name a file in the pointer's own directory,
as Freqtrade writes it. Absolute paths, `..` and symlinks that lead out of that
directory raise `ValueError`; pass such a file to `load_backtest` directly.
Export files, and each JSON member inside a `.zip`, are read only up to
`freqtrade.MAX_EXPORT_BYTES` (1 GiB) unpacked; larger ones raise `ValueError`
before being read into memory. `load_hyperopt` applies the same limit to the
`.fthypt` file.

`load_hyperopt` warns once if a file carries a `fthypt_fileversion` other
than 2, the version it is written for, and reads the file anyway.

### `daily_returns(trades, starting_balance, tz="UTC") -> pandas.Series`

Converts a strategy's trade table into a contiguous series of daily realised
simple returns. For each calendar day $d$ in timezone `tz` from the first close
date to the last close date:

$$
\mathrm{PnL}_d = \sum_{i \in \mathrm{closed}(d)} \mathrm{profit\_abs}_i,
\qquad
E_{d-1} = B_0 + \sum_{k < d} \mathrm{PnL}_k,
\qquad
r_d = \frac{\mathrm{PnL}_d}{E_{d-1}},
$$

where $B_0$ is `starting_balance`. Days without closed trades have
$\mathrm{PnL}_d = 0$ and $r_d = 0$. Rows with `is_open == True` (when that
column is present) are excluded as unrealised. If start-of-day equity ever
reaches zero or below, `ValueError` is raised.

### `load_hyperopt(path) -> pandas.DataFrame`

Reads a `.fthypt` JSON-lines file (version 2 format) and returns one row per
epoch containing:

- `epoch` (`current_epoch`) and `loss`,
- boolean flags when present (`is_best`, `is_initial_point`, `is_random`),
- flattened parameter columns prefixed with `param.` (from `params_details`
  when present, otherwise `params_dict`), and
- scalar summary metrics present under `results_metrics` (such as
  `total_trades`, `profit_total`, `profit_total_abs`, `sharpe`, `sortino`,
  `calmar`, `profit_factor`, `max_drawdown_account`, `wins`, `losses`).

## Run the offline demo

From a checkout of this repository, install the package and run:

```bash
python -m pip install -e .
python examples/freqtrade_hyperopt.py
```

The second command runs offline, without Freqtrade, an exchange account, or
credentials. It reads two small synthetic files in `examples/data/`. The
`.fthypt` file supplies the four epochs; the backtest JSON supplies the trades
that are turned into a 96-day UTC return matrix. Each backtest is labelled
`epoch_1` through `epoch_4` to make the mapping explicit. For real exports,
track that mapping yourself; the Hyperopt summaries don't contain daily returns.

Excerpt from the sample output:

| Check | Value | Details |
| --- | --- | --- |
| Selected trial | epoch_4 | T = 96, observed N = 4, total n_trials = 4 |
| DSR (n_trials=4) | 0.7317 | Primary; SR_0 = 0.0837 |
| PBO (CSCV) | 0.2500 | 6 blocks, 20 splits, prob. OOS loss = 0.0000 |

All fixture backtests share January 1–April 5, 2024 and start at 1,000 units.
Days with no closed trade have zero realised return. When adapting this for
your own exports, verify the actual test windows and each starting balance;
don't fill missing coverage with zeros. This synthetic dataset demonstrates the
workflow, not statistical significance or whether a strategy is profitable.

## Example workflow

Set the dates below to a verified common backtest window and check each
starting balance before aligning the returns. The series returned by
`daily_returns` already includes zero returns for days without closed trades
between its first and last close. Reindexing adds zeros at the window edges
only because these dates are known to be covered by every export. If coverage
is uncertain, verify or re-export it instead of assuming zero returns.

```python
import pandas as pd
from overfit_audit import audit
from overfit_audit.adapters import freqtrade

trades_by_strategy = freqtrade.load_backtest("user_data/backtest_results/.last_result.json")
# Example dates only: use the shared UTC dates confirmed in your export metadata.
calendar = pd.date_range("2024-01-01", "2024-04-05", freq="D", name="date")
columns = {}
for name, trades in trades_by_strategy.items():
    returns = freqtrade.daily_returns(trades, starting_balance=1000.0)
    if not returns.index.isin(calendar).all():
        raise ValueError(f"{name} has trade closes outside the verified window")
    columns[name] = returns.reindex(calendar, fill_value=0.0)
daily = pd.DataFrame(columns, index=calendar)

epochs = freqtrade.load_hyperopt("user_data/hyperopt_results/strategy_Example.fthypt")
n_trials = max(len(epochs), daily.shape[1])
# With fewer returns than epochs, pass sr_variance from the per-period
# Sharpe ratios of the whole search. Otherwise audit refuses to report DSR.
report = audit(daily, n_trials=n_trials, seed=0)
print(report.to_markdown())
```

## Pitfalls

- **Realised vs. mark-to-market returns**: `daily_returns` aggregates realised
  `profit_abs` on close dates, not intratrade floating equity. Multi-day trades
  produce zero realised return on intermediate days and a single jump on the
  close day, which increases kurtosis and alters autocorrelation compared with
  mark-to-market daily equity curves.
- **Timezone day boundaries**: a trade closing near UTC midnight can fall on
  different calendar days depending on `tz`. Use one consistent `tz` across all
  strategies being compared.
- **Hyperopt `.fthypt` files do not store daily return matrices**: use
  `load_hyperopt` to inspect the parameter search and obtain the true total
  trial count `n_trials` (including failed or discarded epochs), and re-export
  backtests when you need per-period return columns for CSCV, SPA, or StepM.
- **Aligning multiple strategies**: different strategies may have different
  first or last close dates; align their daily series on a common calendar
  before calling `audit(...)` (zero-fill only confirmed coverage without closed trades).

## References

- Freqtrade documentation: Backtesting and Hyperopt result formats
  (<https://www.freqtrade.io/en/stable/backtesting/>,
  <https://www.freqtrade.io/en/stable/hyperopt/>).
