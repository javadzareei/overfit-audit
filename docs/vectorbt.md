# vectorbt adapter (experimental)

> New since 0.6.0 and not in a release yet. Until then install it from GitHub:
> `pip install "git+https://github.com/javadzareei/overfit-audit"`

`overfit_audit.adapters.vectorbt` takes a vectorbt portfolio that holds a whole parameter search and gives you the
table that `audit()` reads. vectorbt is not a dependency of `overfit-audit` and is never imported by it.

Tested with vectorbt 1.2.3. vectorbt PRO is a separate product and was not tested.

## Audit a parameter grid

A price without any trend or pattern, 55 pairs of moving averages, and the question whether the best pair means
anything:

```python
import numpy as np
import pandas as pd
import vectorbt as vbt

from overfit_audit import audit, nulls
from overfit_audit.adapters import vectorbt as vbt_adapter

days = pd.date_range("2021-01-01", periods=1200, freq="D")
price = pd.Series(100 * np.cumprod(1 + nulls.gbm(1200, mu=0.0, sigma=0.01, seed=3)), index=days)

fast, slow = vbt.MA.run_combs(price, window=np.arange(5, 60, 5), r=2, short_names=["fast", "slow"])
portfolio = vbt.Portfolio.from_signals(
    price, fast.ma_crossed_above(slow), fast.ma_crossed_below(slow), freq="D"
)

table = vbt_adapter.returns_table(portfolio)
print(audit(table).explain(periods_per_year=365))
```

It starts like this:

```text
RESULT: this could be luck.
The best of 55 strategies without any skill would be expected to reach a Sharpe ratio of
about 0.0334 per row (0.64 a year). 'fast_window=40|slow_window=55' reached 0.0431 per
row (0.82 a year): above it, but not by enough for 1200 rows of data.

Check                                                Result      Usual bar     Met?
Better than the best of 55 lucky ones? (DSR)         0.63        0.95 or more  no
Winner ends in the lower half on other data (PBO)    60.2%       below 50%     no
Beats the benchmark after counting every try? (SPA)  p = 0.3040  below 0.05    no
Variants that pass on their own (StepM)              0 of 55
```

The same audit from the command line: `table.to_csv("trials.csv")`, then `overfit-audit audit trials.csv`
([guide](command-line.md)).

## `returns_table(portfolio, *, drop_flat=False) -> pandas.DataFrame`

- One row per bar, one column per parameter combination. The numbers are vectorbt's own `portfolio.returns()`.
- The names come from the column levels, for example `fast_window=30|slow_window=35`. Use such a name for
  `audit(table, selected=...)` when you picked another combination than the one with the highest Sharpe ratio.
- Combinations that never traded have no Sharpe ratio, so they are refused by name. `drop_flat=True` leaves them
  out with a warning.
- Gaps in the returns and repeated names are refused.

## What to watch

- **Pass the whole search.** The audit counts the columns. If you narrowed the grid before this run, count the
  combinations you threw away with `n_trials` and `sr_variance` ([details](report.md)).
- **Several assets are several columns.** With two assets and 55 pairs the table has 110 columns, and the audit asks
  about the best pair on its best asset. If you trade the assets together, simulate one portfolio per pair with
  `group_by` and `cash_sharing=True`; then every pair is one column.
- **Rows are bars.** With minute bars the table gets long and the Sharpe ratio is per minute. To audit days instead:
  `(1 + table).groupby(table.index.normalize()).prod() - 1`.
