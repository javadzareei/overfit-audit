# Lookahead and warm-up checks

A signal function `fn(data)` takes a pandas DataFrame ordered from oldest to
newest and returns a Series or DataFrame with the same index. The output at
row `i` represents the information available after that row. A DataFrame
signal returns the same columns in the same order on each run.

## Truncation

`check_truncation(fn, data, cuts=None, n_cuts=40, seed=0, rtol=1e-9, atol=1e-12)`
computes the full signal `F = fn(data)`. For each cut `c`, it compares
`F.iloc[:c]` with `fn(data.iloc[:c])`. For example, `close.shift(-1)` produces
a missing value at row `c - 1` on the shortened run, where the full run has
access to row `c`.

## Future perturbation

`check_future_perturbation(fn, data, cuts=None, n_cuts=20, seed=0, rtol=1e-9, atol=1e-12)`
compares the full signal before each cut with a run on the same historical
prefix and an altered suffix. It permutes rows `c:` together and places them
on the original suffix index. It multiplies each numeric value in the suffix
by an independent uniform factor in `[0.5, 1.5]`. Boolean and other nonnumeric
columns are permuted with the rows. Scaling integer columns can affect their
dtypes. The check stores integers outside float64's exact integer range
alongside scaled values in object columns to preserve the historical values.
Dtype-sensitive signal functions can detect either change.

Both checks accept explicit integer cuts in `[1, len(data) - 1]`. If `cuts` is
omitted, they sample up to `n_cuts` distinct positions using `seed`. Supply an
integer seed for reproducibility or a NumPy generator to share its random
stream.

## Warm-up

`check_warmup(fn, data, starts, last=1, rtol=1e-6, atol=1e-12)` compares the
final `last` rows of `fn(data.iloc[s:])` with the same rows of the full run
for each start position `s` in `starts`. Each start must leave at least `last`
rows available. A recursive signal such as an exponential moving average
initialized on its first available row can require substantial history.
For smoothing weight `alpha`, a difference in the initial EMA state
decays by a factor of `(1 - alpha)^m` after `m` further observations.

## Reading the report

For finite numeric values, a comparison passes when
`abs(other - full) <= atol + rtol * abs(full)`. Two missing values match.
Other signal values are compared for equality.

`LookaheadReport.ok` is true when all checked signal values match.
`n_compared` counts individual signal values across all checked positions
and columns, including missing values. `failures` preserves the first 100
mismatches with their check, cut or start, row label, column, and both values.
Call `raise_if_failed()` to raise an assertion with the first mismatch, or
`to_dict()` to serialize the report with JSON-safe labels and values.

```python
import pandas as pd

from overfit_audit.lookahead import check_truncation

data = pd.DataFrame({"close": [8.0, 9.0, 8.5, 10.0, 9.5]})


def signal(frame):
    return frame["close"].rolling(3).mean()


check_truncation(signal, data).raise_if_failed()
```

Use a deterministic signal function and include all of its fitting and
normalization in the callable. Any preprocessing done before calling the
auditor escapes the comparison. The checks cover the supplied data and
sampled cuts or starts. Warm-up differences can occur in a causal signal and
indicate how much history it needs for stable outputs.

## References

- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*,
  chapter 7. Wiley.
- Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in
  machine-learning-based science. *Patterns* 4(9), 100804.
- Hunter, J. S. (1986). The exponentially weighted moving average. *Journal of
  Quality Technology* 18(4), 203–210.
