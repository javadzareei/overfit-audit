# Time-series splits

`WalkForward` and `CombinatorialPurgedKFold` take observations in chronological
order. Both expose `split(X, y=None, groups=None)` and yield sorted arrays of
zero-based row positions. Use `.iloc` with pandas objects. `y` and `groups`
are accepted for splitter protocol compatibility. The splitters define their
windows and groups from the number of rows in `X`.

## Walk-forward splits

`WalkForward(train_size, test_size, step=None, anchored=False, purge=0)`
places each test window after its training window. All sizes are in rows.
`step` is the distance between successive test starts and defaults to
`test_size`. `anchored=True` keeps the training start at row zero. Rolling
training windows advance with the test window and have a fixed nominal size
of `train_size` before purging.

For split number $j$ starting at zero, the test start is
$t_j = \mathrm{train\_size} + j\,\mathrm{step}$. The test window contains
positions in $[t_j, t_j + \mathrm{test\_size})$. Training begins at zero
for anchored windows or at $j\,\mathrm{step}$ for rolling windows, and
ends before $t_j - \mathrm{purge}$. Purging can leave a window with no
training rows. Only complete test windows are yielded.

For $T$ observations, `get_n_splits(X)` returns
$\max(0, 1 + \lfloor(T - \mathrm{train\_size} - \mathrm{test\_size}) / \mathrm{step}\rfloor)$.
A step shorter than the test size makes adjacent test windows overlap. A
longer step leaves some rows untested.

```python
import numpy as np

from overfit_audit.splits import WalkForward

data = np.arange(36)
cv = WalkForward(train_size=12, test_size=6, purge=2)
train_idx, test_idx = next(cv.split(data))
# The first model trains on rows 0 through 9 and tests on rows 12 through 17.
```

## Combinatorial purged splits

`CombinatorialPurgedKFold(n_groups=6, n_test_groups=2, purge=0, embargo=0)`
divides $T$ rows into $N$ chronological groups of as equal a size as possible.
The first $T \bmod N$ groups receive one extra row. Each split tests one of
the $\binom{N}{k}$ combinations of $k$ test groups. `get_n_splits()` returns
this count without requiring `X`.

For a test group with row bounds $[a,b)$, the splitter excludes the rows in
$[a - \mathrm{purge}, b + \mathrm{embargo})$ from training, clipped to the
available positions. `purge` specifies the rows before each test group and
`embargo` specifies the rows after it. Exclusions from multiple test groups
are combined. Large gaps can leave a split with no training rows.

Each group appears in $\phi = \binom{N-1}{k-1} = (k/N)\binom{N}{k}$ splits.
`paths(T)` assigns the $j$th such occurrence of every group to path $j$, in
split order. Each path lists `(split_index, test_idx)` pairs in chronological
group order and covers each row once. `split_index` is the zero-based index of
the split whose fitted model supplies the out-of-sample values for `test_idx`.

The gaps are measured in rows. Choose `purge` large enough to cover the
overlap between training labels and the start of the test period. Choose
`embargo` according to how long information from the test period can affect
later observations. CPCV can train on both sides of a test group. Use
walk-forward splits to simulate training strictly on the available past.

## Reference

Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
Wiley. Chapter 7 covers purging and embargo. Chapter 12 covers backtesting
through cross-validation and CPCV.
