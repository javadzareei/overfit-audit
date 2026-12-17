# Probability of backtest overfitting

`cscv(returns, n_blocks=16, metric="sharpe")` estimates how often the trial
selected in sample ranks at or below the median out of sample. The return
matrix has periods in rows, ordered oldest first, and trials in columns.
Supply at least two trial columns. The result preserves DataFrame column
labels in `trial_names`.

## Splits and scores

With `T` periods and an even number of blocks `S = n_blocks`, the function
drops the oldest `T mod S` rows, then divides the remainder into `S` equal
contiguous blocks. Choose at least four blocks and at most 16
(`overfit_audit.pbo.MAX_CSCV_BLOCKS`), and supply at least one row per block.
The cap exists because every split is evaluated and stored: 16 blocks give
12870 splits, 30 blocks would give about 155 million. A larger `n_blocks`
raises `ValueError` before anything is allocated. Each of the `C(S, S/2)` combinations assigns half the blocks to
the in-sample set and uses the remaining blocks out of sample.

The default metric is the per-period Sharpe ratio, `mean(r) / sd(r)`, with
sample standard deviation (`ddof=1`). A custom metric takes a NumPy matrix of
the half-sample rows in chronological order and returns one finite, real
score per trial. Higher scores indicate better performance.

Each split selects the trial with the highest in-sample score. In-sample ties
go to the lowest column position. With `N` trials and out-of-sample rank
`rank` of the selected trial, where 1 is worst and tied scores receive their
average rank, the split contributes

```text
w = rank / (N + 1)
logit = ln(w / (1 - w))
PBO = number of splits with logit <= 0 / number of splits
```

With an odd `N` the selected trial can rank exactly at the median, where
`logit = 0`; such a split counts as overfit. The paper does not settle this
boundary and some implementations count only ranks strictly below the median,
which gives a lower PBO when `N` is odd and small. Scores are computed on the
joined half-sample rows, not averaged over blocks, as in Algorithm 2.3 of the
paper; for the Sharpe ratio the two are not the same.

The result includes the logits, number of blocks and splits, and number of
trimmed rows. `is_best` gives the zero-based winning columns, while `is_perf`
and `oos_perf` give their scores in each split. All split-level arrays use
lexicographic order of the in-sample block choices.

The degradation fit regresses `oos_perf` on `is_perf` with an intercept.
The slope is `sum((x - mean(x)) * (y - mean(y))) / sum((x - mean(x))^2)` and
the intercept is `mean(y) - slope * mean(x)`. When all in-sample scores are
equal the fit uses slope zero and intercept equal to the mean out-of-sample
score. `prob_oos_loss` is the fraction of selected trials with a strictly
negative out-of-sample score.

## Interpretation

- Include the trials that took part in selection. Changing the candidate set
  changes both the selected winners and their relative ranks.
- PBO measures relative performance. Use the out-of-sample scores or
  `prob_oos_loss` to examine absolute performance. For a custom metric,
  the loss probability is meaningful when zero separates loss from gain.
- A single trial is always at the rank midpoint. Since there is no selection
  to evaluate, `cscv` raises `ValueError` for a single column or 1-D input.
- More blocks increase the number of splits quickly and make each block
  shorter. A constant trial within any half-sample makes its Sharpe ratio
  undefined and raises a validation error.

## Plot the rank logits

From the repository root, after installing `overfit-audit`, install
Matplotlib for this example and run:

```bash
python -m pip install matplotlib
python examples/plots.py --output pbo-logits.png
```

The script uses the seeded synthetic returns from the quickstart. It writes
one PNG without opening a window. The dashed line marks logit zero, where
the selected trial ranks at the out-of-sample median. The title shows the
PBO returned by `cscv` and its split count, computed from the individual
logits rather than the histogram bins. For example, with logits
`[-1, 0, 1]`, two of the three count toward PBO, including the exact zero.

## Reference

Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
“The probability of backtest overfitting.” *Journal of Computational Finance*,
20(4), 39–69.
