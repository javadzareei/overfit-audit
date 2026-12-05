# Probability of backtest overfitting

`cscv(returns, n_blocks=16, metric="sharpe")` estimates how often the trial
selected in sample ranks at or below the median out of sample. The return
matrix has periods in rows, ordered oldest first, and trials in columns.
A one-dimensional array or Series represents one trial. The result preserves
DataFrame column labels in `trial_names`.

## Splits and scores

With `T` periods and an even number of blocks `S = n_blocks`, the function
drops the oldest `T mod S` rows, then divides the remainder into `S` equal
contiguous blocks. Choose at least four blocks and supply at least one row
per block. Each of the `C(S, S/2)` combinations assigns half the blocks to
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
- A single trial is always at the rank midpoint, so the formula gives
  `pbo = 1`. Compare more than one trial to interpret PBO.
- More blocks increase the number of splits quickly and make each block
  shorter. A constant trial within any half-sample makes its Sharpe ratio
  undefined and raises a validation error.

## Reference

Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
“The probability of backtest overfitting.” *Journal of Computational Finance*,
20(4), 39–69.
