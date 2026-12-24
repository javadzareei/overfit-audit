# Conventions

This page records the conventions `overfit-audit` uses for each statistic,
with formulas, references and small reproducible examples. The full PBO
algorithm and result fields are described in [pbo.md](pbo.md).

## Probability of backtest overfitting (PBO) boundary

For each CSCV split, `overfit-audit` selects the trial with the highest
in-sample score, breaking ties by lowest column position. With `N` trials and
out-of-sample rank `rank` of the selected trial, where 1 is worst and tied
scores receive their average rank,

```text
w = rank / (N + 1)
logit = ln(w / (1 - w))
PBO = number of splits with logit <= 0 / number of splits
```

The boundary `logit = 0` occurs when the selected trial's average out-of-sample
rank equals the midpoint `(N + 1) / 2`. With two trials, any out-of-sample tie
spans ranks 1 and 2, so the average rank is `1.5`, `w = 1.5 / 3 = 0.5` and
`logit = ln(0.5 / 0.5) = 0`. `overfit-audit` counts this split as overfit
because it tests `logit <= 0`. Some implementations count only `logit < 0`,
which excludes the boundary and gives a lower PBO when a selected trial ranks
at the midpoint. The 2017 paper does not settle this boundary; the choice here
is explicit. For odd `N`, the midpoint is an integer rank and the same boundary
applies without a tie. To apply the strict convention by hand, count only
negative logits with `logits < 0` instead of `logits <= 0`.

Implementation: `cscv()` in
[src/overfit_audit/pbo.py](https://github.com/javadzareei/overfit-audit/blob/main/src/overfit_audit/pbo.py) computes the
average-rank `rank` and the `logits`; the `pbo=` line in its return applies
`logits <= 0`. The tie behaviour is pinned by
`test_cscv_oos_ties_use_average_rank` and `test_cscv_all_metric_scores_tied`
in [tests/test_pbo.py](https://github.com/javadzareei/overfit-audit/blob/main/tests/test_pbo.py).

### Reproducible example

From the repository root, after installing the package with
`pip install -e ".[dev]"`, run:

```python
import numpy as np
import pandas as pd
from overfit_audit.pbo import cscv

returns = pd.DataFrame(
    {"trial_a": [4.0, 2.0, 1.0, 0.0], "trial_b": [4.0, 2.0, 0.0, 1.0]}
)

def mean_score(sample: np.ndarray) -> np.ndarray:
    return sample.mean(axis=0)

result = cscv(returns, n_blocks=4, metric=mean_score)
print("logits:", result.logits)
print("PBO (logit <= 0):", result.pbo)
print("PBO (logit < 0):", float(np.mean(result.logits < 0)))
```

Expected output:

```text
logits: [ 0.         -0.69314718 -0.69314718 -0.69314718 -0.69314718  0.        ]
PBO (logit <= 0): 1.0
PBO (logit < 0): 0.6666666666666666
```

With four blocks, there are six splits. In the two splits whose in-sample half
is blocks 1 and 2 or blocks 3 and 4 (1-based), the in-sample scores tie, so
`trial_a` wins as the leftmost column. The out-of-sample scores also tie, so
the selected trial gets average rank `1.5`, `logit = 0`, and both splits count
under `logit <= 0`. In the other four splits the selected trial ranks worst out
of sample, giving `logit = ln(1 / 2) = -0.69314718`. Counting `<= 0` gives
`6 / 6 = 1.0`; counting only `< 0` gives `4 / 6 = 0.6666666666666666`.

## Reference

Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
“The probability of backtest overfitting.” *Journal of Computational Finance*,
20(4), 39–69.
