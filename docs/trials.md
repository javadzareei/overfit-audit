# Trial Sharpe ratios, effective trial counts, and p-value adjustment

Supply a matrix with periods in chronological order down the rows and trial
returns across the columns. A one-dimensional array or Series represents one
trial. Each trial needs at least two finite observations and some variation.

`trial_sharpes(returns)` calculates the per-period Sharpe ratio for each trial.

```math
\widehat{SR}_k = \frac{\bar r_k}{s_k},
\qquad
s_k = \sqrt{\frac{\sum_{t=1}^T (r_{tk} - \bar r_k)^2}{T-1}}.
```

The result is a pandas Series. A DataFrame supplies the index through its column
labels. Other inputs use generated names such as `trial_0`. Supply excess
returns if you want Sharpe ratios relative to a risk-free rate or benchmark.

## Effective number of trials

`effective_n(returns, method="eigen", threshold=0.5, signed=False)` estimates how many
independent trials are represented by the observed columns. It returns an
`EffectiveTrials` object with the effective count, observed count, method, and
cluster labels when applicable. Its `to_dict()` method produces a JSON-safe
dictionary. Both methods return 1 for a single trial.

With multiple trials and only two periods, every pair of varying columns
has correlation +1 or -1. Both methods issue a `UserWarning` and return
the computed count.

- With `method="eigen"`, compute the participation ratio of the eigenvalues
  $`\lambda_i`$ of the sample Pearson correlation matrix $`R`$.

  ```math
  N_{\mathrm{eff}} =
  \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2}
  = \frac{N^2}{\sum_{i,j} R_{ij}^2}.
  ```

  The result can be fractional. Identical trials yield 1.

  Sample correlations of independent series are not zero: $`R_{ij}^2`$ is
  about $`1/(T-1)`$ on average, which pulls the uncorrected count well below
  $`N`$ when $`N`$ is not much smaller than $`T`$. By default
  (`bias_correction=True`) each off-diagonal $`R_{ij}^2`$ is replaced by its
  adjusted R-squared $`((T-1)R_{ij}^2 - 1)/(T-2)`$, and the denominator is
  floored at $`N`$, so the count never exceeds $`N`$. Pass
  `bias_correction=False` for the plain participation ratio above.

- With `method="clusters"`, group trials by complete linkage using
  $`d_{ij} = \sqrt{(1-R_{ij})/2}`$. Cut the hierarchy at
  $`\sqrt{(1-\mathrm{threshold})/2}`$ so that every pair in each cluster has
  correlation at least `threshold`, which can range from -1 to 1. The
  effective count is the number of clusters. The one-based labels correspond to
  input column order and have no ranking meaning.

Without the correction, the participation ratio of a sample correlation
matrix is biased low unless the number of trials $`N`$ is much smaller than the
number of periods $`T`$. For independent trials it is about $`0.5N`$ at
$`T = N = 250`$ and $`0.2N`$ at $`T = 250`$, $`N = 1000`$; with the correction
both are within a few percent of $`N`$. The correction removes the average
bias, not the noise, and short histories still give noisy counts. A smaller
trial count makes the deflated Sharpe ratio (DSR) more optimistic, so use the
raw trial count by default for deflation and treat `effective_n` as a
secondary diagnostic.

Short histories can produce noisy correlations and make the estimates sensitive
to the sample and, for clusters, to the chosen threshold. Record every trial in
the total search size, including variants whose returns were discarded.

### A count belongs to its threshold

A cluster count says as much about the threshold as about the search. Sidechair, a
reader of ours, counted the clusters in a search of 90 moving-average pairs on noise
([their numbers](https://dev.to/sidechair/comment/41bn5)): when two pairs count as one
if their positions match on 90 % of the bars, 20 noise series gave 4 to 6 clusters,
4.85 on average. At 80 % it was one cluster. So 4.85 is not the number of independent
trials in such a grid, and it should not be quoted without the 90 %.

That count compares positions, while `method="clusters"` compares the correlation of
returns, so the two give different numbers for the same search. The same caution holds
for both. The [bootstrap tests](bootstrap.md) need no count and no threshold, because
they resample all trials together.

### Long and short versions of the same rule

The eigen method counts strong negative correlation as dependence because
correlations are squared: a rule and its mirror image are one trial. For the
deflated Sharpe ratio that is too few. The best of a rule and its mirror image is
positive whenever either of them is, so the short version is a second chance.
With `signed=True` only positive correlation makes trials redundant: the sum in
the denominator leaves out every pair with $`R_{ij} \leq 0`$, unless that makes the
corrected sum larger, which only noise can do. The signed count is therefore never
below the default. The cluster method always uses signed correlations.

The table compares the two counts with the truth for a search of 10 trials
without skill. "Expected best" is the average best Sharpe ratio, in units of the
standard deviation of one trial's Sharpe ratio (400,000 draws); behind each count
is the value that the deflated Sharpe ratio would expect from it.

| Search of 10 trials | Expected best | Default | `signed=True` |
|---|---|---|---|
| 10 independent rules | 1.54 | 10 → 1.54 | 10 → 1.54 |
| 5 independent rules, long and short | 1.57 | 5 → 1.16 | 10 → 1.54 |
| 5 rules with correlation 0.5, long and short | 1.46 | 2.5 → 0.72 | 5 → 1.16 |
| 5 rules with correlation 0.9, long and short | 1.14 | 1.2 → 0.15 | 2.4 → 0.68 |
| 1 rule, long and short (2 trials) | 0.80 | 1 → 0 | 2 → 0.56 |

Use `signed=True` (new in 0.8.0) when the search holds long and short versions. Both counts
stay below the truth for related rules, so neither replaces the raw trial count.
The report of `audit()` uses the default for its secondary, effective-N line.

## Adjust a family of trial p-values

Use `benjamini_hochberg(p_values)` when you have already computed one valid
raw p-value per trial. Pass all p-values in the tested family, not just those
that passed an initial cutoff. The function takes a nonempty one-dimensional
vector of finite values in [0, 1]. It returns a NumPy array in the original
trial order.

For the sorted p-values $`p_{(1)} \leq \cdots \leq p_{(m)}`$, the adjusted
value at rank $`i`$ is:

```math
\widetilde p_{(i)} = \min\left(1, \min_{j\geq i} \frac{m}{j} p_{(j)}\right).
```

```python
from overfit_audit.trials import benjamini_hochberg

adjusted = benjamini_hochberg([0.50, 0.01, 0.04, 0.0, 0.04, 1.0])
print(adjusted)  # [0.6  0.03 0.06 0.   0.06 1.  ]
```

Comparing the adjusted p-values to a chosen threshold controls the false
discovery rate under independence or particular forms of positive dependence.
It does not control the family-wise error rate like [StepM](bootstrap.md)
and is not guaranteed under arbitrary dependence. It does not compute raw
p-values or change what `audit()` reports.

## References

- Bailey and Lopez de Prado (2012), *The Sharpe Ratio Efficient Frontier*,
  Journal of Risk 15(2), 3–44.
- Bailey and Lopez de Prado (2014), *The Deflated Sharpe Ratio: Correcting for
  Selection Bias, Backtest Overfitting, and Non-Normality*, Journal of
  Portfolio Management 40(5), 94–107.
- Bretherton et al. (1999), *The Effective Number of Spatial Degrees of Freedom
  of a Time-Varying Field*, Journal of Climate 12(7), 1990–2009.
- Mantegna (1999), *Hierarchical Structure in Financial Markets*, European
  Physical Journal B 11, 193–197.
- Benjamini and Hochberg (1995), [*Controlling the False Discovery Rate: A Practical
  and Powerful Approach to Multiple Testing*](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x),
  Journal of the Royal Statistical Society, Series B 57(1), 289–300.
- Benjamini and Yekutieli (2001), [*The Control of the False Discovery Rate in Multiple Testing
  under Dependency*](https://doi.org/10.1214/aos/1013699998), Annals of Statistics 29(4), 1165–1188.
