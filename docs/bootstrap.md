# Bootstrap tests against a benchmark

Use these tests after comparing several trials to the same benchmark. An
observation is one period. For trial $k$ in period $t$, the performance
differential is $d_{tk} = r_{tk} - b_t$. The null hypothesis for a trial is that
its expected differential is at most zero. Higher returns favor the trial.

## Inputs and resampling

Pass a matrix with periods in rows and trials in columns, or a single series.
Pass `benchmark` as a constant return per period or as a series with one value
per row in the same time order. Benchmark values are matched by position,
including when both inputs have pandas indexes. Put all trials and the
benchmark on the same return units and observation frequency. Inputs must be
finite, and both trial returns and their differentials must vary.

The stationary bootstrap samples all columns together. Each next row starts a
new block at a uniform random row with probability $1/L$. Otherwise it
continues to the next row, wrapping around the end of the sample. The expected
block length $L$ is `mean_block`, which may be fractional. A value of one
samples individual rows independently. This resampling preserves
cross-trial dependence and approximates serial dependence within blocks.

When `mean_block=None`, the test averages the optimal block lengths for the
trial differentials and uses at least one. For each series, the corrected
Politis–White estimate is $(T G^2 / S^2)^{1/3}$, subject to a finite-sample cap.
Here $G = 2\sum_{h=1}^M h\lambda(h/M)\gamma_h$ and
$S = \gamma_0 + 2\sum_{h=1}^M\lambda(h/M)\gamma_h$, where $\gamma_h$ is a
sample autocovariance, $\lambda(u)=\min(1,2(1-u))$ for $0 \le u \le 1$, and
$M$ is twice the first lag in a run of small sample autocorrelations, with a
maximum lag as a fallback. The finite-sample cutoff compares the absolute
sum of centered lag products to a threshold times the product of the
norms of the two endpoint windows. At lag $h$, the lag product uses
$T-h$ observations and each norm uses $T-h-1$. The standalone
`optimal_block_length` returns the estimate before applying the minimum of
one.

`n_boot` controls the number of joint resamples. Increase it when the p-value
or a critical value lies near a decision threshold. Pass a fixed integer
`seed` for repeatable draws. A supplied NumPy generator advances with use.
`stationary_bootstrap_indices` exposes the shared sampler for applications
that need its row indices.

## White's Reality Check

`reality_check` compares the observed statistic $\sqrt{T}\max_k \bar d_k$
with the bootstrap distribution of $\sqrt{T}\max_k(\bar d_k^*-\bar d_k)$.
The empirical p-value is the fraction of bootstrap maxima at least as large
as the observed value. A small p-value is evidence that at least one trial
beats the benchmark. The test centers every trial at zero under the
bootstrap null. Poor trials with large sampling variability can increase the
bootstrap maximum and reduce power.

## Hansen's superior predictive ability test

`spa` computes $z_k=\sqrt{T}\bar d_k/\hat\omega_k$ and the joint test
statistic $\max(0,\max_k z_k)$. The stationary-bootstrap long-run variance
estimate for $\hat\omega_k^2$ uses circular sample autocovariances
$\gamma^c_{hk}$ and weights $(1-h/T)(1-1/L)^h$ for lags $h=1,\ldots,T-1$.
The original-sample standard deviations are also used in the bootstrap
statistics. The three p-values use different trial means under the null.

| Field | Mean retained in each trial's bootstrap distribution |
| --- | --- |
| `p_lower` | $\min(\bar d_k,0)$ |
| `p_consistent` | $\bar d_k$ when $z_k < -\sqrt{2\log\log T}$, zero otherwise |
| `p_upper` | Zero for every trial |

The consistent p-value targets the composite null. The other two bracket
it. The p-values count ties with the observed statistic, so an observed
statistic of zero has p-value one for all three variants.

## Romano–Wolf StepM

`stepm` identifies individual trial names while controlling the familywise
error rate at `alpha`. It orders trials by $z_k$ from largest to smallest.
At each step it estimates the $1-\alpha$ quantile of the bootstrap maximum
over the remaining trials. It centers their differentials at their sample
means and uses the original long-run standard deviations and the same
bootstrap draws throughout. Each trial with $z_k$ above the critical value
is discovered. The process ends when a step makes no discoveries or all
trials are discovered.

The result stores the critical values in step order and any discoveries in
descending statistic order, with column order breaking ties. It reports
statistics and adjusted p-values in input column order. Each adjusted
p-value is the largest empirical upper-tail probability encountered up to
that trial, using the bootstrap maximum over the ordered suffix for each
probability. A p-value or a discovery concerns the supplied family of
trials and the given benchmark.

## References

- White, H. (2000). A reality check for data snooping. *Econometrica* 68(5),
  1097–1126.
- Hansen, P. R. (2005). A test for superior predictive ability. *Journal of
  Business and Economic Statistics* 23(4), 365–380.
- Romano, J. P., and Wolf, M. (2005). Stepwise multiple testing as formalized
  data snooping. *Econometrica* 73(4), 1237–1282.
- Politis, D. N., and Romano, J. P. (1994). The stationary bootstrap.
  *Journal of the American Statistical Association* 89(428), 1303–1313.
- Politis, D. N., and White, H. (2004). Automatic block-length selection for
  the dependent bootstrap. *Econometric Reviews* 23(1), 53–70.
- Patton, A., Politis, D. N., and White, H. (2009). Correction to automatic
  block-length selection for the dependent bootstrap. *Econometric Reviews*
  28(4), 372–375.
