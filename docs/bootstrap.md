# Bootstrap tests against a benchmark

Use these tests after comparing several trials to the same benchmark. An
observation is one period. For trial $k$ in period $t$, the performance
differential is $d_{tk} = r_{tk} - b_t$. The null hypothesis for a trial is that
its expected differential is at most zero. Higher returns favor the trial.

## Inputs and resampling

Pass a matrix with periods in rows and trials in columns, or a single series.
Pass `benchmark` as a constant return per period or as a series with one value
per row. When both the returns and the benchmark have pandas indexes, the
benchmark is reordered to the returns index; labels present in only one of
them raise `ValueError`. Otherwise values are matched by position, so give
them in the same time order. Put all trials and the
benchmark on the same return units and observation frequency. Inputs must be
finite, and both trial returns and their differentials must vary.

A table on its side, with trials in rows and periods in columns, is a valid matrix
too, so the tests run and answer another question. `reality_check`, `spa`, `stepm`
and `audit` warn when the column names are dates, when there are at least ten times
as many columns as rows, or when there are fewer than 30 rows and more columns than
rows. Other tables on their side pass without a warning, and a benchmark given as a
series turns the check off, because it must have one value per row. Use `table.T` to
turn a table.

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

With little serial dependence in the daily trial differentials, the automatic
length can be close to one. This is expected: at one the sampler still keeps
the trial columns together, but it draws periods independently. Overlapping
multi-period returns or smoothed series can have dependence across several
periods, and `reality_check(returns, benchmark, mean_block=5, seed=7)` sets the
expected block length to five observations instead of estimating it.

Do not read a longer block as a stricter test. In short histories it makes SPA and
StepM reject a true null more often, not less: with 60 independent periods and 50
trials without skill, the consistent SPA p-value was below 0.05 in 10 % of the
searches with the automatic length, in 26 % with a block of 5 and in 74 % with a
block of 20 ([measured rates](false-alarms.md#longer-blocks-raise-more-false-alarms)).
Compare block lengths only when the history holds many blocks of each length.

`n_boot` controls the number of joint resamples. Increase it when the p-value
or a critical value lies near a decision threshold. Pass a fixed integer
`seed` for repeatable draws. A supplied NumPy generator advances with use.
`stationary_bootstrap_indices` exposes the shared sampler for applications
that need its row indices.

## Probabilistic forecasts

Use the same realized outcomes to score each forecast and a benchmark fixed
before the evaluation, such as a climatology. Multiclass log loss is
`-log(p_observed)`; the multiclass Brier score here sums squared probability
errors across classes, using 1 for the observed class and 0 for the others.
Both are losses, so subtract **trial loss from benchmark loss**. Positive
differences favor the trial. If an outcome has zero forecast probability, its
log loss is infinite; these tests require finite inputs, so decide how to handle
zero probabilities before evaluation.

Pick a benchmark that already knows the base rates, for example the share of each
outcome in all earlier events. Equal probabilities for every outcome are too easy
to beat when some outcomes are more common than others. A reader compared both on
636 football matches with 12 Elo variants, using log loss averaged per matchday and
the studentized SPA test. Against equal probabilities the p-value was 0.29. Against
the base rates known before each match it was 0.93, and the best variant did worse
than the benchmark on average: the search had mostly relearned that home teams win
more often ([the reader's account](https://dev.to/keithwy1030/comment/40eln)).

> New in 0.9.0. If your version is older, update it with `pip install --upgrade overfit-audit`.

Build the table with `score_differences`: one row per observation and one
column per trial in `losses`, the benchmark's loss per observation in
`benchmark`, and, for observations that belong together (the matches of one
matchday, the weather stations of one day), one label per observation in
`groups`. It returns benchmark loss minus trial loss, averaged within each
group, with the groups in the order they first appear:

```python
from overfit_audit.bootstrap import score_differences, spa

table = score_differences(
    losses,                  # one row per match, one column per variant
    benchmark=base_losses,   # one loss per match
    groups=matchday,         # optional: one label per match
)
spa(table, seed=0)
```

A group that returns after another group has started is refused, because then
the rows are not in time order, and pandas inputs must share the same index in
the same order: nothing is lined up silently. A missing or infinite loss is
refused with its row and variant in the message. Use one time-ordered row per
group and one column per trial. The bootstrap resamples whole rows, keeping
the same-day observations grouped. Pass this matrix as `returns` to
`reality_check`, `spa` or `stepm`, and leave `benchmark=0`: each cell already
accounts for the benchmark. For `cscv`, use
`metric=lambda rows: rows.mean(axis=0)` to select by mean score improvement.
The deflated Sharpe ratio (DSR) is not appropriate because it adjusts a Sharpe
ratio, not a proper scoring rule.

Run the [synthetic weather example](https://github.com/javadzareei/overfit-audit/blob/main/examples/probabilistic_forecasts.py)
with `python examples/probabilistic_forecasts.py`. It audits three correlated
forecast variants separately for log loss and Brier, with no network or real data.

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
Since $\gamma^c_{hk}=\gamma_{hk}+\gamma_{T-h,k}$, this is the same number as
Hansen's (2005) estimator written with ordinary (non-circular)
autocovariances $\gamma_{hk}$ and the Politis-Romano weights
$(1-h/T)(1-1/L)^h+(h/T)(1-1/L)^{T-h}$; the circular form is computed with one
FFT.
The original-sample standard deviations are also used in the bootstrap
statistics, unless you ask for [new ones in every resample](#studentize-every-resample).
The three p-values use different trial means under the null.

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
means and uses the same bootstrap draws throughout, with the original long-run
standard deviations or [new ones in every resample](#studentize-every-resample). Each trial with $z_k$ above the critical value
is discovered. The process ends when a step makes no discoveries or all
trials are discovered.

StepM emits a warning when n_boot is below 1,000 because the bootstrap
quantile estimates may be noisy. The calculation still runs.

The result stores the critical values in step order: `critical_values[k]` is
the cutoff used in step `k + 1`. The final value may belong to the stopping
step, which discovers no new trial. Discoveries are in descending statistic
order, with column order breaking ties. It reports
statistics and adjusted p-values in input column order. Each adjusted
p-value is the largest empirical upper-tail probability encountered up to
that trial, using the bootstrap maximum over the ordered suffix for each
probability. A p-value or a discovery concerns the supplied family of
trials and the given benchmark.

## Studentize every resample

> New in 0.8.0. If your version is older, update it with `pip install --upgrade overfit-audit`.

`spa(returns, studentize="resample")` and `stepm(returns, studentize="resample")` divide each
resampled mean by the standard deviation $\hat\omega_k^*$ of the same resample instead of the
$\hat\omega_k$ of the original data. It comes from the same formula and block length. Romano and
Wolf compute the critical values of their studentized StepM in this way (Algorithm 4.2 in the
[working paper](https://econ-papers.upf.edu/papers/712.pdf)).

The observed statistic stays the same. What changes is its yardstick: in a short history the
estimate $\hat\omega_k$ itself is uncertain, and among many trials one will have a large $z_k$ only
because its $\hat\omega_k$ came out small. The default ignores that. With `"resample"` the
bootstrap repeats it.

$\hat\omega_k^*$ is never taken as less than half of $\hat\omega_k$. A variant that traded only once
or twice has no variance at all in the resamples that miss its trades. Without this limit, one such
variant could hide the skill of all the others. The limit is ours: Romano and Wolf's algorithm
does not have it.

In simulated searches without skill and without autocorrelation, the SPA p-value was below 0.05
in 3 % to 7 % of the cases from 30 periods on, where the default gave up to 23 %. With an
autocorrelation of 0.2 it was at most 10 % instead of 42 %. The price is that real skill is found
less often ([measured rates](false-alarms.md#studentize-every-resample)). From 120 periods on and
without autocorrelation the difference is small. The worst case was 55 instead of 86 times in 100,
with 30 periods, 50 trials and autocorrelated returns. Use the option when the history is short or
the search is wide.

It takes about twice as long. `"sample"` stays the default, because it is the test of Hansen's
paper and gives the numbers of earlier versions; `audit` uses it too.

## Conventions for finite resamples

Let `B` be the number of draws and `k` the number at least as extreme as
the observed statistic. The reported values depend on the procedure.

- **White's Reality Check** reports `k / B` using the bootstrap maximum.
  Ties count, and the result can be zero.
- **[Random-trade null](nulls.md)** reports `(k + 1) / (B + 1)`.
  This includes ties within floating-point tolerance. Its separate
  `share_better` statistic counts only strictly better draws.
- **StepM** uses an empirical critical value at each step. It takes the
  `1 - alpha` quantile of the bootstrap maxima for the remaining hypotheses
  using NumPy's `inverted_cdf` method. An observed statistic must exceed
  the cutoff to be rejected.

For example, with 999 draws and no exceedances or ties, the Reality Check
reports 0 and the random-trade null reports 0.001. The difference in the
minimum reportable value follows from the counting convention.

## Short samples

All three tests are asymptotic. With few periods, many trials or autocorrelated
returns they reject a true null more often than the nominal level, SPA and StepM
much more often than the Reality Check. This is how often the p-value was below
0.05 in searches without any skill (4,000 per cell, independent normal returns):

| T | Reality Check, 5 trials | 50 trials | consistent SPA, 5 trials | 50 trials |
| --- | --- | --- | --- | --- |
| 30 | 6.2 % | 4.7 % | 10.2 % | 22.0 % |
| 60 | 5.8 % | 4.3 % | 7.6 % | 10.8 % |
| 120 | 5.6 % | 4.7 % | 6.7 % | 7.3 % |
| 250 | 5.0 % | 5.1 % | 5.6 % | 6.7 % |
| 1000 | 4.5 % | 5.8 % | 4.7 % | 5.8 % |

StepM made a discovery about as often as SPA had a small p-value.
[False alarms](false-alarms.md) has the rates for similar trials, fat tails, volatile
phases and autocorrelated returns.

Below 30 periods it gets worse: with 10 periods and three trials the share was 0.10
for the Reality Check and 0.20 for SPA (300 data sets). The functions do not refuse
short samples and do not adjust their p-values; `audit` adds a warning to its report
when `T < overfit_audit.report.SMALL_SAMPLE_T` (30). Its overall answer also needs the
deflated Sharpe ratio, and with that luck passed in fewer than 5 of 100 searches from
30 periods on, except for similar trials with autocorrelated returns: there it was
about 7 of 100 with 30 and 60 periods.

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
