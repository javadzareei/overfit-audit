# Sharpe ratio inference (PSR, DSR, MinTRL)

`overfit_audit.sharpe` estimates how likely a strategy's observed Sharpe ratio
exceeds a fixed benchmark (Probabilistic Sharpe Ratio) or exceeds the best
result expected from `N` no-skill trials (Deflated Sharpe Ratio), accounting
for non-normal skewness and kurtosis.

All Sharpe ratios in this module are **per period** (never annualised
internally). Kurtosis is **Pearson** (non-excess) kurtosis, equal to 3 for a
normal distribution.

## Formulas

For $`T`$ per-period returns $`r_1, \dots, r_T`$ with sample mean $`\bar r`$, sample
standard deviation $`s`$ (`ddof=1`), skewness $`\hat\gamma_3`$, and Pearson
kurtosis $`\hat\gamma_4`$:

- **Per-period Sharpe ratio** (`sharpe_ratio`):
  Both `sharpe_ratio` and `moments` require at least three observations.
  A sample standard deviation at or below `1e-12 * abs(mean)` is treated
  as zero. The same tolerance applies to CSCV Sharpe scores.

  ```math
  \widehat{\mathrm{SR}} = \frac{\bar r}{s}.
  ```

- **Asymptotic standard error** (`sharpe_std_error`, Mertens 2002):

  ```math
  \widehat{\sigma}(\widehat{\mathrm{SR}}) =
  \sqrt{\frac{1 - \hat\gamma_3 \widehat{\mathrm{SR}} + \frac{\hat\gamma_4 - 1}{4}\widehat{\mathrm{SR}}^2}{T - 1}}.
  ```

- **Probabilistic Sharpe ratio** (`psr_from_stats`, `probabilistic_sharpe_ratio`):

  ```math
  \mathrm{PSR}(\mathrm{SR}^*) =
  \Phi\left(\frac{\widehat{\mathrm{SR}} - \mathrm{SR}^*}{\widehat{\sigma}(\widehat{\mathrm{SR}})}\right),
  ```

  where $`\Phi`$ is the standard normal CDF.

- **Minimum track record length** (`min_track_record_length`): smallest $`T`$ for
  which $`\mathrm{PSR}(\mathrm{SR}^*) \ge 1 - \alpha`$ ($`0 < \alpha < 0.5`$):

  ```math
  \mathrm{MinTRL} =
  1 + \left(1 - \hat\gamma_3 \widehat{\mathrm{SR}} + \frac{\hat\gamma_4 - 1}{4}\widehat{\mathrm{SR}}^2\right)
  \left(\frac{z_{1-\alpha}}{\widehat{\mathrm{SR}} - \mathrm{SR}^*}\right)^2.
  ```

  Returns `inf` when $`\widehat{\mathrm{SR}} \le \mathrm{SR}^*`$.

- **Expected maximum Sharpe under no skill** (`expected_max_standard_normal`,
  `expected_max_sharpe`):

  ```math
  \mathrm{SR}_0 = \mu_{\mathrm{SR}} + \sqrt{V(\widehat{\mathrm{SR}})}\, E[\max_{1 \le k \le N} Z_k],
  \qquad Z_k \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 1).
  ```

  `method="exact"` (default) computes $`E[\max Z_k]`$ by numerical integration
  and is exact for any real $`N \ge 1`$. `method="approx"` uses the
  Euler-Mascheroni closed-form approximation from Bailey and Lopez de Prado
  (2014):

  ```math
  E[\max_{1 \le k \le N} Z_k] \approx (1 - \gamma)\,\Phi^{-1}(1 - 1/N) + \gamma\,\Phi^{-1}(1 - 1/(Ne)).
  ```

- **Deflated Sharpe ratio** (`dsr_from_stats`, `deflated_sharpe_ratio`):

  ```math
  \mathrm{DSR} = \mathrm{PSR}(\mathrm{SR}_0).
  ```

  When you pass `trial_sharpes` to `deflated_sharpe_ratio`, the function
  estimates the variance across those Sharpe ratios with `ddof=1`. If you
  pass `sr_variance` instead, it uses your estimate directly.

- **Unit conversion**: `annualise(sr, periods_per_year)` multiplies by
  $`\sqrt{\text{periods per year}}`$; `deannualise(sr, periods_per_year)`
  divides by $`\sqrt{\text{periods per year}}`$.

## Pitfalls

- **Mixing annualised and per-period Sharpe ratios**: passing an annualised
  Sharpe with daily `n_obs` inflates PSR and DSR dramatically. Convert with
  `deannualise` before calling `*_from_stats`.
- **Excess vs. Pearson kurtosis**: passing excess kurtosis (0 for normal)
  instead of Pearson kurtosis (3 for normal) understates the variance term and
  can trigger an inconsistent-moments `ValueError`.
- **Undercounting `n_trials`**: count every strategy or parameter set tried,
  including variants discarded early.
- **Serial correlation**: the Mertens variance term assumes IID period returns;
  for strongly autocorrelated returns, pair DSR with the stationary-bootstrap
  tests in `overfit_audit.bootstrap`.
- **Other PSR/DSR variants**: these functions follow the 2012 and 2014 papers
  (variance term at the observed Sharpe ratio, divided by $`T - 1`$, IID). Later
  variants evaluate the variance term at the benchmark, divide by $`T`$, adjust for
  autocorrelation and scale the DSR standard error by the standard deviation of
  the maximum of $`N`$ standard normals, so their DSR can differ by 0.1 or more.

## Serial dependence

Pass ordered, equally spaced returns and a positive integer `hac_lags` smaller
than the sample size to estimate a Newey-West standard error. For example,

```python
from overfit_audit import sharpe

x = [2, 3, 2, 1, -1, -3, -2, 1, 2, 4, 3, -1]
psr = sharpe.probabilistic_sharpe_ratio(x, hac_lags=2)
dsr = sharpe.deflated_sharpe_ratio(x, 2, sr_variance=0.1, hac_lags=2)
length = sharpe.min_track_record_length_from_returns(x, hac_lags=2)
```

For standardized returns `z` (population standard deviation) and the observed
per-period Sharpe `s`, use the score `u = z - s * (z² - 1) / 2`. Its mean square
is the IID variance term. Add twice the lagged cross-products divided by the
sample size, weighted by `1 - k / (hac_lags + 1)` at lag `k`. Divide the result
by `T - 1` for the squared standard error. DSR keeps the same selection hurdle.
MinTRL holds the estimated long-run variance fixed when solving for length.

Choose the lag window before comparing strategies. Long windows are noisy in
short samples. The default of zero keeps the original IID calculation. Summary
moments alone cannot identify serial dependence.

## References

- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite,
  heteroskedasticity and autocorrelation consistent covariance matrix.
  Econometrica 55(3), 703–708.

- Bailey, D. H. and Lopez de Prado, M. (2012). *The Sharpe ratio efficient
  frontier*. Journal of Risk 15(2), 3–44.
- Bailey, D. H. and Lopez de Prado, M. (2014). *The deflated Sharpe ratio:
  correcting for selection bias, backtest overfitting and non-normality*.
  Journal of Portfolio Management 40(5), 94–107.
- Mertens, E. (2002). *Comments on variance of the IID estimator in Lo (2002)*.
  Working paper.
- Lo, A. W. (2002). *The statistics of Sharpe ratios*. Financial Analysts
  Journal 58(4), 36–52.
