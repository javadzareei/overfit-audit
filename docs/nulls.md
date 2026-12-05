# Null markets and false-positive calibration

Use `overfit_audit.nulls` to generate synthetic per-period simple returns and
measure how often a procedure declares a discovery under a chosen null model.
Each generator returns an array of shape `(n_obs, n_assets)`, or `(n_obs,)`
for one asset. Pass an integer `seed` for repeatability or a NumPy `Generator`
to advance an existing random stream.

## Geometric Brownian motion

`gbm(n_obs, n_assets=1, mu=0.0, sigma=0.01, corr=None, seed=None)` draws
independent periods of correlated Gaussian log returns. With a unit time step,
the simple return for asset $j$ is

$$
R_{t,j} = \exp(\mu - \sigma^2/2 + \sigma Z_{t,j}) - 1.
$$

`mu` is the per-period drift and `sigma` is the nonnegative per-period
log-return volatility. The simple-return mean is $e^\mu-1$ and the variance is
$e^{2\mu}(e^{\sigma^2}-1)$. With the default drift, the expected simple return
is zero. `corr` is an optional positive semidefinite correlation matrix for
the Gaussian innovations $Z_t$, which are independent across assets when
`corr=None`. Simple-return correlations can differ from the correlations of
the Gaussian innovations.

## Student-t GARCH(1,1)

`garch11(n_obs, omega=1e-6, alpha=0.08, beta=0.9, df=5.0, seed=None)` draws
zero-mean returns with time-varying conditional variance. For independent
Student-t draws $U_t$ with `df` degrees of freedom, the formulas are

$$
Z_t = U_t \sqrt{(\mathrm{df}-2)/\mathrm{df}}, \qquad
R_t = \sqrt{h_t} Z_t, \qquad
h_t = \omega + \alpha R_{t-1}^2 + \beta h_{t-1}.
$$

The initial variance is $\omega/(1-\alpha-\beta)$. `omega` is the positive
variance intercept, `alpha` controls the response to the last squared return,
and `beta` controls the carryover of the last conditional variance. Both
coefficients are nonnegative and their sum must be below one so the
unconditional variance is finite. `df` must exceed two so the innovations can
be scaled to unit variance. The unbounded Student-t model can generate simple
returns below $-1$, especially with high volatility or heavy tails.

## Stationary block bootstrap

`block_bootstrap(returns, n_obs=None, mean_block=20.0, demean=True, seed=None)`
resamples rows jointly to preserve their contemporaneous cross-asset
relationships. `returns` is a finite, nonconstant series or matrix of returns
ordered from oldest to newest. The output length `n_obs` defaults to the source
length $T$. The first index $I_0$ is uniform over the source rows. At each later
step, draw a new uniform index with probability $1/\mathrm{mean\_block}$.
Otherwise advance to $(I_{t-1}+1)\bmod T$. `mean_block` must be at least one,
and a value of one gives independent row draws. Longer blocks retain more of
the source's serial structure, including volatility clustering. Circular
wraparound can join different market regimes if the source changes over time.

With `demean=True`, each source column is centered once before sampling,
$R^*_{t,j}=R_{I_t,j}-\overline R_j$. Each bootstrap replicate can have a
nonzero sample mean even though the expected mean across replicates is zero.

## Measuring false positives

`false_positive_rate(pipeline, generator, n_series=300, seed=0)` calls
`generator(rng)` for each replication and passes that sample to `pipeline`.
The pipeline returns a boolean recording whether it declared a discovery.
Include any search and selection performed by the actual procedure so the
calibration measures their contribution. The report contains the number of
hits $H$, the number of samples $M$, the rate $H/M$, and an exact two-sided
95% Clopper–Pearson interval. Its endpoints are the 2.5% quantile of
${\rm Beta}(H,M-H+1)$ and the 97.5% quantile of ${\rm Beta}(H+1,M-H)$,
using zero and one at the respective boundary counts.

```python
from overfit_audit.nulls import false_positive_rate, gbm
from overfit_audit.sharpe import probabilistic_sharpe_ratio

result = false_positive_rate(
    pipeline=lambda returns: probabilistic_sharpe_ratio(returns) > 0.95,
    generator=lambda rng: gbm(240, seed=rng),
    n_series=300,
    seed=73,
)
```

The interval assumes independent replications of the same discovery procedure
and reflects Monte Carlo uncertainty under the chosen null. Its relevance to
real returns depends on how closely the null models their properties.

## References

- Black, F. and Scholes, M. (1973). The pricing of options and corporate
  liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Bollerslev, T. (1986). Generalized autoregressive conditional
  heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Bollerslev, T. (1987). A conditionally heteroskedastic time series model for
  speculative prices and rates of return. *Review of Economics and
  Statistics*, 69(3), 542–547.
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap.
  *Journal of the American Statistical Association*, 89(428), 1303–1313.
- Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial
  limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404–413.
