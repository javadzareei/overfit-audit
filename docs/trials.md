# Trial Sharpe ratios and effective trial counts

Supply a matrix with periods in chronological order down the rows and trial
returns across the columns. A one-dimensional array or Series represents one
trial. Each trial needs at least two finite observations and some variation.

`trial_sharpes(returns)` calculates the per-period Sharpe ratio for each trial.

$$
\widehat{SR}_k = \frac{\bar r_k}{s_k},
\qquad
s_k = \sqrt{\frac{\sum_{t=1}^T (r_{tk} - \bar r_k)^2}{T-1}}.
$$

The result is a pandas Series. A DataFrame supplies the index through its column
labels. Other inputs use generated names such as `trial_0`. Supply excess
returns if you want Sharpe ratios relative to a risk-free rate or benchmark.

## Effective number of trials

`effective_n(returns, method="eigen", threshold=0.5)` estimates how many
independent trials are represented by the observed columns. It returns an
`EffectiveTrials` object with the effective count, observed count, method, and
cluster labels when applicable. Its `to_dict()` method produces a JSON-safe
dictionary. Both methods return 1 for a single trial.

- With `method="eigen"`, compute the participation ratio of the eigenvalues
  $\lambda_i$ of the sample Pearson correlation matrix $R$.

  $$
  N_{\mathrm{eff}} =
  \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2}
  = \frac{N^2}{\sum_{i,j} R_{ij}^2}.
  $$

  The result can be fractional. Identical trials yield 1. Uncorrelated
  columns yield $N$ when their sample correlations are exactly zero.

- With `method="clusters"`, group trials by complete linkage using
  $d_{ij} = \sqrt{(1-R_{ij})/2}$. Cut the hierarchy at
  $\sqrt{(1-\mathrm{threshold})/2}$ so that every pair in each cluster has
  correlation at least `threshold`, which can range from -1 to 1. The
  effective count is the number of clusters. The one-based labels correspond to
  input column order and have no ranking meaning.

The participation ratio of a sample correlation matrix is biased low unless
the number of trials $N$ is much smaller than the number of periods $T$. For
independent trials it is about $0.5N$ at $T = N = 250$ and $0.2N$ at
$T = 250$, $N = 1000$. A smaller trial count makes the deflated Sharpe ratio
(DSR) more optimistic. Use the raw trial count by default for deflation and
treat `effective_n` as a secondary diagnostic.

The eigen method counts strong negative correlation as dependence because
correlations are squared. The cluster method uses signed correlations, so
oppositely moving trials can fall in different clusters. Short histories can
produce noisy correlations and make the estimates sensitive to the sample and,
for clusters, to the chosen threshold. Record every trial in the total search
size, including variants whose returns were discarded.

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
