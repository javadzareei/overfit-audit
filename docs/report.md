# Whole-search overfitting audit

`audit(returns, selected=None, benchmark=0.0, n_trials=None, n_boot=2000, pbo_blocks=16, seed=0, *, sr_variance=None, values=None, studentize="sample")`
runs the library's main multiple-testing and overfitting diagnostics in one call
and returns a frozen `AuditReport`.

## Inputs and parameters

- `returns`: a `T x N` matrix (NumPy array or pandas DataFrame) of per-period
  returns in chronological order, or a 1-D series for a single trial. DataFrame
  column labels are kept as trial names; otherwise columns are named
  `"trial_0"`, `"trial_1"`, ...
- `selected`: a zero-based position for integers, even if the DataFrame has
  integer labels. Other values select by label. For columns `[2, 0, 1]`,
  `selected=0` selects the first column (labelled `2`); use `selected=1` to
  select the column labelled `0`.
  Defaults to the column with the highest per-period Sharpe ratio (ties broken
  by lowest column index).
- `benchmark`: scalar or length-`T` benchmark return series passed to White's
  Reality Check, Hansen's SPA test, and Romano-Wolf StepM. PSR, DSR and PBO
  use `returns` as given; pass returns in excess of the benchmark to measure
  those against it too. With a series, the report also compares the selected
  trial's Sharpe ratio with the benchmark's.
- `n_trials`: total number of trials evaluated during the search, including
  variants discarded without saving their returns. Defaults to the number of
  supplied columns `N` and must satisfy `n_trials >= N`.
- `sr_variance`: full-search sample variance of the per-period trial Sharpe
  ratios, required when `n_trials > N`. Both DSR estimates use it if supplied.
- `values`: numbers that look like account values or prices are refused by
  default (see [Pitfalls](#pitfalls)). Pass `values="returns"` when they really
  are returns.
- `n_boot`: number of stationary-bootstrap replications for Reality Check, SPA,
  and StepM. All three tests share the same Politis-White average optimal block
  length.
- `pbo_blocks`: even integer `>= 4` specifying the number of CSCV blocks. PBO
  is skipped with a note when `T < 4 * pbo_blocks` or `N < 2`, and when a
  variant is constant in one half of the rows that CSCV compares (for example a
  variant with trades in half of the blocks or fewer). The note names that
  variant; DSR, SPA and StepM are still computed.
- `seed`: integer or `numpy.random.Generator` controlling the bootstrap draws.
- `studentize`: `"sample"` (the default) or `"resample"`, passed to `spa` and
  `stepm`. `"resample"` makes both tests more careful in short histories, at
  about twice their run time; see [bootstrap.md](bootstrap.md#studentize-every-resample).
  The report, its table, `explain()` and `to_dict()["studentize"]` say which
  was used. The
  default keeps the numbers of earlier versions.

  ```python
  result = audit(returns, n_trials=20, studentize="resample", seed=0)
  ```

  On the command line: `overfit-audit audit returns.csv --studentize resample`.

## What the report computes

For the selected trial $s$ with per-period returns $r_{1,s}, \dots, r_{T,s}$:

1. **Per-period Sharpe ratio**: $\widehat{\mathrm{SR}}_s = \bar r_s / s_s$
   (sample standard deviation with `ddof=1`, never annualised).
2. **Probabilistic Sharpe ratio** against zero: $\mathrm{PSR}(0)$ from
   `overfit_audit.sharpe.probabilistic_sharpe_ratio`.
3. **Deflated Sharpe ratio (primary)**: $\mathrm{DSR}$ computed with raw
   `n_trials` and the supplied full-search variance, or a sample variance
   estimated from the columns when all trial returns are present (when `N = n_trials = 1`, `SR_0 = 0` and `DSR = PSR(0)`).
4. **Deflated Sharpe ratio (secondary, effective N)**: $\mathrm{DSR}$ using the
   eigenvalue participation ratio $N_{\mathrm{eff}}$ from
   `overfit_audit.trials.effective_n(returns, method="eigen")`, scaled by
   `n_trials / N` when `n_trials > N`:

   $$
   N_{\mathrm{eff,scaled}} = N_{\mathrm{eff}} \cdot \frac{n_{\mathrm{trials}}}{N}.
   $$

   This line is always marked as optimistic when the trials are related. Their
   Sharpe ratios already lie close together, which lowers the bar, and the
   smaller count lowers it a second time: for 20 trials without skill and a
   correlation of 0.6 over 250 periods, the best reached a Sharpe ratio of 0.076
   per period on average. The raw count expects 0.074, the effective count
   0.029. These are averages over 1,500 simulated searches with seed 0
   ([the script](https://github.com/javadzareei/overfit-audit/pull/206#discussion_r5097805503));
   a test checks the same order with 60 searches. The plain-language notes use
   the raw-`n_trials` DSR. The effective count also takes a long and a short
   version of the same rule as one trial; see
   [trials.md](trials.md#long-and-short-versions-of-the-same-rule).
5. **Probability of backtest overfitting**: `overfit_audit.pbo.cscv` with
   `n_blocks=pbo_blocks`, or `None` with an explanatory `pbo_note` when
   `T < 4 * pbo_blocks` or `N < 2`.
6. **Data-snooping bootstrap tests**: `reality_check`, `spa` (lower, consistent,
   and upper p-values), and `stepm` at `alpha = 0.05`.
7. **Sharpe ratio against the benchmark**, only when `benchmark` is a series:
   `overfit_audit.sharpe.sharpe_difference` of the selected trial, as
   `sharpe_vs_benchmark`. Its p-value takes the selected trial as the only one
   tried, so after a search read it as a description and not as a proof; see
   [sharpe.md](sharpe.md#comparing-two-strategies). For a constant benchmark or
   fewer than 5 periods it is `None`, and a note says why.
8. **Profit concentration**: how many of its best periods hold the whole profit of
   the selected trial, next to the number for normally distributed returns on as
   many active periods, as `profit_concentration`. It is a description and not a
   test; see [concentration.md](concentration.md).

## Output formats

- `AuditReport.to_markdown()` returns one Markdown table summarising every
  check followed by short plain-language notes grounded directly in the numbers.
- `AuditReport.explain(periods_per_year=None)` returns plain text for a reader who does not know the
  papers: the result in one line, each check with its usual bar, what it means and
  what it cannot tell. [command-line.md](command-line.md#4-read-the-answer) lists the rules behind the first line.
  PBO, SPA and StepM are left out when `n_trials` exceeds the supplied columns.
  If no SPA bootstrap draw matches or exceeds the observed result, the explanation
  says "less than 1%". PBO still shows 0% when none of the splits count as overfit.
  The comparison with the benchmark's Sharpe ratio and the profit concentration are not in this text.
- `AuditReport.to_dict()` returns a JSON-safe dictionary containing all summary
  numbers, sub-results, notes, and [how the report was made](#how-the-report-was-made).

```python
from overfit_audit import audit, nulls

returns = nulls.gbm(n_obs=400, n_assets=20, seed=0)
result = audit(returns, n_trials=20, n_boot=1000, pbo_blocks=8, seed=0)
print(result.to_markdown())
```

## How the report was made

`AuditReport.made_with`, the `"made_with"` block of `to_dict()` and `--json`, holds what somebody else needs to run the
same audit again. The last line of the Markdown text gives the same facts in short, except for the settings that are in
the table already:

```json
"made_with": {
  "overfit_audit": "0.8.0", "python": "3.13.1", "numpy": "2.4.0", "scipy": "1.17.0", "pandas": "3.1.2",
  "seed": 0, "n_boot": 2000, "pbo_blocks": 16, "studentize": "sample",
  "benchmark": {"kind": "constant", "value": 0.0},
  "sr_variance": "from the columns",
  "table": {"rows": 750, "columns": 40, "first": "2021-01-04", "last": "2023-11-17", "sha256": "..."}
}
```

- `seed` is `null` for a `numpy.random.Generator` and for `seed=None`. There is no number to write down then, so the run
  cannot be repeated exactly.
- `benchmark` is `{"kind": "series", "sha256": "..."}` when it is a series.
- `sr_variance` says where the variance of the Sharpe ratios came from: `"from the columns"`, `"given"` (your number),
  `"no-skill"` (the assumption `--sr-variance no-skill` of the command line) or `"not needed"` (one column and one try).
  The number itself is `dsr.sr_variance`.
- `first` and `last` are the dates as they stand in the file. In Python they come from a `DatetimeIndex` and are `null`
  without one.
- `sha256` is a fingerprint of the table: of the returns as they are audited (64-bit numbers, oldest row first) and of the
  column names. It does not depend on separators or on the order of the rows in the file. It changes when one number or
  one name changes, or when a column is missing. For account values and percentages it covers the returns computed from
  them. The Markdown line shows its first 12 characters.

The report does not hold the path of the file, a user name or the name of the computer. The names of columns do go into
the report, so rename them before you pass it on if they are private.

## Run the audit in CI

The [command line](command-line.md#pass-or-fail-for-scripts-and-ci) can stop a job when the best backtest looks like
luck. This GitHub Actions job writes the table to the job's summary page and fails when a bar is missed:

```yaml
jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
      - run: pip install "overfit-audit>=0.7.0"   # the first version with --strict
      - run: python my_backtest.py --out trials.csv   # yours: one column for every variant you tried
      - run: overfit-audit audit trials.csv --strict --markdown >> "$GITHUB_STEP_SUMMARY"
```

Do not send the output through a pipe such as `| tee`. By default, GitHub's shell then takes the exit code of the last
command in the pipe, and a failed audit looks green. The bootstrap has a fixed seed, so the same file always gives the
same result.

## Pitfalls

- **Account values instead of returns**: an equity curve has a trend, which the
  checks read as skill: on pure noise the DSR comes out at 1.000 and the SPA
  p-value at 0.000. `audit()` refuses a column when all its values are positive
  with a median above 0.5, or when, from 60 rows on, each value has a
  correlation above 0.75 with the next one. Convert with
  `equity.pct_change().iloc[1:]`. Real returns can look like this too, for
  example yields of a position without price risk, returns over overlapping
  periods, or a series in percent that never has a loss; pass `values="returns"`
  for those.
- **Undercounting `n_trials`**: if you ran 300 variants and only kept the top 20
  return series, pass `n_trials=300` and `sr_variance` from all 300 trial
  Sharpes; `audit()` refuses a subset without it. Omitting discarded trials
  biases DSR upward, and PBO, Reality Check, SPA, and StepM still only see the
  retained returns, so they stay biased toward false positives.
- **Effective-N noise**: the eigenvalue count is corrected for the average
  bias of sample correlations, but with short histories it is still noisy.
  Treat the effective-N DSR as a secondary diagnostic, never as the main
  pass/fail gate.
- **Short samples**: Reality Check, SPA and StepM are asymptotic and reject
  a true null more often than 5% when `T` is small, SPA and StepM much more
  often: in 22 of 100 searches with 50 independent trials and 30 periods.
  [False alarms](false-alarms.md) has the measured rates. When
  `T < SMALL_SAMPLE_T` (the module constant `overfit_audit.report.SMALL_SAMPLE_T`,
  30), `audit()` adds a sentence to the notes saying these p-values are
  unreliable and sets `small_sample_warning` (also in `to_dict()`). It does not
  refuse the input or change any p-value. From 30 up to 120 periods
  (`overfit_audit.report.CAREFUL_BOOTSTRAP_T`) with the default `studentize`,
  the notes and `explain()` end with one sentence instead that names `studentize="resample"`,
  because SPA and StepM still find skill too often there. From 30 periods on, luck passed the
  DSR, SPA and PBO together in fewer than 8 of 100 searches in every case we
  measured. The highest rates came from similar trials with autocorrelated
  returns.
- **Units**: Sharpe ratios are per period. Supply excess returns if a nonzero
  risk-free rate matters for Sharpe, PSR, and DSR.

## References

- Bailey, D. H. and Lopez de Prado, M. (2012). *The Sharpe ratio efficient
  frontier*. Journal of Risk 15(2), 3–44.
- Bailey, D. H. and Lopez de Prado, M. (2014). *The deflated Sharpe ratio:
  correcting for selection bias, backtest overfitting and non-normality*.
  Journal of Portfolio Management 40(5), 94–107.
- Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2017).
  *The probability of backtest overfitting*. Journal of Computational Finance
  20(4), 39–69.
- White, H. (2000). *A reality check for data snooping*. Econometrica 68(5),
  1097–1126.
- Hansen, P. R. (2005). *A test for superior predictive ability*. Journal of
  Business and Economic Statistics 23(4), 365–380.
- Romano, J. P. and Wolf, M. (2005). *Stepwise multiple testing as formalized
  data snooping*. Econometrica 73(4), 1237–1282.
