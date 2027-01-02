# Audit a CSV file from the command line

This page takes you from installing the package to an answer about your own backtest, without
writing Python. The [browser page](https://javadzareei.github.io/overfit-audit/try/) gives the same answer without
installing anything, with the most common options.

> The command is new in 0.6.0. If `overfit-audit` is not found, your version is older: update it with
> `pip install --upgrade overfit-audit`.

## 1. Try it with made-up data

```console
$ overfit-audit example trials.csv
$ overfit-audit audit trials.csv --periods-per-year 252
```

The first command writes 750 days of returns for 40 moving-average rules. They trade a random walk,
so none of them has any skill. The second one audits the best rule. It starts like this:

```text
RESULT: this could be luck.
The best of 40 strategies without any skill would be expected to reach a Sharpe ratio of
about 0.0466 per row (0.74 a year). 'ma_15_130' reached 0.0516 per row (0.82 a year):
above it, but not by enough for 750 rows of data.
```

A Sharpe ratio of 0.82 a year looks decent. Forty tries on noise are enough to find it.

## 2. Prepare your own file

```text
date,fast5_slow50,fast5_slow100,fast10_slow50
2024-01-02,0.0041,0.0000,-0.0012
2024-01-03,-0.0020,0.0035,0.0007
...
```

- One row for each period: day, hour, month. Three rows are the technical minimum; below 30 the answer is
  "too little data", and PBO needs 64. A few hundred rows are a good start. Every period counts, also those without a position (write 0).
- One column for **every variant you tried**, not only the good ones. The first line holds their names.
- Returns, as fractions (`0.0041`) or percent (`0.41`, `0.41%`). The unit does not matter as long as
  it is the same everywhere.
- The date column is optional. Without it, the oldest row comes first. Put it first and call it `date`. Dates can also be
  numbers, such as `20240102` or Unix seconds. A column that looks like dates or row numbers under another name is refused,
  because as a strategy it would win the search: say what it is with `--index-col NAME` or `--all-strategies`.

Account values (an equity curve) work too: add `--values equity` and they are turned into returns.
Without it, the command refuses numbers that look like account values, because the main checks would call
them a triumph. For a running profit that starts at 0, add your starting capital to every value first.

A list of trades does not work directly. Add up the returns of each day first.

## Compare with the market instead of zero

Without `--benchmark`, the Reality Check, SPA and StepM ask whether the rules beat a return of 0.
In a rising market that is a low bar: rules that are in or out at random earn money because the
market rises, and the audit then calls luck an unlikely explanation. The fairer comparison for such
rules is buy-and-hold. Give the market itself as a column of the file, or as a number per period:

```bash
overfit-audit audit trials.csv --benchmark col:market
overfit-audit audit trials.csv --benchmark 0.0008
```

The benchmark column does not count as a strategy, and with `--values equity` it is converted like
the other columns. DSR and PBO use the returns as given, also with a benchmark; a Sharpe-ratio test
of the audited rule against the benchmark series is added when the benchmark is a column. The
of the audited rule against the benchmark series is added when the benchmark is a column. A
constant column such as a cash return works as a benchmark even without `--drop-flat`. The
browser page does not have this option yet; in Python, `audit(returns, benchmark=market)` does the
same thing.

If you use pandas, a table with one equity curve in each column becomes a file like this:

```python
equity.to_csv("trials.csv")   # then: overfit-audit audit trials.csv --values equity
```

## 3. Count your tries

The question behind every number is: how many variants did you try before you picked this one? The
command counts the columns. If you tried more, say so, because each extra try makes a lucky winner
more likely:

| You have | Command |
| --- | --- |
| a file with every variant | `overfit-audit audit trials.csv` |
| only the winner, and it was your only idea | `overfit-audit audit best.csv --n-trials 1` |
| only the winner out of 50 | `overfit-audit audit best.csv --n-trials 50 --sr-variance no-skill` |
| the winner and the variance of all 50 Sharpe ratios | `... --n-trials 50 --sr-variance 0.0016` |

`--sr-variance no-skill` fills in what the file cannot show: how far the Sharpe ratios of all tries lie
apart. It assumes $`1/(T-1)`$ for $`T`$ rows, the variance of an estimated Sharpe ratio when the true one is
zero (Lo 2002). In simulated searches of 2 to 200 variants without skill, fewer than 3% of the winners reached
the 0.95 bar this way, so it is on the strict side. PBO, SPA and StepM need the returns of every variant
and are left out. A file with all of them is always better.

The variance you type has to come from Sharpe ratios **per row**, not per year. To convert, divide the variance
of yearly Sharpe ratios by the number of rows in a year.

## 4. Read the answer

| First line | When |
| --- | --- |
| `this could be luck` | The DSR, the main check, is below 0.95 |
| `the checks disagree, so treat it as unproven` | The DSR is 0.95 or more, but PBO is at least 50% or the SPA p-value at least 0.05 |
| `luck in the search is an unlikely explanation` | Every bar is met |
| `too little data to judge` | Fewer than 30 rows |

The text then shows each check with the usual bar and explains it. The bars are conventions, not laws: 0.94 and
0.95 mean nearly the same.

**None of this predicts or guarantees future results.** In particular:

- Meeting every bar means that luck in the search is an unlikely explanation. It does not mean that the strategy
  will make money: markets change, and costs or limits on trade size may be missing from the backtest.
- Luck still gets through now and then. In 1,200 simulated searches without any skill, 5 met every bar.
- Missing a bar does not prove that a strategy is worthless. A real but small advantage needs years of data
  to stand out.
- The audit sees only the numbers. A backtest that looks into the future passes easily; check the signal
  code with [`overfit_audit.lookahead`](lookahead.md).

## All options

| Option | Meaning |
| --- | --- |
| `--n-trials N` | Variants tried in all, including the ones you threw away. Required when the file has one column |
| `--sr-variance V` | Variance of the per-row Sharpe ratios of all tries, or `no-skill`. Needed when you tried more than the file holds |
| `--selected NAME` | Audit this column instead of the one with the highest Sharpe ratio |
| `--values returns` or `--values equity` | What the numbers are |
| `--index-col NAME` | Name of the date column, if it is not the first one or its name does not say so |
| `--all-strategies` | Count a column as a strategy even when it looks like dates or row numbers, for example an account that rises in every row |
| `--benchmark X` | What the Reality Check, SPA and StepM compare with: a number per period, or `col:NAME` for a column of the file, which then does not count as a strategy (default: 0). DSR and PBO use the returns as given, also with a benchmark. See [below](#compare-with-the-market-instead-of-zero) |
| `--benchmark X` | What the Reality Check, SPA and StepM compare with: a number per period, or `col:NAME` for a column of the file, which then does not count as a strategy (default: 0). DSR and PBO use the returns as given, also with a benchmark. See [Compare with the market instead of zero](#compare-with-the-market-instead-of-zero) |
| `--index-col NAME` | Name of the date column, if it is not the first one |
| `--drop-flat` | Leave out columns that never change, such as variants that never traded |
| `--periods-per-year P` | Also show Sharpe ratios per year: 252 for trading days, 365 for crypto days, 12 for months. If the dates in the file have a very different number of rows a year, a note says so; the yearly figures still use P |
| `--n-boot N`, `--pbo-blocks N`, `--seed N` | As in [`audit()`](report.md) |
| `--studentize resample` | Makes SPA and StepM more careful in short histories, at about twice their run time; as `studentize` in [`audit()`](report.md) |
| `--markdown` | The table with all numbers |
| `--json` | Every result, the same as `AuditReport.to_dict()` |
| `--strict` | End with PASS or FAIL and exit code 0 or 1, see [the next section](#pass-or-fail-for-scripts-and-ci) |

Large files take time: 1,000 variants with 1,250 rows took about half a minute on one processor. Most of it goes into
the bootstrap, so `--n-boot 500` helps for a first look. Below 1,000 draws the output says
that the StepM result is noisy. Use the default for the final answer.

`-` as the file name reads standard input. Without `--strict`, the exit code is 0 when the audit ran, whatever it found,
and 2 when nothing was audited. A reader such as `head` that closes the output pipe early does not change it.

## Pass or fail for scripts and CI

> `--strict` is new in 0.7.0. Older versions stop with `unrecognized arguments: --strict`.

With `--strict` the last line, on standard error, is the result, and the exit code follows it:

```console
$ overfit-audit audit trials.csv --strict
...
overfit-audit: FAIL: DSR 0.55 is below 0.95; PBO 0.780 is not below 0.5; SPA p-value 0.3675 is not below 0.05
$ echo $?
1
```

| Exit code | Meaning |
| --- | --- |
| 0 | The audit ran. With `--strict`: every bar was met |
| 1 | `--strict`, and at least one bar was missed |
| 2 | Nothing was audited: a wrong option, or a file that cannot be read or used |

The bars are those of the text above, and you can move them:

| Option | Fails when | Default |
| --- | --- | --- |
| `--min-dsr X` | the DSR is below X | 0.95 |
| `--max-pbo X` | the PBO is X or more | 0.5 |
| `--max-spa-p X` | the SPA p-value is X or more | 0.05 |
| `--max-rc-p X` | the p-value of White's Reality Check is X or more | not checked |
| `--allow-skipped-pbo` | | A PBO that was skipped fails: for lack of rows, or because a variant is constant in one half |
| `--allow-small-sample` | | Fewer than 30 rows fail |

When the file does not hold every variant you tried, only the DSR decides, because the other checks would look better
than they should. Asking for one of them by name is then an error. The text keeps the usual bars also when you
move them. `--json` adds `"gate": {"strict": true, "passed": false, "reasons": [...]}`.

Two shortcuts would let luck pass, so `--strict` refuses them with exit code 2: fewer than 200 bootstrap draws (10
divided by the p-value bar, if you move it), and `--sr-variance 0`.

PASS means that the bars were met. It does not say that a strategy will make money. And if you change the strategy
until the check passes, every attempt is one more try: count it in `--n-trials`.

[report.md](report.md#run-the-audit-in-ci) has an example for GitHub Actions.

## What the command changes in your file's numbers

Nothing without saying so. It accepts these differences and names them above the result: rows that start with the
newest date, percent signs, one empty first row (as `pct_change()` leaves it) and account values with
`--values equity`. It also reads files with semicolons or tabs, and decimal commas in them. It refuses gaps, text,
repeated dates, rows out of order, a missing first line and columns that never change, and says what to fix.
For a text error in a strategy column, the message shows the first value that cannot be read as a number,
if there is one.

A date such as `03/04/2024` can mean two days. The command takes the reading that puts your rows in order. Dates
that start with the year, such as `2024-04-03`, have only one reading.

## The same from Python

```python
import pandas as pd
from overfit_audit import audit

returns = pd.read_csv("trials.csv", index_col=0)
print(audit(returns).explain(periods_per_year=252))
```

## Reference

- Lo, A. W. (2002). *The statistics of Sharpe ratios*. Financial Analysts Journal 58(4), 36–52.
