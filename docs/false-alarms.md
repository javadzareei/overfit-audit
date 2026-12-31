# How often the checks call luck a discovery

A check with a bar of 5 % should be fooled by pure luck in about 5 of 100 searches. Theory promises that for long
histories. This page shows what `audit()` really does with short and long ones.

Each cell below is the result of 4,000 simulated searches, 240,000 in total, with overfit-audit 0.7.0. No variant has
any skill: its true mean return is zero. So everything that passes is a false alarm. A rate near 5 % is known to about
0.7 percentage points, one near 30 % to about 1.5 (95 % intervals).

The simulated returns are of six kinds: independent normal returns; variants of one idea, where every pair has a
correlation of 0.8; fat tails (Student t with 5 degrees of freedom); calm and wild phases (GARCH); returns that repeat
a fifth of the one before (autocorrelation 0.2), as with positions held over several periods or stale prices; and
variants of one idea that are both similar and autocorrelated. `T` is the number of periods. The bootstrap tests drew
1,000 resamples; `audit()` draws 2,000 unless you say otherwise.

## All checks together

This is how often luck passed all three bars at once: a deflated Sharpe ratio (DSR) of at least 0.95, a SPA p-value
below 0.05, and a PBO below 0.50 where `T` is long enough for one (from 64 periods on).

| Returns | Variants | T = 30 | T = 60 | T = 120 | T = 250 | T = 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| Independent, normal | 5 | 0.2 % | 0.1 % | 0.1 % | 0.1 % | 0.1 % |
| | 50 | 0.3 % | 0.2 % | 0.1 % | 0.0 % | 0.1 % |
| Similar variants | 5 | 3.8 % | 3.4 % | 1.6 % | 1.5 % | 2.0 % |
| | 50 | 3.6 % | 3.9 % | 2.1 % | 2.2 % | 2.1 % |
| Fat tails | 5 | 0.4 % | 0.1 % | 0.2 % | 0.2 % | 0.1 % |
| | 50 | 0.3 % | 0.2 % | 0.2 % | 0.1 % | 0.1 % |
| Calm and wild phases | 5 | 0.3 % | 0.0 % | 0.2 % | 0.1 % | 0.1 % |
| | 50 | 0.2 % | 0.3 % | 0.2 % | 0.1 % | 0.1 % |
| Autocorrelation 0.2 | 5 | 0.8 % | 0.7 % | 0.5 % | 0.4 % | 0.6 % |
| | 50 | 0.7 % | 0.6 % | 0.5 % | 0.4 % | 0.4 % |
| Similar, autocorrelated | 5 | 7.0 % | 6.9 % | 2.9 % | 2.8 % | 2.9 % |
| | 50 | 6.7 % | 6.7 % | 4.5 % | 4.3 % | 3.3 % |

Luck passed in fewer than 8 of 100 searches in every case. In five of the six markets it stayed below 5 %.

**The hard case is one idea in several similar variants whose returns are autocorrelated**, for example because
positions are held for some periods. There luck passed in about 7 of 100 searches with 30 and 60 periods. The DSR alone
lets through 6 to 8 of 100 in that market at every length, and at most 4.3 in the others. It does not correct for
autocorrelation, and with similar variants it finds little search to discount. From 120 periods on, the PBO keeps the
total below 5 %.

When the variants have little in common, the DSR is much stricter than its bar says. The price of that is measured
[below](#how-often-real-skill-is-missed): how often real skill is missed.

## SPA and StepM

The SPA test (the consistent p-value) at 5 %. StepM uses the same statistic and differs by at most 1.3 points.

| Returns | Variants | T = 30 | T = 60 | T = 120 | T = 250 | T = 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| Independent, normal | 5 | 10.2 % | 7.6 % | 6.7 % | 5.6 % | 4.7 % |
| | 50 | 22.0 % | 10.8 % | 7.3 % | 6.7 % | 5.8 % |
| Similar variants | 5 | 8.6 % | 6.4 % | 5.2 % | 5.1 % | 5.1 % |
| | 50 | 11.2 % | 7.8 % | 5.9 % | 5.0 % | 5.4 % |
| Fat tails | 5 | 10.4 % | 6.9 % | 5.2 % | 5.2 % | 5.3 % |
| | 50 | 17.0 % | 8.8 % | 5.7 % | 4.9 % | 5.3 % |
| Calm and wild phases | 5 | 11.0 % | 7.6 % | 6.2 % | 5.9 % | 4.7 % |
| | 50 | 22.1 % | 10.9 % | 7.2 % | 6.1 % | 5.3 % |
| Autocorrelation 0.2 | 5 | 17.1 % | 15.2 % | 12.3 % | 8.6 % | 7.3 % |
| | 50 | 42.0 % | 27.4 % | 18.3 % | 13.8 % | 9.3 % |
| Similar, autocorrelated | 5 | 12.8 % | 10.1 % | 8.9 % | 6.9 % | 6.2 % |
| | 50 | 16.7 % | 12.8 % | 9.8 % | 8.4 % | 5.8 % |

**On its own, a small SPA p-value or a StepM discovery is weak evidence** when the history is short, the search is wide
or the returns are autocorrelated. With independent returns, 50 variants need about 250 periods before the rate comes
near 5 %. With autocorrelated returns 1,000 periods are not enough. [There is an option](#studentize-every-resample) that
repairs most of this.

## Reality Check

| Returns | Variants | T = 30 | T = 60 | T = 120 | T = 250 | T = 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| Independent, normal | 5 | 6.2 % | 5.8 % | 5.6 % | 5.0 % | 4.5 % |
| | 50 | 4.7 % | 4.3 % | 4.7 % | 5.1 % | 5.8 % |
| Similar variants | 5 | 7.0 % | 6.0 % | 5.1 % | 5.2 % | 5.2 % |
| | 50 | 7.3 % | 6.0 % | 5.1 % | 5.0 % | 5.0 % |
| Fat tails | 5 | 6.9 % | 5.1 % | 4.7 % | 4.8 % | 5.1 % |
| | 50 | 3.4 % | 2.6 % | 3.2 % | 4.2 % | 5.0 % |
| Calm and wild phases | 5 | 6.9 % | 5.9 % | 5.3 % | 5.8 % | 4.9 % |
| | 50 | 6.2 % | 5.7 % | 5.1 % | 4.8 % | 4.9 % |
| Autocorrelation 0.2 | 5 | 11.8 % | 11.1 % | 10.5 % | 7.8 % | 6.5 % |
| | 50 | 12.4 % | 12.2 % | 11.0 % | 8.5 % | 7.3 % |
| Similar, autocorrelated | 5 | 10.8 % | 9.7 % | 8.3 % | 6.8 % | 6.4 % |
| | 50 | 11.8 % | 10.3 % | 8.8 % | 7.5 % | 5.5 % |

White's Reality Check keeps its promise better in short histories, because it does not divide by an estimated standard
deviation. It is too generous with autocorrelated returns as well.

## Longer blocks raise more false alarms

It is tempting to set a longer `mean_block` to be on the safe side. In short histories that does the opposite, above
all for SPA and StepM: with few blocks in the sample, the estimated standard deviation comes out too small. This is the
SPA test at 5 % with the automatic length and with 5, 10 and 20 periods (2,000 searches per cell):

| Returns | T | Variants | automatic | 5 | 10 | 20 |
| --- | --- | --- | --- | --- | --- | --- |
| Independent, normal | 60 | 5 | 7.6 % | 12.0 % | 19.1 % | 27.5 % |
| Independent, normal | 60 | 50 | 9.8 % | 25.7 % | 48.2 % | 74.5 % |
| Independent, normal | 250 | 5 | 5.0 % | 6.4 % | 8.3 % | 11.6 % |
| Independent, normal | 250 | 50 | 7.0 % | 10.2 % | 16.2 % | 27.9 % |
| Autocorrelation 0.2 | 60 | 5 | 14.4 % | 15.2 % | 21.3 % | 30.6 % |
| Autocorrelation 0.2 | 60 | 50 | 26.6 % | 37.8 % | 58.6 % | 79.7 % |
| Autocorrelation 0.2 | 250 | 5 | 8.6 % | 8.1 % | 9.1 % | 12.6 % |
| Autocorrelation 0.2 | 250 | 50 | 15.2 % | 14.8 % | 19.7 % | 30.3 % |

The Reality Check moves less. With 250 autocorrelated periods, 50 variants and a block of 10 it came down from 9.7 % to
6.9 %. With 60 periods and a block of 20 it was between 16 % and 20 % in all four cases. So leave `mean_block` alone
unless the history holds many blocks of the length you want.

## Studentize every resample

`spa(returns, studentize="resample")` and `stepm(returns, studentize="resample")` estimate the standard deviations again
in every resample ([how it works](bootstrap.md#studentize-every-resample)). That repairs most of the damage. The SPA test
at 5 % again, now with this option (2,000 searches per cell):

| Returns | Variants | T = 30 | T = 60 | T = 120 | T = 250 |
| --- | --- | --- | --- | --- | --- |
| Independent, normal | 5 | 5.5 % | 5.9 % | 5.8 % | 4.6 % |
| | 50 | 4.2 % | 4.8 % | 5.1 % | 5.5 % |
| Similar variants | 5 | 7.2 % | 5.0 % | 5.1 % | 4.5 % |
| | 50 | 6.2 % | 6.2 % | 5.8 % | 4.7 % |
| Fat tails | 5 | 6.2 % | 6.1 % | 4.8 % | 5.2 % |
| | 50 | 3.5 % | 3.5 % | 4.3 % | 4.8 % |
| Calm and wild phases | 5 | 7.1 % | 6.0 % | 5.8 % | 5.7 % |
| | 50 | 4.3 % | 5.1 % | 5.0 % | 4.7 % |
| Autocorrelation 0.2 | 5 | 10.0 % | 9.8 % | 8.2 % | 6.2 % |
| | 50 | 9.4 % | 9.9 % | 8.3 % | 7.5 % |
| Similar, autocorrelated | 5 | 8.3 % | 7.9 % | 7.0 % | 5.3 % |
| | 50 | 8.7 % | 8.8 % | 6.3 % | 6.2 % |

Without autocorrelation the rate stays between 3.5 % and 7.2 %. The default reaches 22.6 % on the same data. With
autocorrelated returns it is still too high, but at most 10 %, where the default reaches 41.7 %. With 1,000
autocorrelated periods and 50 variants it is 6.3 % instead of 9.2 % (1,000 searches), and with independent returns
nothing changes there.

What does it cost? In a second round one variant had real skill, with a mean of four standard errors. Without
autocorrelation the default found it in 81 to 99 of 100 searches. From 120 periods on the option finds it at most 3 of
100 searches less often. With 30 periods and 50 variants it finds 68 to 90 of 100 instead of 87 to 96; a part of that gap
is the false alarms that the default adds. With autocorrelated returns the loss is larger. The worst case we measured is
55 instead of 86 of 100, with 30 periods and 50 variants. With 120 periods it is still 62 instead of 74.

## How often real skill is missed

The tables above only count false alarms. This one counts the other mistake: a variant with real skill that the audit
does not notice. Each search has 50 variants. One of them has a true Sharpe ratio of 1, 1.5, 2 or 3 a year, the 49
others have none. The search picks the variant with the highest Sharpe ratio, as a person would, and the DSR deflates it
for all 50. A cell shows how often the skilled variant was picked and reached a DSR of 0.95, out of 5,000 searches, in
the same six markets. `T` is the number of trading days, so 250 is a year and 2,500 ten years. In the two autocorrelated
markets the number in the second column is the daily Sharpe ratio times the square root of 252. Their returns repeat, so
the Sharpe ratio of a whole year is lower there: about 0.82, 1.22, 1.63 and 2.45 for the rows 1, 1.5, 2 and 3. A rate
near 50 % is known to about 1.4 percentage points.

| Returns | True Sharpe ratio, a year | T = 250 | T = 1250 | T = 2500 |
| --- | --- | --- | --- | --- |
| Independent, normal | 1 | 0.1 % | 2.8 % | 15.0 % |
|  | 1.5 | 0.5 % | 19.9 % | 68.2 % |
|  | 2 | 1.2 % | 58.3 % | 97.7 % |
|  | 3 | 10.8 % | 99.0 % | 100.0 % |
| Similar variants | 1 | 3.6 % | 24.8 % | 54.6 % |
|  | 1.5 | 9.9 % | 60.1 % | 91.3 % |
|  | 2 | 19.4 % | 86.8 % | 99.4 % |
|  | 3 | 48.3 % | 99.7 % | 100.0 % |
| Fat tails | 1 | 0.2 % | 3.0 % | 14.4 % |
|  | 1.5 | 0.6 % | 19.5 % | 67.8 % |
|  | 2 | 2.0 % | 58.2 % | 97.4 % |
|  | 3 | 12.0 % | 98.6 % | 100.0 % |
| Calm and wild phases | 1 | 0.1 % | 2.9 % | 16.6 % |
|  | 1.5 | 0.7 % | 22.5 % | 69.6 % |
|  | 2 | 2.9 % | 59.9 % | 96.2 % |
|  | 3 | 19.9 % | 96.9 % | 100.0 % |
| Autocorrelation 0.2 | 1 | 0.1 % | 2.2 % | 9.7 % |
|  | 1.5 | 0.5 % | 13.0 % | 49.7 % |
|  | 2 | 1.3 % | 40.0 % | 90.0 % |
|  | 3 | 7.2 % | 92.8 % | 100.0 % |
| Similar, autocorrelated | 1 | 3.6 % | 23.8 % | 47.4 % |
|  | 1.5 | 9.6 % | 52.8 % | 83.5 % |
|  | 2 | 18.2 % | 78.4 % | 97.5 % |
|  | 3 | 42.6 % | 98.3 % | 100.0 % |

**With a year of daily data and 50 variants, a real edge is mostly missed.** Even a true Sharpe ratio of 3 a year,
far better than most strategies, passed in only 7 to 20 of 100 searches when the variants have little in common, and in
fewer than half when they are variants of one idea. A report that says "looks like luck" for such a table says more about
the length of the data than about the strategy. With five years a Sharpe ratio of 2 is found in about six searches of
ten when the variants have little in common and the returns do not repeat, with ten years in at least nine of ten in
every market.

**Variants of one idea are found more easily.** When the variants move together, the spread between their Sharpe ratios
is small, so the DSR finds less search to discount and its bar is lower. The same lower bar is why luck passes the DSR
more often there (above). Autocorrelated returns are the hardest case for finding skill, partly because their yearly
Sharpe ratio is lower than the row says: with five years a Sharpe ratio of 2 was found in four searches of ten.

Two cautions. Only the DSR is counted here; SPA and PBO were not part of this study, and requiring all three bars can
only lower the rates. And the rates hold for these simulated markets with exactly one good variant: they show how much a
table of this size can tell, not how good any real strategy is. With no skill at all the DSR passed in 0.0 % to 7.9 % of
these searches, close to the rates of the DSR alone on this page.

## One check is not enough

- The probabilistic Sharpe ratio ignores the search. The best of 5 variants without skill passed 0.95 in 11 to 39 of 100
  searches, the best of 50 in 23 to 99.
- PBO below 0.50 is no proof either. Without skill it happened in 33 to 58 of 100 searches, as one would expect from a
  measure that is centred near one half. A high PBO is a warning; a PBO just below one half says little.

## Repeat it

[benchmarks/false_alarms.py](https://github.com/javadzareei/overfit-audit/blob/main/benchmarks/false_alarms.py) runs the study with fixed seeds, and
[benchmarks/false_alarms.json](https://github.com/javadzareei/overfit-audit/blob/main/benchmarks/false_alarms.json) holds all rates with their intervals. The two
comparisons and the power study (benchmarks/missed_skill.json) are in the files next to it. The power study took about
10 minutes of processor time.

```bash
python benchmarks/false_alarms.py --samples 200            # some minutes on one computer
python benchmarks/false_alarms.py --samples 200 --blocks   # the comparison of block lengths
python benchmarks/false_alarms.py --samples 200 --studentize   # the default against the option
python benchmarks/false_alarms.py --samples 5000 --power   # how often real skill is missed
```

All 4,000 samples took about 12 hours of processor time. Most of them ran on 40 rented machines with
[benchmarks/false_alarms_modal.py](https://github.com/javadzareei/overfit-audit/blob/main/benchmarks/false_alarms_modal.py), the last market on ordinary computers.
