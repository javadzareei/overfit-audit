# Upgrade plan: auditing eval scores — LLM evaluation, machine learning and Optuna

Status: design note, revised on 2026-12-30 after a statistical review of the first version. No
code yet; when code follows, it follows this text. The question it answers:
when the "trials" are prompts, model configurations or hyperparameter settings scored on test items
instead of trading strategies scored on market days, which of the existing checks still mean what
they say, and what the input has to look like for them to work.

## Why

So far overfit-audit assumes one shape: rows are periods of a time series and columns are strategies,
so the rows have an order that matters. Users are already applying the tool to data without that
order — an early user ran the SPA test on football forecasts, where the rows are matches, not
market days, and the same question comes up for prompt variants scored on a test set and for
hyperparameter searches. Two papers describe the same failure from the outside: overtuning in
hyperparameter optimization (Schneider, Bischl and Feurer, [arXiv:2506.19540](https://arxiv.org/abs/2506.19540))
shows that picking the configuration with the best validation score can overfit the validation set
itself, and stronger random baselines for in-context learning (Yauney and Mimno,
[arXiv:2404.13020](https://arxiv.org/abs/2404.13020)) show that with small test sets and heavy
prompt selection, more than 20% of the results that beat the usual random baseline do not beat the
expected *best of many* random guesses — which is exactly the question the deflated Sharpe ratio
asks about trading. The tool can answer these questions, but only with the right resampling.

## The two data shapes

**A. Scores of test items by variants.** A table with one row per test item and one column per
variant (prompt, model, configuration), each cell a score. Example: 200 test questions × 8 prompt
variants, accuracy 0 or 1, or a numeric score. This is the shape the football forecasts came in.

**B. Studies with one value per trial.** An optimizer such as Optuna has tried 100 configurations
and recorded one number per trial — the validation score. That is a summary, not data: the audit
cannot see how noisy each trial's score was.

## Which checks apply to which shape

| Check | Shape A (items × variants) | Shape B (one score per trial) |
|---|---|---|
| Deflated Sharpe ratio (DSR) | Applies with resampling, after turning per-item differences to a baseline into a per-item "return" the winner beats — the same differences must feed the Sharpe ratio behind the DSR. The expected best-of-N under the null (the idea of arXiv:2404.13020) is the same computation | Not without the trial-level spread. One number per trial cannot say whether the winner's edge is bigger than its own noise |
| PBO (probability of backtest overfitting) | Applies: split the *items*, not time — with groups in the data, split the *groups* (one row per group first). The winner on one half of the rows is scored on the other half. CSCV cuts the rows into contiguous blocks, so the order of the rows matters — see the PBO section | Applies in a summary form if the optimizer logs per-trial scores on held-out folds, otherwise no |
| SPA (Hansen's test) | Applies with the resampling below, **on per-item differences to a baseline**: pass the baseline's score on the same item as the benchmark series. A null benchmark of 0 is wrong for raw scores — with eight variants of equal skill and yes/no scores on 200 items, SPA against 0 rejects in 100% of 400 simulated searches, and on the per-item differences in 4% of them (n_boot 1000, mean_block 1) | **Does not** apply to one number per trial. Hansen's test needs a distribution of differentials per trial; give it per-fold or per-item values for every configuration, and it works as designed |
| StepM | Same conditions as SPA | Same |

The general rule: every test here is a test of *a winner among N tries against noise*, and the
noise must be visible. Time-series order is one way noise is structured; unordered test items are
another, and a single summary score hides it completely.

## Resampling: plain bootstrap, block length 1, on independent units

The stationary bootstrap exists to carry serial dependence from row to row. Test rows are
exchangeable only if they are independent units — and they are not automatically. Questions from
one source, matches of one matchday, prompts scored on one topic come in groups that share luck:
with 40 topics of 5 items each, where each topic happens to favour some variants and disfavour
others (no variant better on average), resampling the single items rejects the null in 31% of 200
simulated searches, one row per topic in 9% of them. The rule is two steps:

- **Average first.** Items that belong together are reduced to one row per group (their mean, or
  another agreed summary) before any test; the test then runs on the groups.
- **Then block length 1.** On those rows, resample with replacement and set the mean block length
  to 1; do not estimate one from the data. Anything longer imports dependence that is not there.

For shape A the code should:

- resample rows with replacement, all columns together, as today;
- accept a grouping of the rows and reduce it to one row per group before the test;
- set the block length to 1 and not estimate one from the data;
- label this in the report, so a user who does have ordered rows (streamed forecasts over a season,
  for instance) can still choose the time-series bootstrap and see that the choice was theirs.

What this changes in practice: `audit()` gains a way to say "rows are exchangeable" (a flag or a
separate entry point), and the docs of `mean_block` say when to pass 1 on purpose.

## PBO needs whole groups, and a random order of the groups

`cscv()` cuts the rows into contiguous blocks, so the order of the rows is part of the answer.
What the rows are decides what the answer means. With rows sorted by topic (topic-by-variant
effects of standard deviation 0.3 on top of item noise of 0.2, eight variants, no variant better
on average), a rerun of the example below gave a mean PBO near 0.5 over 60 simulated searches —
the honest answer, because the IS winner is judged on other topics and has no real skill. But the
same data with the *items* shuffled gave a mean PBO of 0.16 to 0.18: shuffling puts every topic
on both sides of the split, so the topics' shared luck looks like skill on both sides and the
PBO collapses while the winner stays a coin flip on new topics (43 to 55 % below the median).
The sorted order does not inflate PBO; the shuffled one hides the problem.

Before running PBO on shape A:

- **Groups in the data:** average the items to one row per group first — the same average-first
  rule as in the resampling section above — then put the *groups* in a random order with a
  recorded seed.
- **Items that really are independent:** shuffle the items with a recorded seed.
- **Few groups:** four topics cannot answer the question. The report should say so instead of
  printing a small number.

And say in the report which of the three was done.

## What one score per trial needs before it is enough

For Optuna studies the study has to log more than the best value: per-fold scores for each
configuration, or the per-item values behind each trial's mean. Both are cheap to record and are
the standard way to report an HPO result honestly. The adapter can then reshape shape B into shape
A (folds or items × configurations) and everything above applies. The audit's answer for a study
that saved only one number per trial should be a clear refusal, not a report: "one value per trial;
log per-fold or per-item scores and run again."

## Non-goals

- No new statistics in this step. DSR, PBO, SPA and StepM stay as they are; this is input shape,
  resampling and refusal messages.
- No Optuna dependency. The adapter reads a study's dumped records or a DataFrame; Optuna itself
  stays optional.
- No claim about generalization of the chosen model beyond what the tests already say.

## References

- Hansen, P. R. (2005), "A test for superior predictive ability", *Journal of Business &
  Economic Statistics* 23(4) — the SPA test.
- Schneider, L., Bischl, B. and Feurer, M. (2025), "Overtuning in Hyperparameter Optimization",
  [arXiv:2506.19540](https://arxiv.org/abs/2506.19540).
- Yauney, G. and Mimno, D. (2024), "Stronger Random Baselines for In-Context Learning",
  [arXiv:2404.13020](https://arxiv.org/abs/2404.13020).
- Politis, D. N. and Romano, J. P. (1994), "The stationary bootstrap" — the resampling behind the
  current SPA implementation.
