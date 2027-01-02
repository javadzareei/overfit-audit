# Freqtrade fixtures

Provenance of the files in this folder.

## Written by the tagged 2026.11 release (2026-12-29)

Two files were produced by running the released Freqtrade `2026.11`
(`freqtrade --version` -> `freqtrade 2026.11`, installed from PyPI) on synthetic
1-day candles for two pairs (`XRP/USDT`, `ETH/USDT`), with a small trend strategy
(`SyntheticTrend`, EMA cross with RSI gates and hyperopt buy/sell spaces):

- `backtest-result-2026-12-29_01-19-42.zip` — the full backtest export, written
  by `freqtrade backtesting --timeframe 1d --timerange 20240201- --export trades`
  (13 closed trades, `starting_balance` 1000 USDT, `final_balance`
  929.50917708 USDT, `profit_total` -0.07049082292).
- `strategy_SyntheticTrend_2026-12-29_01-20-02.fthypt` — the hyperopt results
  file written by
  `freqtrade hyperopt --hyperopt-loss SharpeHyperOptLoss --epochs 15 -j 2`
  over the same data. Every line carries `fthypt_fileversion: 2` plus the
  `params_not_optimized` and `results_explanation` fields the release adds.

`tests/test_freqtrade.py` reads both files: it checks the trade table against
the export's own totals and, through `daily_returns`, that compounding the
realised daily returns recovers `final_balance` and `profit_total` exactly.

## Hand-built fixtures (not release output)

`backtest-result-2026-01-15_00-00-00.json`, `backtest-result-2026-01-15_00-00-00.zip`
and `strategy_SyntheticTrend_2026-01-15_00-00-00.fthypt` are hand-written files in
the documented output format, with round-number trades so the unit tests can assert
hand-computed values. They were checked against Freqtrade `develop`,
version `2026.11-dev`, commit `fffb57865e6030b7f5154dbea1f35ac2d2d23b98`, and against
the released `2026.11` source: `_save_result` stamps `fthypt_fileversion: 2`, and the
release's epoch record adds `params_not_optimized` and `results_explanation`, which
`load_hyperopt` ignores (it reads a fixed subset of keys).

If a future release bumps `fthypt_fileversion` beyond 2, `load_hyperopt` warns on the
unknown version (`test_load_hyperopt_unknown_version_warns_once_and_loads` covers this).
