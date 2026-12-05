"""Quick start: audit a 200-variant moving-average search on zero-drift GBM prices.

Generates synthetic daily returns with no true skill, evaluates 200 trailing
moving-average crossover rules without look-ahead, and runs ``overfit_audit.audit``
to show how selection bias looks across PSR, DSR, PBO, Reality Check, SPA, and
StepM.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from overfit_audit import audit, nulls


def build_ma_trials(
    n_obs: int = 1200,
    seed: int = 0,
) -> pd.DataFrame:
    """Return a DataFrame of 200 moving-average crossover trial return series."""
    asset_returns = nulls.gbm(n_obs=n_obs, mu=0.0, sigma=0.01, seed=seed)
    prices = pd.Series(np.cumprod(1.0 + asset_returns))

    fast_windows = list(range(5, 45, 2))   # 20 fast windows
    slow_windows = list(range(50, 250, 20))  # 10 slow windows -> 200 variants
    warmup = max(slow_windows)

    fast_mas = {w: prices.rolling(w).mean().to_numpy() for w in fast_windows}
    slow_mas = {w: prices.rolling(w).mean().to_numpy() for w in slow_windows}

    columns: dict[str, np.ndarray] = {}
    for fast in fast_windows:
        f_ma = fast_mas[fast]
        for slow in slow_windows:
            s_ma = slow_mas[slow]
            # Position for period t uses moving averages known at close of t - 1.
            position = np.where(f_ma[warmup - 1 : -1] > s_ma[warmup - 1 : -1], 1.0, -1.0)
            columns[f"ma_{fast}_{slow}"] = position * asset_returns[warmup:]

    return pd.DataFrame(columns)


def main() -> None:
    trial_returns = build_ma_trials()
    report = audit(trial_returns, n_boot=2000, pbo_blocks=16, seed=0)
    print(report.to_markdown())


if __name__ == "__main__":
    main()
