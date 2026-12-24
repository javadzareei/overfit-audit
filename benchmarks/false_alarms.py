"""How often does each check of ``audit`` call pure luck a discovery?

Every simulated trial has a true mean return of zero, so each check that passes is a false alarm.
A check with a bar of 5% should pass in about 5% of the samples. A small version for one computer:

    python benchmarks/false_alarms.py --samples 200

``benchmarks/false_alarms_modal.py`` runs the full grid on many machines. With ``--blocks`` the
script compares block lengths for the Reality Check and the SPA test instead, and with
``--studentize`` the two ways to divide the resampled means of the SPA test.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binomtest

from overfit_audit import __version__, audit
from overfit_audit.bootstrap import reality_check, spa

N_OBS = (30, 60, 120, 250, 1000)
N_TRIALS = (5, 50)
VOLATILITY = 0.01
P_BAR, DSR_BAR, PBO_BAR = 0.05, 0.95, 0.50
BLOCKS = (None, 5.0, 10.0, 20.0)  # None: the automatic length

_Market = Callable[[np.random.Generator, int, int], np.ndarray]


def independent(rng: np.random.Generator, n_obs: int, n_trials: int) -> np.ndarray:
    """Independent normal returns: the textbook case."""
    return rng.standard_normal((n_obs, n_trials))


def similar(rng: np.random.Generator, n_obs: int, n_trials: int) -> np.ndarray:
    """Variants of one idea: every pair of trials has a correlation of 0.8."""
    common = rng.standard_normal((n_obs, 1))
    return np.sqrt(0.8) * common + np.sqrt(0.2) * rng.standard_normal((n_obs, n_trials))


def fat_tails(rng: np.random.Generator, n_obs: int, n_trials: int) -> np.ndarray:
    """Student t returns with 5 degrees of freedom: rare large days."""
    return rng.standard_t(5, (n_obs, n_trials)) / np.sqrt(5 / 3)


def _recursion(
    rng: np.random.Generator,
    n_obs: int,
    n_trials: int,
    step: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    burn = 300
    shocks = rng.standard_normal((n_obs + burn, n_trials))
    out = np.empty_like(shocks)
    previous = np.zeros(n_trials)
    for t, shock in enumerate(shocks):
        previous = step(previous, shock)
        out[t] = previous
    return out[burn:]


def volatile_phases(rng: np.random.Generator, n_obs: int, n_trials: int) -> np.ndarray:
    """GARCH(1,1) returns: calm and wild phases (0.10 and 0.88, average variance 1)."""
    variance = np.ones(n_trials)

    def step(previous: np.ndarray, shock: np.ndarray) -> np.ndarray:
        variance[:] = 0.02 + 0.10 * previous**2 + 0.88 * variance
        return np.sqrt(variance) * shock

    return _recursion(rng, n_obs, n_trials, step)


def momentum(rng: np.random.Generator, n_obs: int, n_trials: int) -> np.ndarray:
    """Each return repeats a fifth of the one before, as with overlapping or stale prices."""

    def step(previous: np.ndarray, shock: np.ndarray) -> np.ndarray:
        return 0.2 * previous + np.sqrt(0.96) * shock

    return _recursion(rng, n_obs, n_trials, step)


def similar_momentum(rng: np.random.Generator, n_obs: int, n_trials: int) -> np.ndarray:
    """Variants of one idea whose returns also repeat a fifth of the one before."""
    common = momentum(rng, n_obs, 1)
    return np.sqrt(0.8) * common + np.sqrt(0.2) * momentum(rng, n_obs, n_trials)


# The position of a market is part of its seeds, so a new one goes to the end.
MARKETS: dict[str, _Market] = {
    f.__name__: f
    for f in (independent, similar, fat_tails, volatile_phases, momentum, similar_momentum)
}


def _returns(
    market: str, n_obs: int, n_trials: int, sample: int
) -> tuple[np.ndarray, np.random.Generator]:
    key = (list(MARKETS).index(market), n_obs, n_trials, sample)
    rng = np.random.default_rng(np.random.SeedSequence(20261224, spawn_key=key))
    return VOLATILITY * MARKETS[market](rng, n_obs, n_trials), rng


def count(
    market: str, n_obs: int, n_trials: int, samples: Iterable[int], n_boot: int = 1000
) -> Counter[str]:
    """Count the false alarms of each check. The number of a sample is its seed."""
    hits: Counter[str] = Counter()
    for sample in samples:
        returns, rng = _returns(market, n_obs, n_trials, sample)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = audit(returns, n_boot=n_boot, seed=rng, values="returns")
        dsr = report.dsr.probability >= DSR_BAR
        spa = report.spa.p_consistent < P_BAR
        pbo = report.pbo is not None and report.pbo.pbo < PBO_BAR
        hits.update(
            {
                "samples": 1,
                "psr": report.psr >= DSR_BAR,
                "dsr": dsr,
                "reality_check": report.reality_check.p_value < P_BAR,
                "spa": spa,
                "stepm": bool(report.stepm.superior_trials),
                "pbo_samples": report.pbo is not None,
                "pbo": pbo,
                "all": dsr and spa and (pbo or report.pbo is None),
            }
        )
    return hits


def count_blocks(
    job: tuple[tuple[str, int, int], range],
) -> tuple[tuple[str, int, int], Counter[str]]:
    """Count the false alarms of two tests for each block length in ``BLOCKS``."""
    cell, samples = job
    hits: Counter[str] = Counter(samples=len(samples))
    for sample in samples:
        returns, _ = _returns(*cell, sample)
        for block in BLOCKS:
            name = "auto" if block is None else f"{block:g}"
            options = {"n_boot": 1000, "mean_block": block, "seed": sample}
            hits[f"reality_check, {name}"] += reality_check(returns, **options).p_value < P_BAR
            hits[f"spa, {name}"] += spa(returns, **options).p_consistent < P_BAR
    return cell, hits


def count_studentize(
    job: tuple[tuple[str, int, int], range],
) -> tuple[tuple[str, int, int], Counter[str]]:
    """Count how often the SPA test passes without skill, and with skill in one of the trials.

    The skilled trial has a mean of four standard errors: a t statistic of 4 on average.
    """
    cell, samples = job
    hits: Counter[str] = Counter(samples=len(samples))
    for sample in samples:
        returns, _ = _returns(*cell, sample)
        skilled = returns.copy()
        skilled[:, 0] += 4.0 * VOLATILITY / np.sqrt(cell[1])
        for kind in ("sample", "resample"):
            options = {"n_boot": 1000, "seed": sample, "studentize": kind}
            hits[f"{kind}, luck"] += spa(returns, **options).p_consistent < P_BAR
            hits[f"{kind}, skill"] += spa(skilled, **options).p_consistent < P_BAR
    return cell, hits


def grid() -> list[tuple[str, int, int]]:
    """Return every combination of market, length and number of trials."""
    return list(itertools.product(MARKETS, N_OBS, N_TRIALS))


def summary(cell: tuple[str, int, int], hits: Counter[str]) -> dict[str, object]:
    """Turn the counts of one combination into rates with exact 95% intervals."""
    row: dict[str, object] = dict(zip(("market", "n_obs", "n_trials"), cell, strict=True))
    row["samples"] = hits["samples"]
    for name in ("psr", "dsr", "reality_check", "spa", "stepm", "pbo", "all"):
        n = hits["pbo_samples"] if name == "pbo" else hits["samples"]
        if n:
            interval = binomtest(hits[name], n).proportion_ci(0.95, method="exact")
            row[name] = [round(hits[name] / n, 4), round(interval.low, 4), round(interval.high, 4)]
    return row


def _job(job: tuple[tuple[str, int, int], range]) -> tuple[tuple[str, int, int], Counter[str]]:
    cell, samples = job
    return cell, count(*cell, samples)


def jobs(samples: int, batch: int) -> list[tuple[tuple[str, int, int], range]]:
    """Split the grid into batches."""
    return [
        (cell, range(start, min(start + batch, samples)))
        for cell in grid()
        for start in range(0, samples, batch)
    ]


def collect(results: Iterable[tuple[tuple[str, int, int], Counter[str]]]) -> dict[str, object]:
    """Add up the batches."""
    totals: dict[tuple[str, int, int], Counter[str]] = {cell: Counter() for cell in grid()}
    for cell, hits in results:
        totals[cell].update(hits)
    return {"overfit_audit": __version__, "rows": [summary(cell, totals[cell]) for cell in grid()]}


def compare(results: Iterable[tuple[tuple[str, int, int], Counter[str]]]) -> dict[str, object]:
    """Add up the batches of ``count_blocks`` or ``count_studentize``."""
    totals: dict[tuple[str, int, int], Counter[str]] = {}
    for cell, hits in results:
        totals.setdefault(cell, Counter()).update(hits)
    return {
        f"{market}, {n_obs} x {n_trials}": {
            name: n if name == "samples" else round(n / hits["samples"], 4)
            for name, n in hits.items()
        }
        for (market, n_obs, n_trials), hits in totals.items()
    }


def block_jobs(samples: int, batch: int) -> list[tuple[tuple[str, int, int], range]]:
    """Return the part of the grid on which block lengths are compared."""
    cells = set(itertools.product(("independent", "momentum"), (60, 250), N_TRIALS))
    return [job for job in jobs(samples, batch) if job[0] in cells]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=200, help="per combination (default: 200)")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--blocks", action="store_true", help="compare block lengths instead")
    study.add_argument("--studentize", action="store_true", help="compare the two SPA versions")
    args = parser.parse_args()
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        if args.blocks:
            result = compare(pool.map(count_blocks, block_jobs(args.samples, 20)))
        elif args.studentize:
            result = compare(pool.map(count_studentize, jobs(args.samples, 20)))
        else:
            result = collect(pool.map(_job, jobs(args.samples, 20)))
    json.dump(result, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
