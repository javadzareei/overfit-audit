"""Audit synthetic weather forecasts using multiclass log loss and Brier scores."""

import numpy as np
from numpy.typing import NDArray

from overfit_audit.bootstrap import reality_check, stepm
from overfit_audit.bootstrap import score_differences as build_differences
from overfit_audit.pbo import cscv


def score_differences() -> dict[str, NDArray[np.float64]]:
    """Build day-by-trial score differences for 64 days and three trials."""
    rng = np.random.default_rng(7)
    n_days, n_stations = 64, 5

    # A fixed dry/rain/snow climatology is known before the evaluation.
    benchmark = np.array([0.55, 0.30, 0.15])
    shift = np.array([0.25, -0.15, -0.10])
    weather = rng.uniform(-1.0, 1.0, size=n_days)
    actual_prob = benchmark + weather[:, None] * shift
    sampled = rng.random((n_days, n_stations, 1))
    outcomes = (sampled > actual_prob.cumsum(axis=1)[:, None, :-1]).sum(axis=2)
    observed = np.eye(3)[outcomes][:, :, None, :]  # day, station, trial, class

    # All variants use the same noisy daily predictor, with different strengths.
    predictor = np.clip(weather + rng.normal(0, 0.35, size=n_days), -1.0, 1.0)
    strengths = np.array([0.5, 0.9, 1.2])
    forecast = benchmark + (predictor[:, None, None] * strengths[None, :, None]) * shift
    forecast = forecast[:, None, :, :]
    baseline_log_loss = -(observed * np.log(benchmark)).sum(axis=-1)
    trial_log_loss = -(observed * np.log(forecast)).sum(axis=-1)
    baseline_brier = ((benchmark - observed) ** 2).sum(axis=-1)
    trial_brier = ((forecast - observed) ** 2).sum(axis=-1)

    # Keep stations from the same day in one chronological bootstrap row:
    # one row per station-day, averaged within each day.
    days = np.repeat(np.arange(n_days), n_stations)
    return {
        "Log loss": build_differences(
            trial_log_loss.reshape(n_days * n_stations, -1),
            benchmark=baseline_log_loss.reshape(-1),
            groups=days,
        ),
        "Brier": build_differences(
            trial_brier.reshape(n_days * n_stations, -1),
            benchmark=baseline_brier.reshape(-1),
            groups=days,
        ),
    }


def main() -> None:
    """Print multiple-trial diagnostics for each loss separately."""
    for score, differences in score_differences().items():
        rc = reality_check(differences, n_boot=1000, seed=7)
        step = stepm(differences, n_boot=1000, seed=7)
        pbo = cscv(differences, n_blocks=8, metric=lambda rows: rows.mean(axis=0))
        print(f"{score}: {differences.shape[0]} days, {differences.shape[1]} trials")
        print(f"  Reality Check p-value: {rc.p_value:.3f}")
        print(f"  StepM discoveries: {step.superior_trials}")
        print(f"  CSCV PBO: {pbo.pbo:.3f} ({pbo.n_splits} splits)")


if __name__ == "__main__":
    main()
