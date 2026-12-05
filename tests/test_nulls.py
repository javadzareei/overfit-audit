from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from overfit_audit._resample import stationary_bootstrap_indices
from overfit_audit.nulls import block_bootstrap, false_positive_rate, garch11, gbm
from overfit_audit.sharpe import probabilistic_sharpe_ratio


def test_gbm_simple_return_moments_and_log_innovation_correlation() -> None:
    mu, sigma = 0.003, 0.02
    corr = [[1.0, 0.65], [0.65, 1.0]]
    returns = gbm(100_000, n_assets=2, mu=mu, sigma=sigma, corr=corr, seed=32)

    assert returns.shape == (100_000, 2)
    np.testing.assert_allclose(returns.mean(axis=0), np.expm1(mu), rtol=0, atol=0.00025)
    expected_variance = np.exp(2 * mu) * np.expm1(sigma**2)
    np.testing.assert_allclose(returns.var(axis=0), expected_variance, rtol=0.025)
    np.testing.assert_allclose(np.corrcoef(np.log1p(returns), rowvar=False), corr, atol=0.015)


def test_gbm_reproducibility_shape_and_singular_correlation() -> None:
    samples = gbm(11, seed=532)
    assert samples.shape == (11,)
    np.testing.assert_array_equal(samples, gbm(11, seed=np.random.default_rng(532)))
    np.testing.assert_allclose(gbm(3, mu=0.1, sigma=0, seed=2), np.expm1(0.1))

    correlated = gbm(11, n_assets=2, corr=[[1.0, 1.0], [1.0, 1.0]], seed=532)
    np.testing.assert_allclose(correlated[:, 0], correlated[:, 1], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_obs": 0}, "n_obs"),
        ({"n_assets": 1.5}, "n_assets"),
        ({"mu": np.nan}, "mu"),
        ({"sigma": -0.1}, "sigma"),
        ({"n_assets": 2, "corr": [[1.0]]}, "shape"),
        ({"n_assets": 2, "corr": [[1.0, 0.2], [0.1, 1.0]]}, "symmetric"),
        ({"n_assets": 2, "corr": [[1.0, 1.1], [1.1, 1.0]]}, "positive semidefinite"),
    ],
)
def test_gbm_rejects_invalid_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gbm(**{"n_obs": 10, **kwargs})


def test_garch11_matches_scalar_recursion() -> None:
    n_obs, seed = 17, 9
    omega, alpha, beta, df = 1e-6, 0.12, 0.82, 5.0
    innovations = np.random.default_rng(seed).standard_t(df, n_obs) * np.sqrt((df - 2) / df)
    expected = np.empty(n_obs)
    variance = omega / (1 - (alpha + beta))
    for idx, innovation in enumerate(innovations):
        expected[idx] = np.sqrt(variance) * innovation
        variance = omega + alpha * expected[idx] ** 2 + beta * variance

    actual = garch11(n_obs, omega, alpha, beta, df, seed=np.random.default_rng(seed))
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    np.testing.assert_allclose(garch11(1, omega, alpha, beta, df, seed), expected[:1])


def test_garch11_moments_and_volatility_persistence() -> None:
    omega, alpha, beta, df = 3e-6, 0.14, 0.78, 8.0
    returns = garch11(100_000, omega, alpha, beta, df, seed=50)
    expected_variance = omega / (1 - alpha - beta)

    assert returns.mean() == pytest.approx(0.0, abs=0.0001)
    assert returns.var() == pytest.approx(expected_variance, rel=0.07)
    squared = returns**2
    assert np.corrcoef(squared[1:], squared[:-1])[0, 1] > 0.12
    assert np.corrcoef(squared[8:], squared[:-8])[0, 1] > 0.05


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_obs": False}, "n_obs"),
        ({"omega": 0.0}, "omega"),
        ({"alpha": -0.1}, "alpha"),
        ({"beta": 0.93}, "sum to less than one"),
        ({"df": 2.0}, "df"),
    ],
)
def test_garch11_rejects_invalid_parameters(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        garch11(**{"n_obs": 10, **kwargs})


def test_block_bootstrap_uses_shared_indices_and_preserves_rows() -> None:
    source = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) ** 2})
    idx = stationary_bootstrap_indices(len(source), 1, 4.0, seed=24)[0]
    sample = block_bootstrap(source, mean_block=4.0, demean=False, seed=24)
    np.testing.assert_array_equal(sample, source.to_numpy()[idx])
    single = block_bootstrap(source[["a"]], mean_block=4.0, demean=False, seed=24)
    assert single.shape == (10,)
    np.testing.assert_array_equal(single, sample[:, 0])


@pytest.mark.parametrize("n_obs", [1, 4, 8, 17, 31])
def test_block_bootstrap_uses_source_wraparound_for_any_output_length(n_obs: int) -> None:
    source = pd.Series(np.arange(8.0))
    sample = block_bootstrap(source, n_obs, mean_block=1e20, demean=False, seed=34)
    np.testing.assert_array_equal(sample, (sample[0] + np.arange(n_obs)) % len(source))


def test_block_bootstrap_demeans_source_before_joint_sampling() -> None:
    first = np.random.default_rng(37).normal(0.01, 0.02, 180)
    source = np.column_stack([first, 5 * first + 3])
    sample = block_bootstrap(source, 20_000, mean_block=3.0, seed=48)

    np.testing.assert_allclose(sample.mean(axis=0), 0, rtol=0, atol=0.002)
    np.testing.assert_allclose(sample[:, 1], 5 * sample[:, 0], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(
        sample, block_bootstrap(source, 20_000, mean_block=3.0, seed=np.random.default_rng(48))
    )


@pytest.mark.parametrize(
    ("source", "kwargs", "message"),
    [
        ([1.0], {}, "at least 2 periods"),
        ([1.0, 1.0], {}, "constant series"),
        ([1.0, np.nan], {}, "NaN or infinite"),
        ([1.0, 2.0], {"mean_block": 0.9}, "mean_block"),
        ([1.0, 2.0], {"n_obs": 0}, "n_obs"),
    ],
)
def test_block_bootstrap_rejects_invalid_inputs(
    source: list[float], kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        block_bootstrap(source, **kwargs)


@pytest.mark.parametrize("n_hits", [0, 4, 10])
def test_false_positive_rate_counts_and_exact_interval(n_hits: int) -> None:
    n_series = 10
    rng = np.random.default_rng(44)
    reference = np.random.default_rng(44)
    draws = iter(np.r_[np.ones(n_hits), np.zeros(n_series - n_hits)])

    def generate(rng_arg: np.random.Generator) -> np.ndarray:
        assert rng_arg is rng
        return np.array([next(draws), rng_arg.random()])

    def pipeline(sample: np.ndarray) -> bool:
        assert sample[1] == reference.random()
        return bool(sample[0])

    result = false_positive_rate(pipeline, generate, n_series, seed=rng)
    expected = binomtest(n_hits, n_series).proportion_ci(method="exact")
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False)) == {
        "rate": n_hits / n_series,
        "n_hits": n_hits,
        "n_series": n_series,
        "ci_low": expected.low,
        "ci_high": expected.high,
    }


def test_false_positive_rate_psr_calibration() -> None:
    def pipeline(sample: np.ndarray) -> bool:
        return probabilistic_sharpe_ratio(sample) > 0.95

    def generate(rng: np.random.Generator) -> np.ndarray:
        return gbm(240, seed=rng)

    result = false_positive_rate(pipeline, generate, seed=73)
    assert result.ci_low < 0.05 < result.ci_high
    assert result == false_positive_rate(pipeline, generate, seed=73)
    with pytest.raises(ValueError, match="n_series"):
        false_positive_rate(pipeline, generate, n_series=0)
