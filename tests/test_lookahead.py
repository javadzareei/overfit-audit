import json
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from overfit_audit.lookahead import (
    Failure,
    check_future_perturbation,
    check_truncation,
    check_warmup,
)


@pytest.fixture
def data() -> pd.DataFrame:
    rows = np.arange(100)
    return pd.DataFrame(
        {"close": 20 + rows + 4 * np.sin(rows)},
        index=pd.date_range("2024-01-01", periods=len(rows)),
    )


def _next_close(frame: pd.DataFrame) -> pd.Series:
    return frame["close"].shift(-1)


def _centred_mean(frame: pd.DataFrame) -> pd.Series:
    return frame["close"].rolling(5, center=True).mean()


def _full_sample_z_score(frame: pd.DataFrame) -> pd.Series:
    close = frame["close"]
    return (close - close.mean()) / close.std()


@pytest.mark.parametrize("check", [check_truncation, check_future_perturbation])
@pytest.mark.parametrize("signal", [_next_close, _centred_mean, _full_sample_z_score])
def test_future_dependent_signals_are_detected(check, signal, data):
    report = check(signal, data, cuts=[12, 40])

    assert not report.ok
    assert report.n_compared == 52
    assert report.failures[0].cut == 12
    assert report.failures[0].column == "close"
    with pytest.raises(AssertionError, match="failed at cut or start 12"):
        report.raise_if_failed()


@pytest.mark.parametrize("check", [check_truncation, check_future_perturbation])
def test_trailing_mean_passes_with_missing_values_and_multiple_columns(check, data):
    def signal(frame: pd.DataFrame) -> pd.DataFrame:
        close = frame["close"]
        return pd.DataFrame({"mean": close.rolling(5).mean(), "up": close.diff().gt(0)})

    report = check(signal, data, cuts=[1, 3, 13, 30])

    assert report.ok
    assert report.n_compared == 94
    assert report.failures == []
    assert report.raise_if_failed() is None


@pytest.mark.parametrize("check", [check_truncation, check_future_perturbation])
def test_seeded_cuts_are_distinct_and_include_only_proper_prefixes(check, data):
    cuts = []

    def signal(frame: pd.DataFrame) -> pd.Series:
        if len(frame) < len(data):
            cuts.append(len(frame))
        elif not frame.equals(data):
            changed = (frame["close"] != data["close"]).to_numpy()
            cuts.append(int(np.flatnonzero(changed)[0]))
        return pd.Series(frame["close"].mean(), index=frame.index)

    first = check(signal, data, n_cuts=7, seed=8)
    assert len(set(cuts)) == len(cuts) == 7
    assert all(1 <= cut < len(data) for cut in cuts)
    cuts.clear()
    second = check(signal, data, n_cuts=7, seed=np.random.default_rng(8))

    assert first.to_dict() == second.to_dict()
    if check is check_truncation:
        short = check(_next_close, data.iloc[:4], n_cuts=10)
        assert [failure.cut for failure in short.failures] == [1, 2, 3]


def test_future_perturbation_preserves_prefix_and_permutes_whole_rows(data):
    frame = data.iloc[:12].copy()
    frame["label"] = list("abcdefghijkl")
    frame["volume"] = pd.array(np.arange(1, 13), dtype="Int64")
    frame["selected"] = frame["volume"].mod(2).eq(0).astype("boolean")
    original = frame.copy()
    seen = []

    def signal(sample: pd.DataFrame) -> pd.Series:
        seen.append(sample.copy())
        return sample["close"]

    cut = 3
    report = check_future_perturbation(signal, frame, cuts=[cut], seed=17)

    assert report.ok
    pd.testing.assert_frame_equal(frame, original)
    altered = seen[1]
    pd.testing.assert_index_equal(altered.index, frame.index)
    pd.testing.assert_frame_equal(altered.iloc[:cut], frame.iloc[:cut], check_dtype=False)
    future = altered.iloc[cut:].set_index("label")
    source = frame.iloc[cut:].set_index("label").loc[future.index]
    assert future.index.is_unique
    assert set(future.index) == set(frame["label"].iloc[cut:])
    pd.testing.assert_series_equal(future["selected"], source["selected"])
    for column in ["close", "volume"]:
        ratios = future[column] / source[column]
        assert ratios.between(0.5, 1.5).all()
        assert not np.allclose(ratios.astype(float), 1)


def test_future_perturbation_preserves_large_integer_prefix_exactly():
    large = 2**53 + np.arange(1, 9, dtype=np.int64)
    frame = pd.DataFrame({"close": large})

    def signal(sample: pd.DataFrame) -> pd.DataFrame:
        close = sample["close"]
        return pd.DataFrame({"doubled": close * 2, "mean": close.rolling(2).mean()})

    report = check_future_perturbation(signal, frame, cuts=[4], rtol=0, atol=0)

    assert report.ok
    assert report.n_compared == 8


def test_warmup_detects_ema_sensitivity_with_short_history(data):
    def ema(frame: pd.DataFrame) -> pd.Series:
        return frame["close"].ewm(span=7, adjust=False).mean()

    short = check_warmup(ema, data, starts=[95], last=2)
    long = check_warmup(ema, data, starts=[1, 10], last=2)

    assert not short.ok
    assert short.n_compared == 2
    assert short.failures[0].check == "warmup"
    assert short.failures[0].cut == 95
    assert short.failures[0].row_label == data.index[-2]
    assert long.ok
    assert long.n_compared == 4


def test_tolerances_and_missing_values(data):
    def signal(frame: pd.DataFrame) -> pd.DataFrame:
        baseline = np.full(len(frame), 1 + len(frame) * 1e-7)
        return pd.DataFrame(
            {"value": baseline, "missing": pd.NA, "label": "signal"}, index=frame.index
        )

    assert check_truncation(signal, data, cuts=[5], rtol=1e-4).ok
    strict = check_truncation(signal, data, cuts=[5], rtol=0, atol=0)

    assert strict.n_compared == 15
    assert [failure.column for failure in strict.failures] == ["value"] * 5


def test_failure_limit_order_and_json_serialization(data):
    def signal(frame: pd.DataFrame) -> pd.DataFrame:
        difference = len(frame) == len(data)
        return pd.DataFrame(
            {"first": np.inf if difference else np.nan, "second": len(frame)},
            index=frame.index,
        )

    report = check_truncation(signal, data, cuts=[60, 70])

    assert report.n_compared == 260
    assert len(report.failures) == 100
    assert isinstance(report.failures[0], Failure)
    assert np.isnan(report.failures[0].other_value)
    assert report.failures[-1].row_label == data.index[49]
    assert report.failures[-1].column == "second"
    with pytest.raises(FrozenInstanceError):
        report.ok = True

    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["n_compared"] == 260
    first = payload["failures"][0]
    assert first == {
        "check": "truncation",
        "cut": 60,
        "row_label": data.index[0].isoformat(),
        "column": "first",
        "full_value": "inf",
        "other_value": None,
    }
    assert first == report.failures[0].to_dict()


def test_invalid_signal_and_positions_raise_actionable_errors(data):
    def bad_index(frame: pd.DataFrame) -> pd.Series:
        return frame["close"].reset_index(drop=True)

    with pytest.raises(ValueError, match="input index"):
        check_truncation(bad_index, data, cuts=[4])
    with pytest.raises(ValueError, match="same DataFrame columns"):
        check_truncation(lambda frame: frame.rename(str, axis=1).add_prefix(str(len(frame))), data)
    with pytest.raises(ValueError, match="cuts.*integer positions"):
        check_future_perturbation(_next_close, data, cuts=[len(data)])
    with pytest.raises(ValueError, match="starts.*integer positions"):
        check_warmup(_next_close, data, starts=[len(data) - 1], last=2)
