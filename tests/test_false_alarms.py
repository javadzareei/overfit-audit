"""The rates in docs/false-alarms.md come from benchmarks/, which has to keep working."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "benchmarks/false_alarms.py"

pytestmark = pytest.mark.skipif(
    not SCRIPT.is_file(), reason="benchmarks/ is not in the source distribution"
)


def _script():
    spec = importlib.util.spec_from_file_location("false_alarms", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_study_still_runs_and_its_batches_add_up() -> None:
    study = _script()
    for market in study.MARKETS:
        whole = study.count(market, 30, 5, range(4), n_boot=50)
        halves = [study.count(market, 30, 5, half, n_boot=50) for half in (range(2), range(2, 4))]
        assert whole["samples"] == 4
        assert halves[0] + halves[1] == +whole
    for compared in (study.count_blocks, study.count_studentize):
        rates = study.compare([compared((("momentum", 30, 5), range(1)))])["momentum, 30 x 5"]
        assert rates["samples"] == 1 and len(rates) > 4


def test_the_page_shows_the_measured_rates() -> None:
    rows = json.loads((ROOT / "benchmarks/false_alarms.json").read_text(encoding="utf-8"))["rows"]
    page = (ROOT / "docs/false-alarms.md").read_text(encoding="utf-8")
    tables = {
        "all": "## All checks together",
        "spa": "## SPA and StepM",
        "reality_check": "## Reality Check",
    }
    for check, heading in tables.items():
        section = page.split(heading, 1)[1].split("\n## ", 1)[0]
        shown = re.findall(r"(\d+\.\d) %(?= \|)", section)
        expected = [
            f"{100 * row[check][0]:.1f}"
            for market in dict.fromkeys(row["market"] for row in rows)
            for n_trials in (5, 50)
            for row in rows
            if row["market"] == market and row["n_trials"] == n_trials
        ]
        assert shown == expected
    assert max(row["all"][2] for row in rows) < 0.08, "the page says fewer than 8 of 100"
    others = [row["all"][2] for row in rows if row["market"] != "similar_momentum"]
    assert max(others) < 0.05, "the page says that five markets stay below 5 %"


def test_the_page_shows_the_rates_with_every_resample_studentized() -> None:
    rates = json.loads(
        (ROOT / "benchmarks/false_alarms_studentize.json").read_text(encoding="utf-8")
    )
    page = (ROOT / "docs/false-alarms.md").read_text(encoding="utf-8")
    section = page.split("## Studentize every resample", 1)[1].split("\n## ", 1)[0]
    expected = [
        f"{100 * rates[f'{market}, {n_obs} x {n_trials}']['resample, luck']:.1f}"
        for market in dict.fromkeys(name.split(",")[0] for name in rates)
        for n_trials in (5, 50)
        for n_obs in (30, 60, 120, 250)
    ]
    assert re.findall(r"(\d+\.\d) %(?= \|)", section) == expected


def test_the_power_study_runs_and_its_batches_add_up() -> None:
    study = _script()
    for market in study.MARKETS:
        whole = study.count_power(((market, 250), range(4)))[1]
        halves = [study.count_power(((market, 250), half))[1] for half in (range(2), range(2, 4))]
        assert whole["samples"] == 4
        assert halves[0] + halves[1] == +whole
    # With ten years of data a Sharpe ratio of 3 is found in every search on the page, luck alone
    # in none: a study that stopped adding the skill, or picked the wrong variant, would fail here.
    long = study.count_power((("independent", 2500), range(20)))[1]
    assert long["3, skilled passes"] >= 18
    assert long["0, skilled passes"] <= 2


def test_the_page_shows_how_often_skill_is_missed() -> None:
    rows = json.loads((ROOT / "benchmarks/missed_skill.json").read_text(encoding="utf-8"))["rows"]
    page = (ROOT / "docs/false-alarms.md").read_text(encoding="utf-8")
    section = page.split("## How often real skill is missed", 1)[1].split("\n## ", 1)[0]
    by_cell = {(row["market"], row["n_obs"]): row for row in rows}
    expected = [
        f"{100 * by_cell[(market, n_obs)][f'{sharpe}, skilled passes'][0]:.1f}"
        for market in dict.fromkeys(row["market"] for row in rows)
        for sharpe in ("1", "1.5", "2", "3")
        for n_obs in (250, 1250, 2500)
    ]
    assert re.findall(r"(\d+\.\d) %(?= \|)", section) == expected
    for market in dict.fromkeys(row["market"] for row in rows):
        for n_obs in (250, 1250, 2500):
            rates = [
                by_cell[(market, n_obs)][f"{s}, skilled passes"][0] for s in ("1", "1.5", "2", "3")
            ]
            assert rates == sorted(rates), "more skill must never be found less often"
    luck = [row["0, passes"][0] for row in rows]
    assert f"{100 * min(luck):.1f} % to {100 * max(luck):.1f} %" in section
