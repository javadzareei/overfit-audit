"""``audit(studentize=...)``: the careful SPA and StepM, and an unchanged default report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from overfit_audit import audit
from overfit_audit._resample import as_rng
from overfit_audit.bootstrap import reality_check, spa, stepm
from overfit_audit.cli import main
from overfit_audit.report import CAREFUL_BOOTSTRAP_T, SMALL_SAMPLE_T

# Written by the code before ``studentize`` was added to ``audit()``, with the same inputs as below.
BEFORE = json.loads(
    (Path(__file__).parent / "fixtures" / "audit_before_studentize.json").read_text(
        encoding="utf-8"
    )
)
N_BOOT = 1000
SEED = 7
SENTENCE_START = "SPA and StepM find skill in searches without any too often"


def trials(n_obs: int, n_trials: int) -> pd.DataFrame:
    rng = np.random.default_rng(n_obs)
    values = rng.normal(0.0005, 0.01, size=(n_obs, n_trials))
    values[:, 0] += 0.002
    return pd.DataFrame(values, columns=[f"v{i}" for i in range(n_trials)])


SHAPES = {200: 5, 60: 5, 20: 3}


def made_with_line(report: Any) -> str:
    """The last line of the text; it names the installed versions, so no fixture holds it."""
    line = report.to_markdown().rsplit("\n\n", 1)[1]
    assert line.startswith("Made with overfit-audit ") and "\n" not in line
    return line


def close(got: Any, want: Any) -> bool:
    """Equal, with floats compared to 12 significant digits."""
    if isinstance(want, float) and isinstance(got, float):
        return math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-15) or (
            math.isnan(got) and math.isnan(want)
        )
    if isinstance(want, dict) and isinstance(got, dict):
        return got.keys() == want.keys() and all(close(got[k], want[k]) for k in want)
    if isinstance(want, list) and isinstance(got, list):
        return len(got) == len(want) and all(close(g, w) for g, w in zip(got, want, strict=True))
    return bool(got == want)


def _direct(frame: pd.DataFrame, studentize: str) -> tuple[Any, Any]:
    """SPA and StepM called on their own, with the bootstrap draws in the order audit() uses."""
    rng = as_rng(SEED)
    rc = reality_check(frame, n_boot=N_BOOT, seed=rng)
    spa_result = spa(
        frame, n_boot=N_BOOT, mean_block=rc.mean_block, seed=rng, studentize=studentize
    )
    stepm_result = stepm(
        frame,
        alpha=0.05,
        n_boot=N_BOOT,
        mean_block=rc.mean_block,
        seed=rng,
        studentize=studentize,
    )
    return spa_result, stepm_result


@pytest.mark.parametrize("n_obs", [200, 60])
def test_resample_gives_what_spa_and_stepm_give_on_their_own(n_obs: int) -> None:
    frame = trials(n_obs, SHAPES[n_obs])
    report = audit(frame, n_boot=N_BOOT, seed=SEED, studentize="resample")
    spa_result, stepm_result = _direct(frame, "resample")
    assert report.spa == spa_result
    assert report.stepm.superior_trials == stepm_result.superior_trials
    assert report.stepm == stepm_result
    # The option really changes the test, so the comparison above is not empty.
    default = audit(frame, n_boot=N_BOOT, seed=SEED)
    assert default.spa.p_consistent != report.spa.p_consistent
    # Reality Check is not studentized and stays the same.
    assert default.reality_check == report.reality_check


@pytest.mark.parametrize("n_obs", [200, 20])
def test_without_the_argument_the_report_is_as_before(n_obs: int) -> None:
    before = BEFORE[str(n_obs)]
    report = audit(trials(n_obs, SHAPES[n_obs]), n_boot=N_BOOT, seed=SEED)
    data = report.to_dict()
    assert report.to_markdown() == before["markdown"] + f"\n\n{made_with_line(report)}"
    assert report.explain() == before["explain"]
    assert data["notes"] == before["notes"]
    assert close(data["spa"], before["spa"])
    assert close(data["stepm"], before["stepm"])
    assert data["studentize"] == "sample"


def test_between_30_and_120_periods_one_sentence_is_the_only_change() -> None:
    before = BEFORE["60"]
    report = audit(trials(60, SHAPES[60]), n_boot=N_BOOT, seed=SEED)
    sentence = report.notes[-1]
    assert sentence.startswith("With 60 periods (fewer than 120), " + SENTENCE_START)
    assert 'studentize="resample"' in sentence and "--studentize resample" in sentence
    assert sentence.count(". ") == 0 and sentence.endswith(".")
    assert report.notes == [*before["notes"], sentence]
    assert report.to_markdown() == (
        before["markdown"] + f"\n- {sentence}\n\n{made_with_line(report)}"
    )
    # The plain text gets the same sentence once, as the last item under "What the results mean".
    explained = report.explain()
    assert explained.replace("\n  ", " ").count(sentence) == 1
    head, tail = before["explain"].split("\n\nWhat this does not tell you")
    wrapped = explained.split("\n\nWhat this does not tell you")
    assert wrapped[1] == tail
    assert wrapped[0].startswith(head + "\n- With 60 periods (fewer than 120)")
    assert wrapped[0][len(head) + 1 :].replace("\n  ", " ") == f"- {sentence}"
    assert close(report.to_dict()["spa"], before["spa"])
    assert close(report.to_dict()["stepm"], before["stepm"])


@pytest.mark.parametrize(
    ("n_obs", "said"),
    [
        (SMALL_SAMPLE_T - 1, False),
        (SMALL_SAMPLE_T, True),
        (CAREFUL_BOOTSTRAP_T - 1, True),
        (CAREFUL_BOOTSTRAP_T, False),
    ],
)
def test_the_sentence_appears_from_30_up_to_119_periods(n_obs: int, said: bool) -> None:
    notes = audit(trials(n_obs, 3), n_boot=N_BOOT, seed=SEED, pbo_blocks=4).notes
    assert any(SENTENCE_START in note for note in notes) is said
    resample = audit(
        trials(n_obs, 3), n_boot=N_BOOT, seed=SEED, pbo_blocks=4, studentize="resample"
    )
    assert not any(SENTENCE_START in note for note in resample.notes)
    default = audit(trials(n_obs, 3), n_boot=N_BOOT, seed=SEED, pbo_blocks=4)
    assert (SENTENCE_START in default.explain().replace("\n  ", " ")) is said
    assert SENTENCE_START not in resample.explain().replace("\n  ", " ")


def test_the_report_and_its_json_say_which_was_used() -> None:
    report = audit(trials(200, 5), n_boot=N_BOOT, seed=SEED, studentize="resample")
    assert report.studentize == "resample"
    assert report.to_dict()["studentize"] == "resample"
    json.dumps(report.to_dict(), allow_nan=False)
    markdown = report.to_markdown()
    assert "stat = " in markdown and "; studentized in each resample |" in markdown
    assert "| StepM survivors |" in markdown
    assert markdown.count("studentized in each resample") == 2
    explained = report.explain().replace("\n  ", " ")
    assert 'SPA and StepM used the more careful studentize="resample" here.' in explained
    assert "studentize" not in audit(trials(200, 5), n_boot=N_BOOT, seed=SEED).explain()


@pytest.mark.parametrize("wrong", ["Resample", "", None, 1, "both"])
def test_a_wrong_value_is_refused_before_any_work(wrong: Any) -> None:
    with pytest.raises(ValueError, match='studentize must be "sample" or "resample"'):
        audit(trials(60, 3), studentize=wrong)


def test_the_command_line_option(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    frame = trials(60, 5)
    path = tmp_path / "trials.csv"
    frame.to_csv(path, index=False)
    assert (
        main(
            [
                "audit",
                str(path),
                "--n-boot",
                str(N_BOOT),
                "--seed",
                str(SEED),
                "--json",
                "--studentize",
                "resample",
            ]
        )
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["studentize"] == "resample"
    from_file = audit(pd.read_csv(path), n_boot=N_BOOT, seed=SEED, studentize="resample")
    assert close(data["spa"], from_file.spa.to_dict())
    assert data["stepm"]["superior_trials"] == from_file.stepm.superior_trials
    assert not any(SENTENCE_START in note for note in data["notes"])

    with pytest.raises(SystemExit) as stop:
        main(["audit", str(path), "--studentize", "careful"])
    assert stop.value.code == 2
    assert "invalid choice: 'careful'" in capsys.readouterr().err
