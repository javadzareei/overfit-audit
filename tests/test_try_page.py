"""The page docs/try/ without a browser. tools/check_try_page.py opens it in a real one."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "docs" / "try"

if not PAGE.is_dir():  # the source package on PyPI leaves the page out
    pytest.skip("docs/try is not here", allow_module_level=True)

HTML = (PAGE / "index.html").read_text(encoding="utf-8")
SCRIPT = (PAGE / "try.js").read_text(encoding="utf-8")


def policy() -> dict[str, list[str]]:
    match = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', HTML)
    assert match
    rules = [rule.split() for rule in match[1].split(";")]
    return {name: values for name, *values in rules}


def test_the_page_names_every_server_it_may_use() -> None:
    allowed = {
        re.sub(r"https://([^/]+).*", r"\1", source)
        for sources in policy().values()
        for source in sources
        if source.startswith("https:")
    }
    section = HTML[HTML.index('id="loads"') :]
    assert set(re.findall(r"<code>([\w.-]+)</code>", section)) == allowed


def test_the_policy_closes_everything_else() -> None:
    rules = policy()
    assert rules["default-src"] == ["'none'"]
    assert rules["form-action"] == rules["base-uri"] == ["'none'"]
    assert "'unsafe-inline'" not in sum(rules.values(), [])
    assert "*" not in "".join(sum(rules.values(), []))


def test_python_for_the_browser_has_a_fixed_version() -> None:
    match = re.search(r'const PYODIDE = "(.+)";', SCRIPT)
    assert match
    assert re.fullmatch(r"https://cdn\.jsdelivr\.net/pyodide/v\d+\.\d+\.\d+/full/", match[1])


def test_every_answer_from_the_page_is_put_in_as_text() -> None:
    # File and column names are the visitor's own; they must never become markup.
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", SCRIPT)
