"""Packaging guards: development-only files stay out of the source distribution."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_package_includes_typing_marker() -> None:
    assert files("overfit_audit").joinpath("py.typed").is_file()


def test_sdist_excludes_development_files() -> None:
    if not PYPROJECT.is_file():
        pytest.skip("pyproject.toml is not available")
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    exclude = set(config["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"])
    required = {
        "benchmarks",
        "tools",
        "docs/reviews",
        "docs/reports",
        "docs/briefs",
        "reviews",
        "AGENTS.md",
        "docs/SPEC.md",
    }
    assert required <= exclude


def test_wheel_ships_only_the_package() -> None:
    if not PYPROJECT.is_file():
        pytest.skip("pyproject.toml is not available")
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    assert config["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/overfit_audit"
    ]


def test_version_has_one_source() -> None:
    if not PYPROJECT.is_file():
        pytest.skip("pyproject.toml is not available")
    config = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    assert "version" not in config["project"]
    assert config["project"]["dynamic"] == ["version"]
    assert config["tool"]["hatch"]["version"]["path"] == "src/overfit_audit/__init__.py"
