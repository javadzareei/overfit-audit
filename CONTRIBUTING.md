# Contributing to overfit-audit

Thank you for your interest in contributing to `overfit-audit`.

## Scope and principles

- **Follow the specification.** Version 0.1 scope, public APIs, and acceptance
  criteria are defined in [docs/SPEC.md](docs/SPEC.md). Please open an issue to
  discuss new modules or API changes before implementing them.
- **Minimal runtime dependencies.** Runtime dependencies are `numpy`, `scipy`,
  and `pandas` only. `arch` is permitted in tests as an independent numerical
  reference, never in runtime code.
- **Implement from primary papers.** Write code fresh from the cited papers; do
  not copy code from other projects (especially copyleft-licensed projects).
  Cite the relevant paper in every public function's docstring.
- **English only.** All code, comments, docstrings, documentation, tests,
  commit messages, and pull request descriptions must be written in English.
- **No private material.** Do not commit real trading datasets, private
  strategies, secrets, or tests requiring network access. Use small synthetic
  fixtures only.

## Conventions

- Python >= 3.10 with full type hints.
- NumPy-style docstrings stating formulas, parameter meanings, and citations.
- Per-period Sharpe ratios everywhere (never annualise silently); Pearson
  kurtosis (normal = 3).
- Validate inputs explicitly with `overfit_audit._validation` and raise
  `ValueError` with actionable messages; never drop or fill NaN/infinite values
  silently.
- Every stochastic function accepts `seed: int | numpy.random.Generator | None`
  and uses `overfit_audit._resample.as_rng` / `numpy.random.default_rng`.
- Result objects are frozen dataclasses with a JSON-safe `to_dict()` method.

## Development setup and quality gates

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
```

Tests must be deterministic, require no network access, and keep the full
suite fast (under 60 seconds on a single CPU). Mark longer Monte Carlo checks
with `@pytest.mark.slow`.

## Pull requests

1. Branch off `main` (never push directly to `main`).
2. Keep changes focused and include unit tests and documentation updates for
   any public behavior change.
3. Run the quality gates above and include the exact commands and their output
   in your pull request description.

## Releasing

Maintainers release from `main`:

1. Set the new version in `pyproject.toml`, `src/overfit_audit/__init__.py`
   and `CITATION.cff`, and move the `Unreleased` changelog entries under a new
   version heading.
2. Merge that change with green CI.
3. Push a tag `vX.Y.Z` that matches the version. The `Release` workflow
   builds the sdist and wheel, tests the wheel outside the source tree and
   publishes to PyPI through Trusted Publishing.
