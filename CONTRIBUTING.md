# Contributing to overfit-audit

Thank you for your interest in contributing to `overfit-audit`.

## Scope and principles

- **Follow the documented scope.** The public APIs and their behaviour are
  described in the module documentation under [docs/](docs/). Please open an
  issue to discuss new modules or API changes before implementing them.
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
ruff format --check .
pytest -q
```

CI does not run `ruff format --check .` yet. Some files on `main` are not
formatted, and reformatting them all at once would conflict with open pull
requests, so that waits for a quiet moment (#35). Until then, make sure your
change does not add files to that list.

Tests must be deterministic, require no network access, and keep the full
suite fast (under 60 seconds on a single CPU). Mark longer Monte Carlo checks
with `@pytest.mark.slow`.

### Documentation site

The pages in `docs/` also build into a documentation site. To see a change to
them the way the site shows it (the site tools need Python 3.11 or newer; the
Docs workflow uses 3.13):

```bash
pip install -r .github/requirements-docs.txt
PYTHONPATH=tools zensical build --clean --strict
python tools/check_docs_site.py
```

The site is written to `site/` (not committed); open `site/index.html`, or run
`PYTHONPATH=tools zensical serve` for a preview that reloads. Write the pages
for GitHub as before: `$x$`, `` $`x`$ `` and fenced `math` blocks all render as
formulas on the site too. A new page also needs a line under `nav` in
`mkdocs.yml`.

## Pull requests

1. Branch off `main` (never push directly to `main`).
2. Keep changes focused and include unit tests and documentation updates for
   any public behavior change.
3. Run the quality gates above and include the exact commands and their output
   in your pull request description.

## Releasing

Maintainers release from `main`:

1. Set the new version in `src/overfit_audit/__init__.py` (the build reads it
   from there) and `CITATION.cff`, and move the `Unreleased` changelog entries
   under a new version heading.
2. Merge that change with green CI, and go through the release checks in
   [GOVERNANCE.md](GOVERNANCE.md#releases).
3. Push a tag `vX.Y.Z` that matches the version. The `Release` workflow
   builds the sdist and wheel, tests the wheel outside the source tree and,
   once the maintainer approves the upload, publishes to PyPI through Trusted
   Publishing.

## Changelog line

Please do not edit `CHANGELOG.md` in a pull request. Instead, fill in the
"Changelog line" section of the pull request description with one sentence
for users, or `none` for tests, CI and docs-only changes. The maintainer adds
these lines to `CHANGELOG.md` at release time, so pull requests merged on the
same day never conflict there.

## Recognition

Every merged pull request is credited in [CONTRIBUTORS.md](CONTRIBUTORS.md) and
in the release notes, and issue reports, reviews and discussion count as
contributions too. [GOVERNANCE.md](GOVERNANCE.md#recognition) has the details.

## Code of Conduct

Everyone who takes part in this project is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
