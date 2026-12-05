# Instructions for coding agents

These rules apply to every change in this repository.

1. **English only.** All code, comments, docstrings, docs, test names, commit
   messages and PR text are in English. Do not add text in any other language.
2. **Commit identity.** Before the first commit run
   `git config user.name "javadzareei"` and
   `git config user.email "55209479+javadzareei@users.noreply.github.com"`.
   Never commit with any other e-mail address.
3. **Scope.** Follow `docs/SPEC.md`. Do not add features, modules or runtime
   dependencies that it does not list. Runtime dependencies: numpy, scipy,
   pandas. `arch` is allowed in tests only.
4. **Core modules.** Do not edit `src/overfit_audit/sharpe.py`,
   `src/overfit_audit/_validation.py`, `src/overfit_audit/_resample.py`,
   `tests/test_sharpe.py` or `tests/test_resample.py` unless the task says so;
   import from them.
5. **No private material.** No data files except tiny synthetic fixtures, no
   secrets, no network access in code or tests, no references to private
   projects, exchanges' private APIs or trading strategies beyond generic
   examples on synthetic data.
6. **Implement from the papers** cited in `docs/SPEC.md`. Do not copy code from
   other projects. Cite the paper in each public function's docstring.
7. **Quality gates.** Every public function has type hints, a NumPy-style
   docstring and tests. Before finishing run
   `pip install -e ".[dev]" && ruff check . && pytest -q` and keep them green.
   Report the exact commands and their output in the PR description.
