# Contributors

Thank you to everyone who has helped build overfit-audit.

This list comes from the repository's public history and is refreshed before each release.
Code is only one way to contribute: bug reports, reviews, tests, documentation and helpful
discussion all count. [GOVERNANCE.md](GOVERNANCE.md#recognition) explains how contributions are
recognized. People appear in the order of their first contribution. If you would like to be left out
or listed differently, open an issue or say so in a pull request.

Maintainer: [@javadzareei](https://github.com/javadzareei)

## Pull requests

- [@A3GlS](https://github.com/A3GlS)
  - [#24](https://github.com/javadzareei/overfit-audit/pull/24) Preserve literal backslashes before pipes in Markdown reports
  - [#26](https://github.com/javadzareei/overfit-audit/pull/26) Clarify adapter support and show effective trial count in the quick start
  - [#25](https://github.com/javadzareei/overfit-audit/pull/25) Reject boolean total\_profit in the hyperopt fallback
  - [#29](https://github.com/javadzareei/overfit-audit/pull/29) Fix GitHub math formatting in the methods guides
  - [#27](https://github.com/javadzareei/overfit-audit/pull/27) Document finite resampling conventions for Reality Check, StepM and the random-trade null
  - [#63](https://github.com/javadzareei/overfit-audit/pull/63) Check that audit results are invariant to trial column order
- [@hemreduru](https://github.com/hemreduru)
  - [#30](https://github.com/javadzareei/overfit-audit/pull/30) Reject single-trial CSCV and warn on two-period correlations
- [@RiyanshJaiswal](https://github.com/RiyanshJaiswal)
  - [#28](https://github.com/javadzareei/overfit-audit/pull/28) Resolve integer audit selections by column position
  - [#70](https://github.com/javadzareei/overfit-audit/pull/70) Require full-search Sharpe variance for subset audits (merged through [#107](https://github.com/javadzareei/overfit-audit/pull/107))
- [@limeefun](https://github.com/limeefun)
  - [#64](https://github.com/javadzareei/overfit-audit/pull/64) docs: plot the quickstart PBO diagnostics
  - [#73](https://github.com/javadzareei/overfit-audit/pull/73) Add Benjamini-Hochberg adjustment for trial p-values
- [@LetMeSleep8h](https://github.com/LetMeSleep8h)
  - [#59](https://github.com/javadzareei/overfit-audit/pull/59) Use the same JSON representation for non-finite report and lookahead values
  - [#57](https://github.com/javadzareei/overfit-audit/pull/57) Report unknown daily return time zones as ValueError
- [@bytevion-com](https://github.com/bytevion-com)
  - [#61](https://github.com/javadzareei/overfit-audit/pull/61) Report rows excluded from the PBO estimate in Markdown
- [@atom2558](https://github.com/atom2558)
  - [#62](https://github.com/javadzareei/overfit-audit/pull/62) Declare supported Python versions in package metadata
  - [#82](https://github.com/javadzareei/overfit-audit/pull/82) Pin the PyPI publish action to v1.14.3
  - [#86](https://github.com/javadzareei/overfit-audit/pull/86) Explain short automatic bootstrap block lengths
  - [#92](https://github.com/javadzareei/overfit-audit/pull/92) Align and extend the offline Freqtrade demo
- [@victorhobdev](https://github.com/victorhobdev)
  - [#65](https://github.com/javadzareei/overfit-audit/pull/65) Document MinTRL, PBO rank conventions and sample variance
  - [#84](https://github.com/javadzareei/overfit-audit/pull/84) Reject WalkForward purges that empty the training window
  - [#88](https://github.com/javadzareei/overfit-audit/pull/88) Batch stationary bootstrap draws while preserving seeded results
  - [#87](https://github.com/javadzareei/overfit-audit/pull/87) Add optional purging at CSCV split boundaries
  - [#89](https://github.com/javadzareei/overfit-audit/pull/89) Reject undersized and nearly constant Sharpe samples
  - [#91](https://github.com/javadzareei/overfit-audit/pull/91) Report the smallest candidate window in random trade null results
  - [#90](https://github.com/javadzareei/overfit-audit/pull/90) Support reproducible warmup sampling and deduplicate explicit starts
- [@AndresBarriosProgramacion26](https://github.com/AndresBarriosProgramacion26)
  - [#69](https://github.com/javadzareei/overfit-audit/pull/69) docs: complete the related tools list in the README
  - [#71](https://github.com/javadzareei/overfit-audit/pull/71) docs: add a reproducible point-in-time audit cookbook
  - [#194](https://github.com/javadzareei/overfit-audit/pull/194) fix(splits): start CPCV embargo after the last test label
- [@ImagineNotChetng](https://github.com/ImagineNotChetng)
  - [#94](https://github.com/javadzareei/overfit-audit/pull/94) Accept targets and groups when counting time-series splits
- [@aliang5204](https://github.com/aliang5204)
  - [#58](https://github.com/javadzareei/overfit-audit/pull/58) Document StepM critical value order
- [@olaf6630](https://github.com/olaf6630)
  - [#112](https://github.com/javadzareei/overfit-audit/pull/112) ci: run ruff check and verify main ancestry in release workflow
- [@mdabydeen](https://github.com/mdabydeen)
  - [#106](https://github.com/javadzareei/overfit-audit/pull/106) Document PBO tied-rank conventions with a worked example
  - [#164](https://github.com/javadzareei/overfit-audit/pull/164) Raise ValueError for corrupt Freqtrade zip exports
- [@Anakintano](https://github.com/Anakintano)
  - [#105](https://github.com/javadzareei/overfit-audit/pull/105) Document auditing probabilistic forecasts with an offline example
- [@NANA-YMS](https://github.com/NANA-YMS)
  - [#96](https://github.com/javadzareei/overfit-audit/pull/96) Warn when StepM uses few bootstrap draws
- [@Aahil-Riyaz](https://github.com/Aahil-Riyaz)
  - [#121](https://github.com/javadzareei/overfit-audit/pull/121) Exit quietly when a reader closes the output pipe
  - [#162](https://github.com/javadzareei/overfit-audit/pull/162) docs: add ruff format --check to the quality gates
- [@KaranDev316](https://github.com/KaranDev316)
  - [#158](https://github.com/javadzareei/overfit-audit/pull/158) Pin defaults for Sharpe statistics, bootstrap tests and splitters
  - [#160](https://github.com/javadzareei/overfit-audit/pull/160) Check CSCV purge boundaries and break-even returns
- [@bhumika-231206](https://github.com/bhumika-231206)
  - [#156](https://github.com/javadzareei/overfit-audit/pull/156) fix: name the first nonnumeric CSV value in validation errors
- [@AyushPaul26](https://github.com/AyushPaul26)
  - [#159](https://github.com/javadzareei/overfit-audit/pull/159) test: assert all twelve previously unchecked result fields
- [@shi1720](https://github.com/shi1720)
  - [#183](https://github.com/javadzareei/overfit-audit/pull/183) Distribute the inline Python type hints
- [@Lohith2117](https://github.com/Lohith2117)
  - [#186](https://github.com/javadzareei/overfit-audit/pull/186) Say so when --periods-per-year does not fit the dates
- [@leofratu](https://github.com/leofratu)
  - [#187](https://github.com/javadzareei/overfit-audit/pull/187) Reject masked and complex returns before float conversion
  - [#188](https://github.com/javadzareei/overfit-audit/pull/188) Identify walk-forward folds emptied by label overlap
  - [#189](https://github.com/javadzareei/overfit-audit/pull/189) Distinguish zero bootstrap hits from an exact zero in report explanations
- [@Debykyl88](https://github.com/Debykyl88)
  - [#199](https://github.com/javadzareei/overfit-audit/pull/199) Test bootstrap block length caps, SPA centering and tied draws
