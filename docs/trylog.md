# Try log

Every audit depends on how many variants were really tried. When a search runs
across several scripts, notebooks or days, `TryLog` keeps one immutable file per
try in a folder on your disk so that `log.audit()` and
`overfit-audit audit tries/` see the whole search.

```python
from overfit_audit import TryLog

log = TryLog("tries/")
log.add(returns, params={"fast": 10, "slow": 50}, name="ma_10_50")
report = log.audit(seed=0)
print(report.explain())
```

From the command line:

```bash
overfit-audit audit tries/
overfit-audit audit tries/ --json
overfit-audit audit tries/ --strict
```

Nothing leaves your computer. The log uses only NumPy, pandas and the Python
standard library.

## Folder format

`TryLog("tries/")` keeps two subdirectories:

- `tries/<sha256>.json`: one immutable JSON file per unique try (`"schema":
  "overfit-audit-try/1"`, `"kind": "returns"`), holding `id`, `name`, `params`,
  `index_type`, `index_freq`, `index`, `values`, `meta` and `created_at_ns`.
- `removed/<sha256>.json`: tombstones written by `log.remove(try_id, reason=...)`
  (`"schema": "overfit-audit-removed/1"`). The original file in `tries/` stays
  on disk so removals always leave a trace, and the report shows how many tries
  were removed.

Each file is written to a hidden `.tmp-*.tmp` file, flushed with `fsync`, and
published atomically with `os.link` (falling back to `os.replace` on
filesystems without hard links). Readers only load files named with 64
lowercase hex digits followed by `.json`, so parallel writers need no lock and
a writer killed mid-write leaves only an ignored temporary file.

## What counts as the same try

The `<sha256>` ID hashes the canonical JSON of `kind`, `params` (sorted keys;
`None` and `{}` are equal), `index_type`, `index_freq`, `index`, and `values`
(`-0.0` normalized to `0.0`). Default `RangeIndex(0, T, 1)` and plain 1-D arrays
both normalize to `index_type="none"`.

- Adding the same `params` and the same `returns` again is a no-op and changes
  no number.
- Same `params` with different `returns` (for example after a code change or new
  data) is recorded as a new try.
- `name`, `meta` and `created_at_ns` are excluded from the ID.
- Near copies (slightly different parameters or returns) remain distinct tries.
  Adding many near copies can lower the DSR hurdle.

`NaN`, infinite values, complex or masked arrays, multi-column inputs, and
disordered, duplicate or missing timestamps are refused with `ValueError`.

## Tries that cannot be lined up

Active tries are ordered by `(created_at_ns, id)`. The reference grid is the
most frequent index (or length when no index is stored) among non-flat tries
with at least 3 periods; ties pick the earliest.

- Flat/constant tries (for example no trades) and tries with fewer than 3
  periods are kept out of the aligned table but still count in `n_trials`.
- Tries with different dates, index labels, index types or lengths are never
  silently trimmed. They stay in `n_trials`.
- Any unaligned or 2-period try with varying returns contributes its per-period
  Sharpe ratio to `sr_variance` (matching `deflated_sharpe_ratio`'s `ddof=1`
  variance).
- When `n_trials` exceeds the aligned columns, `audit()` omits PBO, SPA and
  StepM and explains why.

When all active tries share the same grid and vary across periods,
`log.audit(seed=0)` calls `audit(table, seed=0)` directly and returns the same
statistical numbers.

## Limits

A try log cannot see runs made before logging started or outside this folder,
and it is not proof against deliberate editing or omission. Every report
created from a `TryLog` includes this limit in `notes`, `explain()` and
`to_dict()["try_log"]`.
