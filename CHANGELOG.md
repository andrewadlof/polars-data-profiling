# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-11-30

Lower peak memory on large, wide LazyFrames. On a 75-column, 3-million-row Parquet file profiled with the streaming
engine, type inference adds about 2 GB to the peak instead of 5.8 GB, and duplicate detection 0.1 GB instead of 2.8 GB.
Reports and inferred types are unchanged.

### Added

- `engine.max_columns_per_pass` setting (default 16): type inference and the variable summaries aggregate at most that
  many columns in one pass, which lowers peak memory on wide tables (closes #5). Each group reads the source once, so
  frames wider than 16 columns are read a few more times. `None` restores a single pass over all columns.
- `duplicates.count` setting (default `True`): count duplicated rows even when `duplicates.head` is 0 and no rows are
  shown. Sensitive mode now shows the duplicate count, percentage and alert, but still no rows (closes #9).

### Changed

- Duplicate rows are found by grouping a hash of each row, then grouping by their values only the rows whose hash repeats.
  Results are unchanged, and a wide table with no duplicates no longer keeps a copy of its rows in memory (closes #7).
- Type inference estimates distinct counts (`approx_n_unique`) and counts exactly only the columns near or below an
  inference threshold, so inferred types are unchanged and wide, high-cardinality tables need much less memory.
- Columns declared in `type_schema` are no longer probed for inference (only their count and memory size).
- The smallest and largest values of each column come from `bottom_k`/`top_k` instead of a full sort.
- Releases are also published as GitHub releases, with this changelog's section as the notes.

### Fixed

- Comparing reports where only one holds a frame (for example the duplicates of a default and a sensitive report) no
  longer raises a `TypeError`.

## [0.1.0] - 2026-11-25

First release of the fork of [fg-data-profiling](https://github.com/Data-Centric-AI-Community/fg-data-profiling) (at
`c27f8dcf`), renamed `polars-data-profiling` (`import polars_data_profiling`).

### Added

- A Polars engine built on LazyFrames. Type inference runs in one lazy pass over all columns. Variable summaries are
  generators that yield their lazy requests, and the requests of all columns are evaluated together, one `select` and one
  `collect_all` per round. Queries of a round share one read of the source through a `cache()` node.
- `ProfileReport` accepts `pl.DataFrame`, `pl.LazyFrame` and pyarrow tables.
- Python 3.14 support (Python 3.11 to 3.14 are tested on Linux, macOS and Windows).
- The `profile` namespace on frames: `df.profile.report(...)` and `lf.profile.report(...)`.
- `engine.share_scans` and `engine.collect_engine` settings (shared scans, and the Polars engine used to collect, for
  example `streaming`).
- Memory sizes estimated lazily from the data, nested types included.
- The command line tool opens CSV, TSV, Parquet, IPC and NDJSON files lazily.
- A test suite that checks the statistics against numpy and scipy, the ADF test against statsmodels, and how often a
  profile reads its source.

### Changed

- Value counts are `dict`s, most frequent first. `value_counts_without_nan` keeps the most frequent values and
  `value_counts_index_sorted` the smallest and largest. Totals stay exact.
- Correlation matrices, samples and duplicates are `pl.DataFrame`s. Time series are frames with `index` and `value`
  columns.
- The augmented Dickey-Fuller test, ACF and PACF are computed with numpy (same results as statsmodels).
- Strings are parsed as dates against a fixed list of formats.
- In time-series mode, `sortby` is the time index (Polars frames have no index).
- The "constant value" alert no longer shows the value of a redacted (sensitive) variable.
- Describing a report that has no DataFrame raises a `ValueError` instead of profiling an empty frame.
- Settings use pydantic 2 and pydantic-settings instead of the `pydantic.v1` compatibility layer. Numbers are still
  accepted for string settings, and unknown nested keys are still ignored, so configurations written for ydata-profiling
  load.

### Fixed

- `config_default.yaml` and `config_minimal.yaml` quote the `yes`/`no`/`y`/`n`/`t`/`f` keys of `vars.bool.mappings`. YAML
  read them as booleans, so a report configured from these files did not recognise "yes"/"no" columns as booleans.
- The same files set `plot.cat_freq` (they named it `plot.cat_frequency`, which was silently ignored).

### Removed

- The pandas and Spark backends, and pandas, PySpark, phik, seaborn, statsmodels, matplotlib, multimethod, typeguard,
  dacite and requests as dependencies.
- The `phi_k` correlation (phik requires pandas).
- The matplotlib renderer and PNG charts: charts are inline SVG.
- The Great Expectations integration.
- Usage analytics: no request is sent to packages.ydata.ai.
- The `ydata_profiling` compatibility package.

[0.2.0]: https://github.com/andrewadlof/polars-data-profiling/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/andrewadlof/polars-data-profiling/releases/tag/v0.1.0
[unreleased]: https://github.com/andrewadlof/polars-data-profiling/compare/v0.2.0...HEAD
