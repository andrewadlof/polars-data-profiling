# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-11-30

Re-render a report from its JSON without the data, and a report layout that fits wide tables and wide screens.
`ProfileReport.from_json` and `polars_data_profiling render` rebuild the HTML from a JSON export with the installed
templates, so a template fix, a new title or a different width needs no new profile, and a JSON written
in sensitive mode stays redacted. The HTML report now fills the window by default (`html.full_width=False` restores the
fixed column), wide tables get legible missing-values charts, and sensitive mode keeps the labels that hold no data.

### Added

- `ProfileReport.from_json(path, **settings)` rebuilds a report from the JSON it wrote and renders it with the installed
  templates and charts, without the data: template and chart fixes and presentation settings (`title`, `html`, `plot`,
  `report`, `notebook`, `progress_bar`) apply in seconds instead of a new profile. Settings that need the data raise a
  `ValueError`. A JSON written in sensitive mode is redacted, and so is the HTML rendered from it (#24).
- `polars_data_profiling render report.json -o report.html` renders a JSON report from the command line (#24).

### Changed

- The JSON report has a `schema_version` (`"1.0"`), writes alerts as `{"type", "column", "values"}` objects instead of
  strings, and records in `value_types` the Python types of values JSON writes as strings or plain containers (dates,
  decimals, value-count keys, histograms, frames). Lists of values are written on one line (#24).

- The missing-values diagrams and the interaction scatter plots are stored as chart data (band fractions, nullity
  correlation matrix and mask, points or hexbin counts and axis ranges) instead of SVG, in the description and the JSON,
  and drawn when the report is built. `missing.<name>.matrix` is now `missing.<name>.data` (#24).

- Variable and alert anchors are the same in every process (they used Python's per-process string hash), so a
  re-rendered report links to the same anchors (#24).

- The HTML report fills the window: `html.full_width` is now `True` by default. Set it to `False` for the fixed 1400px
  column of earlier versions. Histograms, line charts and scatter plots grow with their card up to about 1.4 times their
  drawn size (#25).

- Missing values on wide tables (25 or more columns): the matrix gets a row of its own, with the count list and the
  heatmap side by side below it. The matrix gives each column at least 14px and the heatmap each cell at least 11px, so
  their rotated labels (10px and at least 8px) no longer overlap; both drawings grow with the number of columns, fill
  their card up to a cap and scroll on a narrow window rather than shrink. Small tables keep the previous layout (#25).

- Sensitive mode: the small frequency chart labels value bars "Top 1" to "Top N" and keeps the "Other values (N)" and
  missing-values labels, which hold no data. Its bars, in every mode, show their share of rows in a tooltip (#25).

## [0.3.0] - 2026-11-30

Choose how much memory a profile may use, and optionally skip the exact value counts of near-unique columns. On the
75-column, 6-million-row synthetic Parquet file of #12, the peak falls from 9.7 GB with 0.2.0's streaming settings to
4.1 GB with `engine.memory_mode="low_memory"`, and to 3.2 GB with `vars.distinct_count="approximate"` as well (Windows,
polars 2.2). Reports are unchanged by default, but large data is now profiled with the streaming engine: `memory_mode`
chooses the engine and the columns per pass from the size of the data and the available memory.

### Added

- `vars.distinct_count` setting: `"exact"` (default, unchanged reports) or `"approximate"`. In approximate mode, columns
  whose estimated distinct count exceeds `vars.value_counts_max_distinct_ratio` (default 0.5) of their values skip their
  value counts, which hold every distinct value in memory: they get no frequency table, top value, extreme values or word
  counts. Their distinct count is counted through their hashes, exact up to 65,536 distinct values and within about 0.5%
  above (shown as "≈", without a UNIQUE alert) (closes #16).
- `engine.memory_mode` setting (`auto`, `fast` or `low_memory`), which picks how queries run, never what the report
  contains. `low_memory` uses the streaming engine, 4 columns per pass and a separate select for the date sample of type
  inference. `auto`, the default, estimates the size of the data and the available memory (system and container limit)
  in about 0.1 s, picks `fast` when three times the data fits in half of that memory and `low_memory` otherwise, and
  records its choice in the report's configuration (closes #12).

### Changed

- `engine.collect_engine` and `engine.max_columns_per_pass` default to `auto`, chosen by `memory_mode`: Polars' default
  engine for small data and the streaming engine otherwise, 16 columns per pass (4 in `low_memory`). Explicit values
  still win, and `max_columns_per_pass=None` still evaluates all columns together.
- Type inference counts distinct values without `drop_nulls()` and checks parsed dates without `filter()`, so the streaming
  engine no longer buffers the input of the probe in proportion to the rows. Inferred types and counts are unchanged.
- The missing-values matrix counts non-null values per band of rows over `with_row_index`, in groups of
  `max_columns_per_pass` columns, instead of averaging a Float64 copy of every column. The matrix is unchanged.
- The large-data docs describe `POLARS_MAX_CONCURRENT_SCANS` and `POLARS_MAX_THREADS` for globs of many files.
- Type inference counts distinct values exactly for columns estimated at up to twice the largest inference threshold
  plus 10 (110 by default, was 65). `approx_n_unique` is about ten times less accurate on the streaming engine (about
  6.5% RMS, up to 19%), so the old margin could in principle misclassify a column (#17).

### Fixed

- The `auto` correlation no longer fails with `collect_engine="in-memory"` on CSV and NDJSON scans ("Series length 0
  doesn't match the DataFrame height"). The bin edges of numeric columns come from their summaries (minimum and maximum)
  instead of being computed in every crosstab query (closes #14).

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

[0.1.0]: https://github.com/andrewadlof/polars-data-profiling/releases/tag/v0.1.0
[0.2.0]: https://github.com/andrewadlof/polars-data-profiling/compare/v0.1.0...v0.2.0
[0.3.0]: https://github.com/andrewadlof/polars-data-profiling/compare/v0.2.0...v0.3.0
[0.4.0]: https://github.com/andrewadlof/polars-data-profiling/compare/v0.3.0...v0.4.0
[unreleased]: https://github.com/andrewadlof/polars-data-profiling/compare/v0.4.0...HEAD
