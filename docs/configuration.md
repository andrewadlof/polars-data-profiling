# Configuration

Settings come from, in increasing order of precedence:

1. a preset: `minimal=True` or `config_file="my_config.yaml"`
2. a group: `explorative=True`, `sensitive=True`
3. a `Settings` object: `config=Settings(...)`
4. keyword arguments: `title="..."`, `samples={"head": 5}`, ...

```python
from polars_data_profiling import ProfileReport
from polars_data_profiling.config import Settings

ProfileReport(
    df,
    title="Orders",
    correlations={"pearson": {"calculate": True}},
    vars={"cat": {"words": False}},
    samples={"head": 5, "tail": 0},
)
```

Nested settings are merged, so `vars={"cat": {"words": False}}` changes one setting and keeps the others. Setting a section
to `None` turns it off: `samples=None`, `duplicates=None`, `correlations=None`, `interactions=None`, `missing_diagrams=None`.

The defaults are in
[`config_default.yaml`](https://github.com/andrewadlof/polars-data-profiling/blob/main/src/polars_data_profiling/config_default.yaml)
and the minimal preset in
[`config_minimal.yaml`](https://github.com/andrewadlof/polars-data-profiling/blob/main/src/polars_data_profiling/config_minimal.yaml).

## Frequently used settings

| Setting                                    | Default  | Meaning                                                              |
| ------------------------------------------ | -------- | -------------------------------------------------------------------- |
| `title`                                    | `Profiling Report` | Title of the report                                        |
| `infer_dtypes`                             | `True`   | Infer types from the values. `False` uses the dtypes as stored       |
| `vars.num.low_categorical_threshold`       | `5`      | Numeric columns with at most this many distinct values are categories |
| `vars.cat.cardinality_threshold`           | `50`     | String columns with more distinct values are text                    |
| `vars.cat.length` / `characters` / `words` | `True`   | Length, Unicode and word statistics of categories                    |
| `vars.text.length` / `characters` / `words` | `True`  | The same for text                                                    |
| `vars.bool.mappings`                       | yes/no, t/f, y/n, true/false | Strings read as booleans                         |
| `vars.url.active`, `vars.path.active`      | `False`  | Detect URL and path columns (on in `explorative`)                    |
| `vars.timeseries.active`                   | `False`  | Time-series mode (`tsmode=True`)                                     |
| `vars.distinct_count`                      | `exact`  | `exact` or `approximate`: near-unique columns skip their value counts and word counts (no frequency table, top values or word cloud), which lowers memory on large data. Their distinct count stays exact up to 65,536 distinct values and is an estimate within about 0.5% above (see [How it works](architecture.md#near-unique-columns)) |
| `vars.value_counts_max_distinct_ratio`     | `0.5`    | With `approximate`: the share of distinct values above which a column counts as near-unique |
| `correlations.<name>.calculate`            | `auto` only | `auto`, `pearson`, `spearman`, `kendall`, `cramers`               |
| `interactions.continuous`                  | `True`   | Scatter plots between numeric columns                                |
| `missing_diagrams`                         | all on   | `bar`, `matrix`, `heatmap`                                           |
| `samples.head` / `tail` / `random`         | 10, 10, 0 | Rows shown in the report                                            |
| `duplicates.head`                          | `10`     | Most frequent duplicate rows shown                                   |
| `duplicates.count`                         | `True`   | Count duplicate rows, also when none are shown (on in `sensitive`, off in `minimal` and with `duplicates=None`) |
| `plot.histogram.bins`                      | `50`     | Histogram bins (`0`: numpy's "auto" rule, capped by `max_bins`)      |
| `html.style.theme`                         | light    | `light`, `dark` or `auto`                                            |
| `html.minify_html`                         | `True`   | Minify the HTML                                                      |
| `html.full_width`                          | `True`   | The page fills the window. `False` keeps the fixed 1400px column of 0.3.0 and earlier |

A report re-rendered from its JSON (`ProfileReport.from_json`) takes only the presentation settings: `title`, `html.*`,
`plot.*` (except `plot.histogram.bins`, `max_bins` and `density`, `plot.cat_freq.max_unique` and
`plot.scatter_threshold`), `report.*`, `notebook.*` and `progress_bar`. See [Usage](usage.md#re-rendering-a-report-from-its-json).

## Query execution

| Setting                       | Default | Meaning                                                                         |
| ----------------------------- | ------- | ------------------------------------------------------------------------------- |
| `engine.memory_mode`          | `auto`  | How queries trade memory for speed: `fast`, `low_memory`, or `auto` to choose from the size of the data. Never changes the report |
| `engine.share_scans`          | `True`  | Queries collected together read the source once (a shared `cache()` node)       |
| `engine.collect_engine`       | `auto`  | Polars engine used to collect: `in-memory`, `streaming` or `gpu`. `auto`: chosen by `memory_mode` |
| `engine.max_columns_per_pass` | `auto`  | Most columns aggregated in one pass (inference, summaries and the missing-values matrix). `auto`: 16, or 4 in `low_memory`. `None`: all columns |

The modes set the other two settings unless they are given explicitly:

| `memory_mode` | `collect_engine` (when `auto`)                         | `max_columns_per_pass` (when `auto`) | Filtering facts in their own select |
| ------------- | ------------------------------------------------------ | ------------------------------------ | ----------------------------------- |
| `fast`        | Polars' default for data under 1 GB that fits five times in half of the available memory, `streaming` otherwise | 16 | no |
| `low_memory`  | `streaming`                                            | 4                                    | yes                                 |
| `auto`        | `fast` when three times the data fits in half of the available memory, `low_memory` otherwise | | |

`auto` estimates the data from its row count (Parquet answers from its metadata) and the size of its first 10,000 rows, and
the available memory from the system and the container limit (cgroups), in about a tenth of a second. The settings it
chooses are recorded in the report's configuration (`description.package["polars_data_profiling_config"]`), so a run can
be reproduced with them.

See [How it works](architecture.md#memory) for the trade-offs.

## Environment variables

`Settings` reads environment variables with the `PROFILE_` prefix, for example `PROFILE_TITLE="Nightly"`.
