# How it works

A profile is a series of lazy Polars queries. The work is organised so that the number of times the source is read does not
grow with the number of columns.

## 1. Preprocessing

The input becomes a `LazyFrame`. NaN in float columns becomes null, so it counts as a missing value. In time-series mode the
rows are sorted by `sortby`.

## 2. Type inference: one pass

Type inference has to answer questions such as "do all non-null values of this string column parse as numbers?" or "how
many distinct values does it have?". `probe_frame` builds the expressions that answer every question the typeset may ask,
for every column, and evaluates them in a single `select`. The answers (`count`, `n_unique`, `num_ok`, `is_bool`, ...) are
attached to each column.

Distinct counts in that pass are estimates (`approx_n_unique`, a fixed-size sketch), because an exact count holds every
distinct value of its column in memory. The estimate is within about 1% on the in-memory engine but about 6.5% off on
average, and up to 19% in our tests, on the streaming engine of polars 2.2
([#17](https://github.com/andrewadlof/polars-data-profiling/issues/17)); the margin of the second pass covers both. Inference only compares them with small thresholds
(`vars.num.low_categorical_threshold`, `vars.cat.cardinality_threshold`), so a second pass counts exactly the columns whose
estimate is at most twice the largest threshold plus 10 (110 by default), and computes the date facts of the string columns whose first values parse as dates.
Frames whose columns all have many distinct values need no second pass. Columns declared in `type_schema` are not inferred:
the probe only counts their values and measures their size.

`engine.max_columns_per_pass` splits the probe, the summary rounds and the missing-values matrix into groups of columns
evaluated one after the other. On wide tables this lowers peak memory several times over (a 75-column, 3-million-row Parquet file: the probe's added
peak falls from 5.8 GB to 2.1 GB with the default groups of 16, and to 1.4 GB with groups of 8), at the cost of one read
of the source per group. `None` evaluates all columns together. `engine.memory_mode` chooses the group size (see
[Memory](#memory)).

Distinct counts are computed without dropping nulls first (`n_unique()` minus one when the column has nulls), and the
"every parsed date ..." facts without filtering, so every fact keeps the length of its column. On the streaming engine, a
select that mixes reductions with expressions that filter or slice (`drop_nulls()`, `filter().head()`) buffers its input
in proportion to the rows read. The date sample (`filter(...).head(1000)`) cannot be written that way: in `low_memory`
mode it gets a select of its own, which costs one more read per group.

The typeset then walks its relations (a tree of identity relations with inference relations between types, after
[visions](https://github.com/dylan-profiler/visions)) using those facts only. A relation that converts a column returns a new
*expression*, for example the parse of a string column as numbers, rather than converted data.

Parsing dates is expensive (one attempt per supported format), so the first pass only parses the first 1,000 non-empty values
of each string column. Columns whose sample parses get their full date facts in a second pass, which most frames never need.

The inferred types turn the input into a typed `LazyFrame`: one `select` with the conversion expression of every column.

## 3. Variable summaries: batched plans

Each statistic of a variable type is a *plan*: a generator that yields what it needs and receives the results.

```python
def describe_numeric(config, column, summary):
    response = yield Request(
        aggs={"mean": column.expr.mean(), "min": column.expr.min()}
    )
    summary["mean"] = response.values["mean"]
    ...
    response = yield Request(frames={"hist": histogram_query(column, bins)})
```

`run_plans` advances the plans of all columns in lock step. In every round it gathers the requests of every waiting plan
and, for each group of at most `engine.max_columns_per_pass` columns in turn, evaluates the group's scalar aggregations in
one `select` and its queries (value counts, histograms, character and word counts) in one `collect_all`, then sends each
plan its results. Histograms need the minimum and maximum first, so numeric columns take two rounds. A whole frame is
summarised in two or three rounds (one more with `vars.distinct_count="approximate"`, which estimates distinct counts
first), each reading the source once per group.

The summarizer maps each type to its plans, and a type runs the plans of its parent type first. A custom summarizer can add
plans (generators, batched like the built-in ones) or plain functions that materialise what they need with
`column.series()`.

## 4. Table-level statistics

Correlations, interactions, missing-value diagrams, samples and duplicates are each one or a few queries:

- Pearson and Spearman coefficients of every pair in one `select`, each on the rows where both values are present.
- Cramér's V from lazy cross-tabulations, collected together.
- The missing-values matrix from a group-by over at most 200 bands of rows, not from the full null mask.
- Duplicates from a group-by over a 64-bit hash of each row; only the rows whose hash occurs more than once are then
  grouped by their values, so collisions cannot create duplicates. Frames without duplicates stop after the hash pass.
- Interaction scatter plots from every k-th row, so at most 10,000 points per pair are collected.

## Shared scans

Queries collected together share a single read of the source: the preprocessed and typed frames carry a `cache()` node, so
one `collect_all` reads the source once. Profiling a 1,000,000-row, 15-column LazyFrame reads its source 10 times. Without the
shared cache it reads it 255 times (once per query, each projected to the columns it needs).

The cache holds the columns of a round in memory. For very large Parquet sources, where projected reads are cheap and memory is
the constraint, turn it off and let Polars stream:

```python
ProfileReport(lf, engine={"share_scans": False, "collect_engine": "streaming"})
```

## Memory

`engine.memory_mode` picks how queries run, never what the report contains. `fast` uses Polars' default engine for small
data and the streaming engine otherwise, with 16 columns per pass. `low_memory` uses the streaming engine, 4 columns per
pass, and separate selects for the date sample. `auto` (the default) estimates the size of the data and the available
memory and picks `fast` when three times the data fits in half of that memory. Explicit `collect_engine` and
`max_columns_per_pass` values always win.

State that grows with the rows remains in two places: the exact value counts of near-unique columns (each holds every
distinct value) and the exact quantiles of numeric columns (each holds every value). Fewer columns per pass hold fewer of
them at once.

### Near-unique columns

The value counts of a column are a group-by of its values: they give its distinct and unique counts, top values,
frequency table, smallest and largest values, entropy (imbalance) and chi-square statistic. For a near-unique column the
group-by holds about one entry per row. An exact distinct count would hold as much, so the only lighter alternative is an
estimate.

`vars.distinct_count` chooses between the two. `"exact"`, the default, counts the values of every column.
`"approximate"` skips the group-by of near-unique columns: those whose estimated distinct count (`approx_n_unique`) exceeds
`vars.value_counts_max_distinct_ratio` of their values (0.5 by default) and inference's exact count bound (110 by default),
so small columns and those near a type threshold are always counted. A skipped column, flagged by `value_counts_skipped`
in its description:

- has its distinct values counted through their hashes. Up to 65,536 distinct values every hash is counted, which is
  exact. Above that, the values whose hash falls in a slice of the hash range expected to hold 65,536 of them are
  counted, and the count is scaled up to the whole range: about 0.5% off on any engine, shown as "≈ 3,795,387" and
  flagged by `n_distinct_estimated`. Either way only about 65,536 hashes are held in memory.
- has no frequency table, top value, extreme values, imbalance or chi-square, and no word counts: the words of a
  near-unique text column are mostly as distinct as its values, so their counts would hold as much memory. The report
  shows "Words: Not counted", and the description `word_counts_skipped`.
- knows its unique count (values that occur once) only when its exact distinct count equals its number of values; it
  reads "Not counted" otherwise. The UNIQUE alert is raised on exact counts only.
- gets strict monotonicity from `diff()` when its distinct count is an estimate.

The count shown is not `approx_n_unique` itself, which is about 6.5% off on average, and up to 19% in our tests, on the
streaming engine of polars 2.2 ([#17](https://github.com/andrewadlof/polars-data-profiling/issues/17)).

The missing-values matrix counts the non-null values of each column in at most 200 bands of rows, through a group-by over
`with_row_index`, so it holds one count per band and column.

### Many files

On a glob of many Parquet files, Polars reads several files at once, which multiplies the memory of every pass. Limit it
with environment variables set before Polars is imported:

```bash
POLARS_MAX_CONCURRENT_SCANS=1 python profile.py   # one file at a time
POLARS_MAX_THREADS=2 python profile.py            # fewer threads, fewer buffers
```

## What still materialises data

Some statistics need the values themselves, in order:

- time series (stationarity, seasonality, ACF/PACF) collect the series of each time-series column.
- file and image columns read the files they point to.
- Kendall's tau collects the numeric columns.

Everything else is aggregated by Polars before it reaches Python.

## Charts

Charts are drawn as inline SVG from small specs (histogram counts, value counts, matrices). There is no matplotlib backend
and no images are embedded.

The description holds the data of every chart, never SVG. Most charts are drawn from the statistics; the missing-values
diagrams and the interaction scatter plots, which need the frame, keep what they draw (band fractions, the nullity
correlation matrix, points or hexbin counts) in `missing` and `scatter`. Hexbin counts are taken at describe time, in
the plot's unit coordinates, so their size does not depend on the number of rows. All charts are drawn when the report
is built, which is what lets `ProfileReport.from_json` re-render a report with the installed renderer and no data.
