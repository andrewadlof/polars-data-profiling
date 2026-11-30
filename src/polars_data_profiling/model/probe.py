"""Facts about every column, computed in one or two lazy passes, for type inference.

Type inference asks questions such as "do all non-null values of this string
column parse as numbers?" or "how many distinct values does it have?". Rather
than evaluating each question on a materialised series (one pass over the data
per question and per column), :func:`probe_frame` builds the expressions that
answer every question the typeset may ask, for every column, and evaluates them
in a single ``LazyFrame.select``. The typeset then walks its relations on
:class:`InferenceColumn` objects that carry these facts, and transformers
return new *expressions* (e.g. the parse of a string column as numbers) rather
than converted data.

Memory: an exact distinct count keeps a hash set of every value of its column,
and one select holds the sets of all columns at once. Inference only compares
distinct counts with small thresholds, so the first pass estimates them
(``approx_n_unique``, a fixed-size sketch) and a second pass counts exactly the
columns estimated close to or below a threshold (see
:func:`exact_count_bound`). Columns whose type the user declared get only the
facts the profile needs from them.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace
from typing import Any

import polars as pl

from polars_data_profiling.config import Settings
from polars_data_profiling.model import expressions as ex
from polars_data_profiling.model.engine import chunks
from polars_data_profiling.utils.collect import collect


@dataclass(frozen=True)
class InferenceColumn:
    """A column as the typeset sees it during inference.

    Attributes:
        name: the column name.
        expr: expression producing the column's current representation from
            the preprocessed frame (``pl.col(name)`` before any conversion).
        dtype: the dtype ``expr`` evaluates to.
        facts: facts about the current representation: ``count`` (non-null
            values), ``n_unique`` (distinct non-null values) and the
            dtype-specific facts computed by :func:`probe_frame`.
        source_facts: all facts computed for the column, as stored before any
            conversion.
        frame: the preprocessed frame, for the rare checks that cannot be
            expressed in Polars (files on disk, image headers).
    """

    name: str
    expr: pl.Expr
    dtype: pl.DataType
    facts: dict[str, Any] = field(default_factory=dict)
    source_facts: dict[str, Any] = field(default_factory=dict)
    frame: pl.LazyFrame | None = None

    def converted(
        self, expr: pl.Expr, dtype: pl.DataType, facts: dict[str, Any] | None = None
    ) -> InferenceColumn:
        """This column under a new representation."""
        return replace(
            self, expr=expr, dtype=dtype, facts=self.facts if facts is None else facts
        )

    def distinct_values(self) -> list[Any]:
        """The distinct non-null values (materialised; used by File and Image)."""
        if self.frame is None:
            return []
        unique = self.frame.select(self.expr.drop_nulls().unique())
        return collect(unique).to_series().to_list()


def _autocorrelation(expr: pl.Expr, lag: int) -> pl.Expr:
    """Pearson correlation of the values with their lag, on complete pairs."""
    lagged = expr.shift(lag)
    complete = expr.is_not_null() & lagged.is_not_null()
    return pl.corr(expr.filter(complete), lagged.filter(complete))


def exact_count_bound(config: Settings) -> int:
    """Estimated distinct counts at or below this bound are counted exactly.

    Inference compares distinct counts with ``vars.num.low_categorical_threshold``
    and ``vars.cat.cardinality_threshold``. A column is taken to be above them
    when its estimate exceeds twice the largest threshold plus 10 (110 with the
    defaults), so only an overestimate of more than 100% can misclassify one.
    The relative error of ``approx_n_unique`` is under 1% on the in-memory
    engine, but about 6.5% (RMS, up to 19% in 300 trials) on the streaming
    engine of polars 2.2 (#17). Below the bound the count is exact, and cheap:
    the hash set of a low-cardinality column is small.
    """
    threshold = max(
        config.vars.num.low_categorical_threshold,
        config.vars.cat.cardinality_threshold,
    )
    return 2 * threshold + 10


def _distinct_counts(name: str, dtype: pl.DataType, exact: bool) -> dict[str, pl.Expr]:
    """Distinct non-null values of a column (and of its parse as numbers)."""

    def distinct(expr: pl.Expr) -> pl.Expr:
        # Both count null as a value. Subtracting it, rather than dropping the
        # nulls first, keeps every fact the length of the frame (see
        # _evaluate_facts).
        count = expr.n_unique() if exact else expr.approx_n_unique()
        return count - expr.null_count().gt(0).cast(pl.UInt32)

    col = pl.col(name)
    counts: dict[str, pl.Expr] = {}
    if ex.is_hashable_dtype(dtype) and dtype != pl.Null:
        counts["n_unique"] = distinct(col)
    if ex.is_string_dtype(dtype):
        counts["num_n_unique"] = distinct(ex.parse_numeric(col))
    return counts


def _declared_facts(name: str, dtype: pl.DataType) -> dict[str, pl.Expr]:
    """The facts of a column whose type the user declared.

    The declared type replaces inference, so only the non-null count (a column
    without values is inferred all the same) and the memory size are needed.
    """
    col = pl.col(name)
    facts: dict[str, pl.Expr] = {"count": col.count()}
    size = ex.estimated_size(col, dtype)
    if size is not None:
        facts["memory_size"] = size
    return facts


def _column_facts(
    config: Settings, name: str, dtype: pl.DataType
) -> dict[str, pl.Expr]:
    """The fact expressions of one column (distinct counts are estimates)."""
    col = pl.col(name)
    facts = _declared_facts(name, dtype)
    facts.update(_distinct_counts(name, dtype, exact=False))

    timeseries = config.vars.timeseries
    if ex.is_numeric_dtype(dtype) and timeseries.active:
        values = col.cast(pl.Float64)
        for lag in timeseries.lags:
            facts[f"autocorr_{lag}"] = _autocorrelation(values, lag)

    if ex.is_string_dtype(dtype):
        stripped = col.str.strip_chars()
        mapping = {k.lower(): v for k, v in config.vars.bool.mappings.items()}
        facts["is_bool"] = col.str.to_lowercase().is_in(list(mapping)).all()

        # Numbers: every value must convert (as pandas' astype(float) requires)
        raw_number = stripped.cast(pl.Float64, strict=False)
        number = ex.parse_numeric(col)
        facts["num_ok"] = (raw_number.is_not_null() | col.is_null()).all()
        facts["num_count"] = number.count()
        if timeseries.active:
            for lag in timeseries.lags:
                facts[f"num_autocorr_{lag}"] = _autocorrelation(number, lag)

        # Dates are expensive to parse (one attempt per format), so this pass
        # only parses the first non-empty values; the columns whose sample
        # parses get the full date facts in a second pass (_date_facts).
        sample = col.filter(stripped != "").head(DATE_SAMPLE_SIZE)
        facts["dt_sample_ok"] = ex.parse_datetime(sample).is_not_null().all()

        if config.vars.url.active:
            facts["is_url"] = col.str.contains(ex.URL_LIKE_PATTERN).all()
        if config.vars.path.active:
            facts["is_abspath"] = col.str.contains(ex.ABSOLUTE_PATH_PATTERN).all()
    return facts


# Non-empty values of a string column parsed as dates in the first pass.
DATE_SAMPLE_SIZE = 1000


def _date_facts(name: str) -> dict[str, pl.Expr]:
    """Full-column date facts of a string column whose sample parsed as dates.

    Every non-empty value must parse; empty strings become missing values.
    The distinct count is an estimate: no inference threshold applies to it.
    """
    col = pl.col(name)
    date = ex.parse_datetime(col)
    parsed = date.is_not_null()
    number = ex.parse_numeric(col)
    # "All parsed values ..." is written without a filter, keeping the length
    return {
        "dt_ok": (parsed | col.is_null() | (col.str.strip_chars() == "")).all(),
        "dt_count": date.count(),
        "dt_n_unique": date.approx_n_unique() - date.null_count().gt(0).cast(pl.UInt32),
        "dt_digits": (~parsed | col.str.contains(r"\d")).all(),
        "dt_plain_numbers": (~parsed | number.is_not_null()).all(),
    }


def _changes_length(fact: str) -> bool:
    """Whether a fact's expression filters or slices its column.

    On the streaming engine, a select that mixes such expressions with plain
    reductions buffers its input in proportion to the rows read.
    """
    return fact == "dt_sample_ok" or "autocorr_" in fact


def _evaluate_facts(
    frame: pl.LazyFrame,
    facts: dict[str, dict[str, pl.Expr]],
    max_columns_per_pass: int | None = None,
    separate_length_changing: bool = False,
) -> dict[str, dict[str, Any]]:
    """Evaluate the fact expressions of several columns.

    The facts of at most ``max_columns_per_pass`` columns go in one select (all
    of them when ``None``). The selects run one after the other, so only the
    aggregation state of one group is held at a time. With
    ``separate_length_changing``, the facts that filter or slice their column
    (see :func:`_changes_length`) get a select of their own in each group:
    slower, but the streaming engine then does not buffer the input.
    """
    values: dict[str, dict[str, Any]] = {name: {} for name in facts}
    for group in chunks(list(facts), max_columns_per_pass):
        selects: dict[bool, list[tuple[str, str, pl.Expr]]] = {False: [], True: []}
        for name in group:
            for fact, expr in facts[name].items():
                separate = separate_length_changing and _changes_length(fact)
                selects[separate].append((name, fact, expr))
        for items in selects.values():
            if not items:
                continue
            exprs = [expr.alias(f"__fact_{i}") for i, (*_, expr) in enumerate(items)]
            row = collect(frame.select(exprs)).row(0)
            for (name, fact, _), value in zip(items, row):
                values[name][fact] = value
    return values


def probe_frame(
    config: Settings,
    frame: pl.LazyFrame,
    schema: pl.Schema | None = None,
    declared: Collection[str] = (),
) -> tuple[int, dict[str, InferenceColumn]]:
    """Compute the inference facts of every column.

    The first pass computes every fact, with estimated distinct counts. A second
    pass, over the columns that need it, counts exactly the distinct values of
    the columns estimated at or below :func:`exact_count_bound`, and computes
    the date facts of the string columns whose first values parse as dates.
    Frames whose columns all have many distinct values need no second pass.

    Args:
        config: report settings.
        frame: the preprocessed LazyFrame.
        schema: its schema, if already known.
        declared: columns whose type the user declared (``type_schema``). They
            get only their count and memory size, unless they have no values:
            the declared type does not apply then, and they are inferred.

    Returns:
        The number of rows and an :class:`InferenceColumn` per column.
    """
    schema = schema if schema is not None else frame.collect_schema()
    max_columns = config.engine.columns_per_pass
    separate = config.engine.low_memory
    facts_exprs = {
        name: (
            _declared_facts(name, dtype)
            if name in declared
            else _column_facts(config, name, dtype)
        )
        for name, dtype in schema.items()
    }
    facts_exprs["__table"] = {"n": pl.len()}
    by_column = _evaluate_facts(frame, facts_exprs, max_columns, separate)
    n_rows = int(by_column.pop("__table")["n"])

    bound = exact_count_bound(config)
    second_pass: dict[str, dict[str, pl.Expr]] = {}
    for name, facts in by_column.items():
        dtype = schema[name]
        if name in declared:
            if not facts.get("count"):
                # No values: inferred after all, from the facts inference reads
                second_pass[name] = {
                    key: expr
                    for key, expr in _column_facts(config, name, dtype).items()
                    if key not in facts
                } | _distinct_counts(name, dtype, exact=True)
            continue
        # Exact counts where a threshold may apply: an estimate of 0 is exact,
        # and the numbers parsed from strings count only if all values parse
        exprs = {
            key: expr
            for key, expr in _distinct_counts(name, dtype, exact=True).items()
            if 0 < (facts.get(key) or 0) <= bound
            and (key != "num_n_unique" or facts.get("num_ok"))
        }
        if facts.get("dt_sample_ok"):
            exprs.update(_date_facts(name))
        if exprs:
            second_pass[name] = exprs
    second = _evaluate_facts(frame, second_pass, max_columns, separate)
    for name, facts in second.items():
        by_column[name].update(facts)

    columns = {}
    for name, dtype in schema.items():
        facts = by_column[name]
        facts["n"] = n_rows
        if config.vars.timeseries.active:
            facts["autocorr"] = [
                facts.get(f"autocorr_{lag}") for lag in config.vars.timeseries.lags
            ]
            facts["num_autocorr"] = [
                facts.get(f"num_autocorr_{lag}") for lag in config.vars.timeseries.lags
            ]
        columns[name] = InferenceColumn(
            name=name,
            expr=pl.col(name),
            dtype=dtype,
            facts={
                "n": n_rows,
                "count": facts.get("count", 0),
                "n_unique": facts.get("n_unique"),
                "autocorr": facts.get("autocorr", []),
                **{k: v for k, v in facts.items() if k.startswith("is_")},
            },
            source_facts=facts,
            frame=frame,
        )
    return n_rows, columns
