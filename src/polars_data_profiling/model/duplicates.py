"""Duplicate rows.

Grouping by the rows themselves keeps every distinct row in a hash table: a
copy of the data when most rows are distinct. Duplicates are found in two
steps instead:

1. :func:`duplicate_candidates` groups the rows by a 64-bit hash, which keeps
   16 bytes per distinct row, and returns the hashes seen more than once. Most
   frames have none, and stop there.
2. :func:`duplicated_rows` groups by their values only the rows with one of
   these hashes. Rows that merely share a hash (a collision) end up in groups
   of one and are dropped, so the result is exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from typing import Any

import polars as pl

from polars_data_profiling.config import Settings
from polars_data_profiling.utils.collect import collect, collect_all

# Multiplier combining the column hashes (the 64-bit FNV prime).
_MIX = 0x100000001B3


def row_hash(columns: Sequence[str]) -> pl.Expr:
    """A 64-bit hash of each row over ``columns``.

    Each column is hashed on its own (with its position as seed) and the hashes
    are combined. Hashing ``pl.struct(columns)`` gives the same kind of result
    but builds the struct of every column first, which costs about as much
    memory as the rows themselves.
    """
    hashes = [pl.col(name).hash(seed=i) for i, name in enumerate(columns)]
    return reduce(lambda acc, h: acc * _MIX + h, hashes[1:], hashes[0])


def duplicate_candidates(df: pl.LazyFrame, columns: Sequence[str]) -> pl.Series:
    """The row hashes seen more than once."""
    hashes = df.select(row_hash(columns).alias("hash"))
    candidates = hashes.group_by("hash").len().filter(pl.col("len") > 1)
    return collect(candidates.select("hash")).to_series()


def duplicated_rows(
    df: pl.LazyFrame, columns: Sequence[str], key: str, candidates: pl.Series
) -> pl.LazyFrame:
    """The rows that occur more than once, with their count in ``key``.

    Only the rows whose hash is among ``candidates`` are grouped.
    """
    return (
        df.filter(row_hash(columns).is_in(candidates.implode()))
        .group_by(columns)
        .len(name=key)
        .filter(pl.col(key) > 1)
    )


def get_duplicates(
    config: Settings,
    df: pl.LazyFrame,
    supported_columns: Sequence[str],
    n_rows: int,
) -> tuple[dict[str, Any], pl.DataFrame | None]:
    """The most frequent duplicated rows (see the module docstring).

    Args:
        config: report settings.
        df: the frame.
        supported_columns: the columns that identify a row.
        n_rows: number of rows of the frame.

    Returns:
        ``n_duplicates`` (the number of distinct rows that occur more than once)
        and ``p_duplicates`` when ``duplicates.count`` is on, and the
        ``duplicates.head`` most frequent of these rows with their number of
        occurrences (``None`` when ``head`` is 0, so that no row is shown).
    """
    n_head = config.duplicates.head
    count_only = n_head <= 0
    metrics: dict[str, Any] = {}
    if count_only and not config.duplicates.count:
        return metrics, None
    schema = df.collect_schema()
    key = config.duplicates.key
    if key in schema:
        raise ValueError(
            f"Duplicates key ({key}) may not be part of the DataFrame. Either change the "
            f" column name in the DataFrame or change the 'duplicates.key' parameter."
        )
    columns = list(supported_columns)
    if not columns or n_rows == 0:
        metrics["n_duplicates"] = 0
        metrics["p_duplicates"] = 0.0
        return metrics, None

    candidates = duplicate_candidates(df, columns)
    groups = duplicated_rows(df, columns, key, candidates)
    if candidates.is_empty():
        # No two rows share a hash: no duplicates, and no second pass
        metrics["n_duplicates"] = 0
        metrics["p_duplicates"] = 0.0
        top = None if count_only else pl.DataFrame(schema=groups.collect_schema())
        return metrics, top

    if count_only:
        n_duplicates = collect(groups.select(pl.len())).item()
        metrics["n_duplicates"] = int(n_duplicates)
        metrics["p_duplicates"] = n_duplicates / n_rows
        return metrics, None

    counts, top = collect_all(
        [
            groups.select(pl.len()),
            groups.sort(key, descending=True, maintain_order=True).head(n_head),
        ]
    )
    n_duplicates = counts.item()
    metrics["n_duplicates"] = int(n_duplicates)
    metrics["p_duplicates"] = n_duplicates / n_rows
    return metrics, top
