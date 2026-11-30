import numpy as np
import polars as pl
import pytest

from polars_data_profiling.config import Settings
from polars_data_profiling.model import duplicates
from polars_data_profiling.model.duplicates import (
    duplicate_candidates,
    duplicated_rows,
    get_duplicates,
)

KEY = "# duplicates"


def naive(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """The plain group-by over the rows, as before the hash pass."""
    return df.group_by(columns).len(name=KEY).filter(pl.col(KEY) > 1)


def frame(n: int = 2000) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    ints = rng.integers(0, 30, n)
    return pl.DataFrame(
        {
            "a": ints,
            "b": [None if i % 7 == 0 else f"s{i % 5}" for i in ints],
            "c": [None if i % 11 == 0 else float(i % 3) for i in ints],
            "l": [[int(i % 2), None] for i in ints],
        }
    )


def find(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    lf = df.lazy()
    return duplicated_rows(
        lf, columns, KEY, duplicate_candidates(lf, columns)
    ).collect()


def sorted_rows(df: pl.DataFrame) -> list[tuple]:
    return sorted(df.rows(), key=repr)


@pytest.mark.parametrize("columns", [["a"], ["a", "b", "c"], ["a", "b", "c", "l"]])
def test_same_groups_as_the_plain_group_by(columns):
    df = frame()
    result = find(df, columns)
    assert sorted_rows(result) == sorted_rows(naive(df, columns))


def test_hash_collisions_do_not_make_duplicates(monkeypatch):
    # Every row gets the same hash: the exact pass must still tell rows apart
    monkeypatch.setattr(
        duplicates, "row_hash", lambda columns: pl.col(columns[0]).hash() * 0
    )
    df = pl.DataFrame(
        {"a": [1, 2, 3, 1, None, None], "b": ["x", "y", "z", "x", None, None]}
    )
    result = find(df, ["a", "b"])
    assert sorted_rows(result) == sorted_rows(naive(df, ["a", "b"]))
    assert result.height == 2


def test_distinct_rows_have_no_duplicates():
    df = pl.DataFrame({"a": range(1000), "b": [str(i) for i in range(1000)]})
    metrics, top = get_duplicates(Settings(), df.lazy(), ["a", "b"], df.height)
    assert metrics == {"n_duplicates": 0, "p_duplicates": 0.0}
    assert top.height == 0
    assert top.columns == ["a", "b", KEY]


def test_a_column_named_like_the_hash():
    df = pl.DataFrame({"__row_hash": [1, 1, 2], "b": ["x", "x", "y"]})
    metrics, top = get_duplicates(Settings(), df.lazy(), ["__row_hash", "b"], 3)
    assert metrics["n_duplicates"] == 1
    assert top.row(0, named=True) == {"__row_hash": 1, "b": "x", KEY: 2}
