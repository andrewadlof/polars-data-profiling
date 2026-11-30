"""engine.memory_mode: how queries trade memory for speed, never the report."""

import json

import numpy as np
import polars as pl
import pytest

from polars_data_profiling import ProfileReport
from polars_data_profiling.config import Settings
from polars_data_profiling.model import missing
from polars_data_profiling.model.probe import probe_frame
from polars_data_profiling.utils import memory
from polars_data_profiling.utils.memory import DataSize, resolve_engine

from .conftest import run_describe

GB = 1 << 30


def with_nulls(df: pl.DataFrame) -> pl.DataFrame:
    """Every column of ``df`` with a null in every fifth row."""
    return df.with_columns(
        pl.when(pl.int_range(pl.len()) % 5 == 0)
        .then(None)
        .otherwise(pl.all())
        .name.keep()
    )


@pytest.mark.parametrize("mode", ["fast", "low_memory"])
def test_distinct_counts_exclude_nulls(mode):
    config = Settings()
    config.engine.memory_mode = mode
    df = pl.DataFrame(
        {
            "s": [str(i % 7) for i in range(100)],
            "f": [float(i % 3) for i in range(100)],
            "all_null": pl.Series([None] * 100, dtype=pl.String),
            "no_null": [i % 4 for i in range(100)],
        }
    )
    df = with_nulls(df.drop("no_null")).hstack(df.select("no_null"))
    _, columns = probe_frame(config, df.lazy())
    for name in df.columns:
        expected = df.get_column(name).drop_nulls().n_unique()
        assert columns[name].facts["n_unique"] == expected, name
    assert columns["s"].source_facts["num_n_unique"] == 7


def test_low_memory_gives_the_same_profile(mixed_df):
    data = with_nulls(mixed_df.drop("list"))
    reports = {}
    for mode in ("fast", "low_memory"):
        config = Settings(progress_bar=False)
        config.engine.memory_mode = mode
        config.engine.collect_engine = "streaming"
        reports[mode] = run_describe(data.lazy(), config)
    fast, low = reports["fast"], reports["low_memory"]
    for name, variable in fast.variables.items():
        assert low.variables[name]["type"] == variable["type"], name
        assert low.variables[name]["n_distinct"] == variable["n_distinct"], name
        assert low.variables[name]["n_missing"] == variable["n_missing"], name
    assert low.missing["matrix"] == fast.missing["matrix"]


@pytest.mark.parametrize("max_columns", [None, 1, 3])
@pytest.mark.parametrize("n_rows", [0, 7, 1000])
def test_missing_matrix_counts_per_band(monkeypatch, max_columns, n_rows):
    rng = np.random.default_rng(1)
    data = pl.DataFrame(
        {f"c{i}": np.where(rng.random(n_rows) < i / 5, None, 1.0) for i in range(5)}
    )
    captured = {}
    monkeypatch.setattr(
        missing,
        "plot_missing_matrix",
        lambda config, notnull, columns, nrows: captured.setdefault("m", notnull),
    )
    config = Settings()
    config.engine.max_columns_per_pass = max_columns
    missing.missing_matrix(config, data.lazy(), n_rows, dict.fromkeys(data.columns))

    # The previous query: the mean of is_not_null over each band of rows
    n_bands = max(1, min(missing.MAX_MATRIX_BANDS, n_rows))
    expected = np.ones((n_bands, data.width))
    band = (pl.int_range(pl.len(), dtype=pl.Int64) * n_bands // max(n_rows, 1)).alias(
        "__band"
    )
    shares = (
        data.select(band, pl.all().is_not_null().cast(pl.Float64))
        .group_by("__band")
        .mean()
        .sort("__band")
    )
    expected[shares.get_column("__band").to_numpy()] = shares.drop("__band").to_numpy()
    np.testing.assert_allclose(captured["m"], expected)


@pytest.mark.parametrize(
    ("n_bytes", "available", "mode", "engine", "max_columns"),
    [
        (GB // 100, 16 * GB, "fast", "auto", 16),  # small: Polars chooses
        (2 * GB, 16 * GB, "fast", "streaming", 16),  # 3x fits in half
        (4 * GB, 16 * GB, "low_memory", "streaming", 4),  # 3x does not
        (GB // 100, None, "fast", "auto", 16),  # memory unknown
    ],
)
def test_auto_mode_follows_the_estimate(
    monkeypatch, n_bytes, available, mode, engine, max_columns
):
    monkeypatch.setattr(memory, "estimate_size", lambda frame: DataSize(10, n_bytes))
    monkeypatch.setattr(memory, "available_memory", lambda: available)
    resolved = resolve_engine(Settings(), pl.LazyFrame({"a": [1]})).engine
    assert resolved.memory_mode == mode
    assert resolved.collect_engine == engine
    assert resolved.max_columns_per_pass == max_columns


def test_explicit_settings_override_the_mode(monkeypatch):
    def fail(frame):
        raise AssertionError("the data is not measured when nothing depends on it")

    monkeypatch.setattr(memory, "estimate_size", fail)
    config = Settings()
    config.engine.memory_mode = "low_memory"
    config.engine.max_columns_per_pass = None
    resolved = resolve_engine(config, pl.LazyFrame({"a": [1]})).engine
    assert resolved.collect_engine == "streaming"
    assert resolved.max_columns_per_pass is None

    config = Settings()
    config.engine.memory_mode = "fast"
    config.engine.collect_engine = "in-memory"
    resolved = resolve_engine(config, pl.LazyFrame({"a": [1]})).engine
    assert (resolved.collect_engine, resolved.max_columns_per_pass) == ("in-memory", 16)


def test_report_records_the_chosen_settings():
    report = ProfileReport(
        pl.DataFrame({"a": [1, 2, 3]}),
        progress_bar=False,
        engine={"memory_mode": "low_memory"},
    )
    package = report.get_description().package
    engine = json.loads(package["polars_data_profiling_config"])["engine"]
    assert engine["memory_mode"] == "low_memory"
    assert engine["collect_engine"] == "streaming"
    assert engine["max_columns_per_pass"] == 4
    # The report's own settings keep "auto"
    assert report.config.engine.max_columns_per_pass == "auto"


def test_estimate_size():
    df = pl.DataFrame({"a": list(range(50_000)), "b": ["x" * 10] * 50_000})
    size = memory.estimate_size(df.lazy())
    assert size.n_rows == 50_000
    assert size.n_bytes == pytest.approx(df.estimated_size(), rel=0.2)
    assert memory.estimate_size(df) == DataSize(50_000, df.estimated_size())


def test_available_memory_is_positive_or_unknown():
    available = memory.available_memory()
    assert available is None or available > 0


def test_max_columns_per_pass_accepts_auto_none_and_numbers():
    assert Settings().engine.max_columns_per_pass == "auto"
    assert (
        Settings()
        .update({"engine": {"max_columns_per_pass": 8}})
        .engine.columns_per_pass
        == 8
    )
    assert (
        Settings()
        .update({"engine": {"max_columns_per_pass": None}})
        .engine.columns_per_pass
        is None
    )
    with pytest.raises(ValueError):
        Settings().update({"engine": {"memory_mode": "tiny"}})
