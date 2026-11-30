"""vars.value_counts_max_distinct_ratio: no exact value counts for near-unique columns."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from polars_data_profiling import ProfileReport, compare
from polars_data_profiling.config import Settings

from .conftest import run_describe

N = 3000


@pytest.fixture
def near_unique() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "id": np.arange(N),
            "text": [f"user {i} wrote {rng.integers(1e9)}" for i in range(N)],
            "float": rng.normal(size=N),
            "when": [
                dt.datetime(2020, 1, 1) + dt.timedelta(minutes=i) for i in range(N)
            ],
            "num_str": [str(i * 7) for i in range(N)],
            "code": rng.choice(["a", "b", "c"], N).tolist(),
            "third": [i // 3 for i in range(N)],
        }
    ).with_columns(
        pl.when(pl.col("id") % 10 == 0)
        .then(None)
        .otherwise(pl.col("text"))
        .alias("text")
    )


def skipping(ratio: float = 0.5, **engine) -> Settings:
    config = Settings(progress_bar=False)
    config.vars.value_counts_max_distinct_ratio = ratio
    for key, value in engine.items():
        setattr(config.engine, key, value)
    return config


SKIPPED = {"id", "text", "float", "when", "num_str"}


@pytest.mark.parametrize("collect_engine", ["in-memory", "streaming"])
def test_near_unique_columns_skip_their_value_counts(near_unique, collect_engine):
    exact = run_describe(near_unique.lazy(), Settings(progress_bar=False))
    d = run_describe(near_unique.lazy(), skipping(collect_engine=collect_engine))
    assert {
        k for k, v in d.variables.items() if v.get("value_counts_skipped")
    } == SKIPPED
    for name, v in d.variables.items():
        e = exact.variables[name]
        assert v["type"] == e["type"], name
        assert v["n_missing"] == e["n_missing"], name
        if name not in SKIPPED:
            assert v["n_distinct"] == e["n_distinct"]
            assert "n_distinct_estimated" not in v
            continue
        # Fewer than HASH_SAMPLE distinct values: every hash is counted
        assert v["n_distinct"] == e["n_distinct"], name
        assert v["n_distinct_estimated"] is True
        assert v["n_unique"] is None and v["p_unique"] is None
        assert v["is_unique"] is False
        assert v["value_counts_without_nan"] == {}
        assert v["value_counts_index_sorted"] == {}
        assert 0 < v["p_distinct"] <= 1
    # Strict monotonicity no longer comes from the distinct count
    for name in ("id", "float", "num_str"):
        for key in ("monotonic_increase_strict", "monotonic_decrease_strict"):
            assert d.variables[name][key] == exact.variables[name][key], (name, key)


def test_estimates_raise_no_unique_alert(near_unique):
    d = run_describe(near_unique.lazy(), skipping())
    assert not [a for a in d.alerts if "unique values" in str(a)]
    exact = run_describe(near_unique.lazy(), Settings(progress_bar=False))
    assert [a for a in exact.alerts if "unique values" in str(a)]


def test_off_by_default_keeps_the_report(near_unique):
    d = run_describe(near_unique.lazy(), Settings(progress_bar=False))
    assert not any("value_counts_skipped" in v for v in d.variables.values())


def test_small_columns_are_always_counted():
    # At or below inference's exact count bound, even at a ratio of 0
    df = pl.DataFrame({"a": [f"v{i}" for i in range(40)], "b": list(range(40))})
    d = run_describe(df.lazy(), skipping(ratio=0.0))
    assert not any(v.get("value_counts_skipped") for v in d.variables.values())
    assert d.variables["a"]["n_unique"] == 40


def test_ratio_selects_the_columns(near_unique):
    # third has a distinct ratio of 1/3: skipped at 0.2, counted at 0.5
    low = run_describe(near_unique.lazy(), skipping(ratio=0.2))
    high = run_describe(near_unique.lazy(), skipping(ratio=0.5))
    assert low.variables["third"].get("value_counts_skipped")
    assert not high.variables["third"].get("value_counts_skipped")


@pytest.mark.parametrize("preset", [{}, {"sensitive": True}, {"explorative": True}])
def test_reports_render(near_unique, preset):
    report = ProfileReport(
        near_unique.lazy(),
        progress_bar=False,
        vars={"value_counts_max_distinct_ratio": 0.5},
        **preset,
    )
    html = report.to_html()
    assert "≈" in html
    assert "Not counted" in html
    assert report.to_json()


def test_comparison_with_an_exact_report(near_unique):
    exact = ProfileReport(near_unique, progress_bar=False)
    skipped = ProfileReport(
        near_unique, progress_bar=False, vars={"value_counts_max_distinct_ratio": 0.5}
    )
    html = compare([exact, skipped]).to_html()
    assert "≈" in html


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sampled_distinct_is_accurate_on_every_engine(engine):
    from polars_data_profiling.model.summaries import HASH_SAMPLE, sampled_distinct

    rng = np.random.default_rng(5)
    values = pl.Series("x", rng.integers(0, 2**62, 400_000))
    values = values.append(values.head(100_000))  # duplicates
    truth = values.n_unique()
    lf = values.to_frame().lazy()
    # A rough estimate off by 20% only changes the size of the slice
    for rough in (int(truth * 0.8), truth, int(truth * 1.2)):
        estimate = (
            sampled_distinct(lf, pl.col("x"), rough).collect(engine=engine).item()
        )
        assert estimate == pytest.approx(truth, rel=0.03)
    small = sampled_distinct(lf.head(HASH_SAMPLE), pl.col("x"), HASH_SAMPLE)
    assert small.collect(engine=engine).item() == values.head(HASH_SAMPLE).n_unique()
