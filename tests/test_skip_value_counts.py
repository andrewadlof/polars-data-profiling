"""vars.distinct_count="approximate": no value counts for near-unique columns."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from polars_data_profiling import ProfileReport, compare
from polars_data_profiling.config import Settings
from polars_data_profiling.model.summaries import HASH_SAMPLE, sampled_distinct

from .conftest import run_describe

N = 3000
# More distinct values than HASH_SAMPLE: the distinct count is an estimate
LARGE = 100_000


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
            # two thirds distinct: skipped, but not every value unique
            "two_thirds": [i * 2 // 3 for i in range(N)],
            "names": [f"name {i * 2 // 3}" for i in range(N)],
        }
    ).with_columns(
        pl.when(pl.col("id") % 10 == 0)
        .then(None)
        .otherwise(pl.col("text"))
        .alias("text")
    )


@pytest.fixture
def large() -> pl.DataFrame:
    rng = np.random.default_rng(1)
    ids = np.arange(LARGE)
    return pl.DataFrame(
        {
            "id": ids,
            "desc": ids[::-1].copy(),
            "random": rng.integers(0, 2**62, LARGE),
            "code": rng.choice(["a", "b"], LARGE).tolist(),
        }
    )


def approximate(ratio: float = 0.5, **engine) -> Settings:
    config = Settings(progress_bar=False)
    config.vars.distinct_count = "approximate"
    config.vars.value_counts_max_distinct_ratio = ratio
    for key, value in engine.items():
        setattr(config.engine, key, value)
    return config


def exact_report(df: pl.DataFrame):
    return run_describe(df.lazy(), Settings(progress_bar=False))


SKIPPED = {"id", "text", "float", "when", "num_str", "two_thirds", "names"}


def test_exact_by_default(near_unique):
    assert Settings().vars.distinct_count == "exact"
    d = exact_report(near_unique)
    assert not any("value_counts_skipped" in v for v in d.variables.values())


@pytest.mark.parametrize("collect_engine", ["in-memory", "streaming"])
def test_near_unique_columns_skip_their_value_counts(near_unique, collect_engine):
    exact = exact_report(near_unique)
    d = run_describe(near_unique.lazy(), approximate(collect_engine=collect_engine))
    assert {
        k for k, v in d.variables.items() if v.get("value_counts_skipped")
    } == SKIPPED
    for name, v in d.variables.items():
        e = exact.variables[name]
        assert v["type"] == e["type"], name
        assert v["n_missing"] == e["n_missing"], name
        # Up to HASH_SAMPLE distinct values every hash is counted: exact
        assert v["n_distinct"] == e["n_distinct"], name
        assert not v.get("n_distinct_estimated"), name
        if name not in SKIPPED:
            continue
        assert v["value_counts_without_nan"] == {}
        assert v["value_counts_index_sorted"] == {}
        # Unique values are known when every value is distinct
        all_distinct = e["n_distinct"] == e["count"]
        assert v["is_unique"] == all_distinct, name
        assert v["n_unique"] == (e["n_unique"] if all_distinct else None), name


def test_exact_counts_keep_the_unique_alert(near_unique):
    def unique_alerts(d):
        return {a.column_name for a in d.alerts if "unique values" in str(a)}

    d = run_describe(near_unique.lazy(), approximate())
    assert unique_alerts(d) == unique_alerts(exact_report(near_unique)) != set()


@pytest.mark.parametrize("collect_engine", ["in-memory", "streaming"])
def test_large_columns_get_estimates(large, collect_engine):
    exact = exact_report(large)
    d = run_describe(large.lazy(), approximate(collect_engine=collect_engine))
    for name in ("id", "desc", "random"):
        v, e = d.variables[name], exact.variables[name]
        assert v["value_counts_skipped"] and v["n_distinct_estimated"], name
        assert v["n_distinct"] == pytest.approx(e["n_distinct"], rel=0.03), name
        assert v["n_distinct"] <= v["count"]
        assert v["n_unique"] is None and v["p_unique"] is None
        assert v["is_unique"] is False
        # Strict monotonicity no longer comes from the distinct count
        for key in ("monotonic_increase_strict", "monotonic_decrease_strict"):
            assert v[key] == e[key], (name, key)
    assert not d.variables["code"].get("value_counts_skipped")
    # An estimate cannot tell that every value is unique
    assert not [a for a in d.alerts if "unique values" in str(a)]
    assert [a for a in exact.alerts if "unique values" in str(a)]


def test_small_columns_are_always_counted():
    # At or below inference's exact count bound, even at a ratio of 0
    df = pl.DataFrame({"a": [f"v{i}" for i in range(40)], "b": list(range(40))})
    d = run_describe(df.lazy(), approximate(ratio=0.0))
    assert not any(v.get("value_counts_skipped") for v in d.variables.values())
    assert d.variables["a"]["n_unique"] == 40


def test_ratio_selects_the_columns(near_unique):
    # third has a distinct ratio of 1/3: skipped at 0.2, counted at 0.5
    low = run_describe(near_unique.lazy(), approximate(ratio=0.2))
    high = run_describe(near_unique.lazy(), approximate(ratio=0.5))
    assert low.variables["third"].get("value_counts_skipped")
    assert not high.variables["third"].get("value_counts_skipped")


def test_settings_are_validated():
    with pytest.raises(ValueError):
        Settings().update({"vars": {"distinct_count": "fast"}})
    with pytest.raises(ValueError):
        Settings().update({"vars": {"value_counts_max_distinct_ratio": 1.5}})


@pytest.mark.parametrize("preset", [{}, {"sensitive": True}, {"explorative": True}])
def test_reports_render(near_unique, large, preset):
    # names: exact distinct count, unique count not known
    report = ProfileReport(
        near_unique.lazy(),
        progress_bar=False,
        vars={"distinct_count": "approximate"},
        **preset,
    )
    assert "Not counted" in report.to_html()
    assert report.to_json()
    estimated = ProfileReport(
        large.lazy(),
        progress_bar=False,
        vars={"distinct_count": "approximate"},
        **preset,
    )
    assert "≈" in estimated.to_html()


def test_comparison_with_an_exact_report(large):
    exact = ProfileReport(large, progress_bar=False)
    estimated = ProfileReport(
        large, progress_bar=False, vars={"distinct_count": "approximate"}
    )
    assert "≈" in compare([exact, estimated]).to_html()


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sampled_distinct_is_accurate_on_every_engine(engine):
    rng = np.random.default_rng(5)
    values = pl.Series("x", rng.integers(0, 2**62, 400_000))
    values = values.append(values.head(100_000))  # duplicates
    truth = values.n_unique()
    lf = values.to_frame().lazy()
    # A rough estimate off by 20% only changes the size of the slice
    for rough in (int(truth * 0.8), truth, int(truth * 1.2)):
        row = sampled_distinct(lf, pl.col("x"), rough).collect(engine=engine).row(0)
        assert row[0] == pytest.approx(truth, rel=0.03)
        assert row[1] is False
    small = sampled_distinct(lf.head(HASH_SAMPLE), pl.col("x"), HASH_SAMPLE)
    row = small.collect(engine=engine).row(0)
    assert row == (values.head(HASH_SAMPLE).n_unique(), True)


def test_skipped_text_columns_skip_their_word_counts(near_unique):
    exact = exact_report(near_unique)
    d = run_describe(near_unique.lazy(), approximate())
    for name in ("text", "names"):
        assert "word_counts" in exact.variables[name]
        assert "word_counts" not in d.variables[name]
        assert d.variables[name]["word_counts_skipped"] is True
    # Counted columns keep theirs
    assert not d.variables["code"].get("word_counts_skipped")


def test_word_counts_off_are_not_flagged(near_unique):
    config = approximate()
    config.vars.text.words = False
    d = run_describe(near_unique.lazy(), config)
    assert not any(v.get("word_counts_skipped") for v in d.variables.values())


@pytest.mark.parametrize("preset", [{}, {"sensitive": True}])
def test_report_says_words_were_not_counted(near_unique, preset):
    html = ProfileReport(
        near_unique.lazy(),
        progress_bar=False,
        vars={"distinct_count": "approximate"},
        **preset,
    ).to_html()
    assert "<th>Words<td" in html
    exact = ProfileReport(near_unique.lazy(), progress_bar=False, **preset).to_html()
    assert "<th>Words<td" not in exact
