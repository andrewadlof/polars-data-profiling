import datetime as dt
import json
import re
from decimal import Decimal

import numpy as np
import polars as pl
import pytest

from polars_data_profiling import ProfileReport
from polars_data_profiling.controller.console import main as cli_main
from polars_data_profiling.model.alerts import AlertType
from polars_data_profiling.model.summary_algorithms import ValueCounts
from polars_data_profiling.visualisation.chart_data import ChartData

SECRET = "SECRET-VALUE"


def report(df, **kwargs) -> ProfileReport:
    return ProfileReport(df, progress_bar=False, **kwargs)


def without_timestamps(html: str) -> str:
    html = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(\.\d+)?", "<ts>", html)
    return re.sub(r"[\d.]+ seconds", "<duration>", html)


def secret_df(mixed_df) -> pl.DataFrame:
    n = mixed_df.height
    return mixed_df.with_columns(
        pl.Series("secret_cat", [f"{SECRET}-{i % 4}" for i in range(n)]),
        pl.Series("secret_text", [f"{SECRET} note {i}" for i in range(n)]),
        pl.Series("secret_const", [SECRET] * n),
    )


def round_trip(profile: ProfileReport, tmp_path) -> tuple[str, str, ProfileReport]:
    path = tmp_path / "report.json"
    profile.to_file(path)
    loaded = ProfileReport.from_json(path, progress_bar=False)
    return profile.to_html(), loaded.to_html(), loaded


@pytest.mark.parametrize(
    "settings",
    [{}, {"explorative": True}, {"sensitive": True}, {"minimal": True}],
    ids=["default", "explorative", "sensitive", "minimal"],
)
def test_rerendered_html_is_the_same(mixed_df, tmp_path, settings):
    profile = report(secret_df(mixed_df), **settings)
    original, rerendered, _ = round_trip(profile, tmp_path)
    assert without_timestamps(original) == without_timestamps(rerendered)


@pytest.mark.parametrize("settings", [{}, {"tsmode": True, "sortby": "ts"}])
def test_rerendered_time_series_and_typed_values(tmp_path, settings):
    n = 120
    base = dt.datetime(2021, 3, 1, 12)
    df = pl.DataFrame(
        {
            "ts": [base + dt.timedelta(hours=i) for i in range(n)],
            "value": np.sin(np.arange(n) / 5),
            "time": [dt.time(i % 24, i % 60) for i in range(n)],
            "dur": [dt.timedelta(minutes=i % 7) for i in range(n)],
            "dec": [Decimal(f"{i % 9}.25") for i in range(n)],
            "flag": [None if i % 5 == 0 else bool(i % 2) for i in range(n)],
        }
    )
    original, rerendered, loaded = round_trip(report(df, **settings), tmp_path)
    assert without_timestamps(original) == without_timestamps(rerendered)
    variables = loaded.get_description().variables
    assert isinstance(variables["dec"]["value_counts_without_nan"], ValueCounts)
    assert Decimal("1.25") in variables["dec"]["value_counts_without_nan"]
    assert dt.timedelta(minutes=3) in variables["dur"]["value_counts_without_nan"]


def test_rerendered_hexbin_and_duplicates(tmp_path):
    rng = np.random.default_rng(0)
    n = 5000
    df = pl.DataFrame(
        {
            "x": rng.normal(size=n),
            "y": np.where(rng.random(n) < 0.2, None, rng.normal(size=n)),
            "k": rng.integers(0, 3, n),
        }
    )
    profile = report(df.vstack(df.head(10)))
    original, rerendered, loaded = round_trip(profile, tmp_path)
    assert without_timestamps(original) == without_timestamps(rerendered)
    assert "dp-chart-hexbin" in rerendered
    assert loaded.get_duplicates().height > 0


def test_json_holds_chart_data_alerts_and_schema_version(mixed_df):
    data = json.loads(report(mixed_df).to_json())
    assert data["schema_version"].startswith("1.")
    assert "<svg" not in json.dumps(data)
    assert data["missing"]["matrix"]["data"]["kind"] == "missing_matrix"
    pair = data["scatter"]["int"]["float"]
    assert pair["kind"] == "scatter" and pair["x_label"] == "int"
    alerts = {(a["type"], a["column"]): a["values"] for a in data["alerts"]}
    assert alerts[("CONSTANT", "const")] == {"n_distinct": 1}
    assert alerts[("MISSING", "cat")]["n_missing"] == 72


def test_loaded_description_has_typed_containers(mixed_df, tmp_path):
    path = tmp_path / "r.json"
    report(mixed_df).to_file(path)
    description = ProfileReport.from_json(path).get_description()
    assert isinstance(description.missing["matrix"]["data"], ChartData)
    assert isinstance(description.correlations["auto"], pl.DataFrame)
    counts, edges = description.variables["int"]["histogram"]
    assert isinstance(counts, np.ndarray) and isinstance(edges, np.ndarray)
    keys = description.variables["int"]["value_counts_without_nan"]
    assert all(isinstance(k, int) for k in keys)
    types = {a.alert_type for a in description.alerts if a.column_name == "const"}
    assert AlertType.CONSTANT in types


def test_sensitive_json_and_html_hold_no_values(mixed_df, tmp_path):
    path = tmp_path / "sensitive.json"
    report(secret_df(mixed_df), sensitive=True).to_file(path)
    text = path.read_text(encoding="utf-8")
    html = ProfileReport.from_json(path).to_html()
    for value in (SECRET, "banana", "cherry", "quick brown"):
        assert value not in text
        assert value not in html


def test_presentation_settings(mixed_df, tmp_path):
    path = tmp_path / "r.json"
    report(mixed_df, title="Original").to_file(path)
    loaded = ProfileReport.from_json(
        path,
        title="Renamed",
        html={"navbar_show": False},
        plot={"missing": {"cmap": "viridis"}},
    )
    html = loaded.to_html()
    assert re.search(r"<title>\s*Renamed", html)
    assert "Original" not in html.replace("%22Original%22", "")  # config link
    assert loaded.config.html.navbar_show is False
    assert loaded.config.plot.missing.cmap == "viridis"


@pytest.mark.parametrize(
    "settings",
    [
        {"correlations": None},
        {"samples": {"head": 3}},
        {"sensitive": True},
        {"vars": {"cat": {"redact": True}}},
        {"plot": {"histogram": {"bins": 10}}},
        {"plot": {"scatter_threshold": 10}},
    ],
)
def test_data_settings_are_rejected(mixed_df, tmp_path, settings):
    path = tmp_path / "r.json"
    report(mixed_df, minimal=True).to_file(path)
    with pytest.raises(ValueError, match="need the data"):
        ProfileReport.from_json(path, **settings)


def test_json_without_schema_version_is_rejected(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"analysis": {}, "variables": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        ProfileReport.from_json(path)
    path.write_text(json.dumps({"schema_version": "2.0"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version 2.0"):
        ProfileReport.from_json(path)


def test_rerendered_json_is_the_same(mixed_df, tmp_path):
    profile = report(mixed_df, explorative=True)
    path = tmp_path / "r.json"
    profile.to_file(path)
    assert ProfileReport.from_json(path).to_json() == profile.to_json()


def test_loaded_report_keeps_its_description(mixed_df, tmp_path):
    path = tmp_path / "r.json"
    report(mixed_df, minimal=True).to_file(path)
    loaded = ProfileReport.from_json(path, progress_bar=False)
    loaded.invalidate_cache()
    assert loaded.get_description().table["n"] == mixed_df.height


def test_comparison_json_is_rejected(mixed_df, tmp_path):
    from polars_data_profiling import compare

    merged = compare([report(mixed_df.head(250)), report(mixed_df.tail(250))])
    path = tmp_path / "r.json"
    merged.to_file(path)
    with pytest.raises(ValueError, match="comparison"):
        ProfileReport.from_json(path)


def test_render_cli(mixed_df, tmp_path):
    path = tmp_path / "r.json"
    report(mixed_df, minimal=True).to_file(path)
    out = tmp_path / "out.html"
    cli_main(["render", "--silent", "--title", "From CLI", str(path), "-o", str(out)])
    assert "From CLI" in out.read_text(encoding="utf-8")
    cli_main(["render", "--silent", "--no-full_width", str(path)])
    assert path.with_suffix(".html").exists()
