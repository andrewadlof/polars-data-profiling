"""Page width, the missing-values section on wide tables and the redacted
frequency bars of the HTML report (#25)."""

import math
import re

import numpy as np
import polars as pl
import pytest

from polars_data_profiling import ProfileReport
from polars_data_profiling.visualisation.charts.specs import (
    HeatmapSpec,
    MissingMatrixSpec,
)
from polars_data_profiling.visualisation.charts.svg import (
    FONT,
    render_heatmap,
    render_missing_matrix,
)

ROTATED = re.compile(r"<text\b([^>]*)\brotate\(-45 ([\d.]+) ([\d.]+)\)([^>]*)>")


def rotated_labels(svg: str) -> list[tuple[float, float]]:
    """(x, font size) of every label rotated by -45 degrees."""
    out = []
    for m in ROTATED.finditer(svg):
        attrs = m.group(1) + m.group(4)
        size = re.search(r'font-size="([\d.]+)"', attrs)
        out.append((float(m.group(2)), float(size.group(1)) if size else FONT))
    return out


def assert_legible(labels: list[tuple[float, float]], n: int) -> None:
    assert len(labels) == n
    xs = sorted(x for x, _ in labels)
    pitch = min(b - a for a, b in zip(xs, xs[1:]))
    for _, size in labels:
        assert size >= 8
        # Labels at 45 degrees are pitch * sin(45) apart, measured across
        # the text; that must hold most of a line of text.
        assert pitch * math.sin(math.radians(45)) >= 0.9 * size


def names(n: int) -> list[str]:
    return [f"column_name_{i:02d}" for i in range(n)]


def test_missing_matrix_labels_on_75_columns():
    cols = names(75)
    svg = render_missing_matrix(
        MissingMatrixSpec(
            columns=cols, nrows=100, bands=[[(0, 100, 0.5)]] * 75, labels=True
        )
    )
    labels = rotated_labels(svg)
    assert_legible(labels, 75)
    assert all(size >= 9 for _, size in labels)
    # The drawing grows with the columns, and the last label fits in it.
    width = float(re.search(r'width="(\d+)"', svg).group(1))
    assert width >= 75 * 14


def test_missing_matrix_small_table_unchanged():
    svg = render_missing_matrix(
        MissingMatrixSpec(columns=names(8), nrows=100, bands=[[(0, 100, 1.0)]] * 8)
    )
    xs = sorted(x for x, _ in rotated_labels(svg))
    assert xs[1] - xs[0] == pytest.approx(28.0)


def test_heatmap_labels_on_75_columns():
    n = 75
    svg = render_heatmap(
        HeatmapSpec(
            row_labels=names(n),
            col_labels=names(n),
            values=np.zeros((n, n)).tolist(),
            stops=["#b4232f", "#ffffff", "#1f4e8c"],
            cell_max=40.0,
        )
    )
    assert_legible(rotated_labels(svg), n)
    row_sizes = [
        float(m.group(1))
        for m in re.finditer(r'text-anchor="end" font-size="([\d.]+)"', svg)
    ]
    assert row_sizes and min(row_sizes) >= 8


def report(df: pl.DataFrame, **kwargs) -> ProfileReport:
    return ProfileReport(df, progress_bar=False, **kwargs)


def missing_frame(n_cols: int) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    cols = {}
    for i in range(n_cols):
        v = rng.normal(size=200)
        v[rng.random(200) < 0.2] = np.nan
        cols[f"c{i:02d}"] = v
    return pl.DataFrame(cols).fill_nan(None)


def test_page_is_fluid_by_default_and_can_be_fixed():
    df = missing_frame(3)
    main = re.compile(r'<main class="?([^">]*)')
    assert "dp-full-width" in main.search(report(df, minimal=True).to_html())[1]
    fixed = report(df, minimal=True, html={"full_width": False}).to_html()
    assert "dp-full-width" not in main.search(fixed)[1]


def test_missing_section_layout_switches_on_many_columns():
    cards = re.compile(r'<div class="?(dp-cards dp-cards-missing[^">]*)')
    wide = report(missing_frame(30), correlations=None, interactions=None).to_html()
    assert "dp-cards-wide" in cards.search(wide)[1]
    narrow = report(missing_frame(5), correlations=None, interactions=None).to_html()
    assert "dp-cards-wide" not in cards.search(narrow)[1]


def test_sensitive_frequency_bars_are_labelled_without_values():
    rng = np.random.default_rng(0)
    values = [f"SECRET-{k}" for k in range(30)]
    df = pl.DataFrame(
        {"secret": rng.choice(values, 500).tolist(), "x": rng.normal(size=500)}
    ).with_columns(
        pl.when(pl.int_range(pl.len()) % 7 == 0)
        .then(None)
        .otherwise(pl.col("secret"))
        .alias("secret")
    )
    html = report(df, sensitive=True).to_html()
    assert "SECRET" not in html
    mini = re.search(r'id=["]?minifreqtable.*?</table>', html, re.S).group(0)
    assert "Top 1" in mini and "Top 5" in mini
    assert "Other values (25)" in mini
    assert "of rows" in mini  # the share is in the bar tooltip

    plain = report(df).to_html()
    mini = re.search(r'id=["]?minifreqtable.*?</table>', plain, re.S).group(0)
    assert "SECRET-" in mini and "Top 1" not in mini
