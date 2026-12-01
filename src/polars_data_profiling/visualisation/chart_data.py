"""Chart data stored in the description, drawn when the report is built.

The missing-values diagrams and the scatter plots of pairs of variables need
the frame to compute, so the description keeps what they draw (a few
kilobytes whatever the number of rows) instead of finished SVG. The report
draws them with the installed renderer, so a report re-rendered from its JSON
picks up chart fixes and the current plot settings.

Each chart is a ``ChartData`` dict with a ``kind`` and plain values:

- ``missing_bar``: ``columns``, ``counts`` (non-missing values per column) and
  ``nrows``.
- ``missing_matrix``: ``columns``, ``nrows`` and ``fractions``, the share of
  non-missing values of each column in each band of rows (bands by columns).
- ``missing_heatmap``: ``columns``, the nullity correlation ``matrix`` (``None``
  for an undefined coefficient) and its ``mask`` (``True``: hidden cell).
- ``scatter``: ``x_label``, ``y_label``, ``n_points`` and the points ``x`` and
  ``y`` (at most ``plot.scatter_threshold`` of them).
- ``hexbin``: ``x_label``, ``y_label``, ``n_points``, the axis ranges
  ``x_range`` and ``y_range``, the hexagon ``gridsize``, the ``aspect`` ratio
  (plot height over width) the points were binned at, and ``cells``: one
  ``[column, row, count]`` triple per hexagon holding points.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl

from polars_data_profiling.config import Settings
from polars_data_profiling.visualisation import charts
from polars_data_profiling.visualisation.charts import builders, svg


class ChartData(dict):
    """The data of one chart (see the module docstring for the kinds).

    A plain ``dict``, marked so that comparison reports pair two charts instead
    of merging them key by key.
    """

    @property
    def kind(self) -> str:
        return str(self.get("kind", ""))


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


# --- Missing values -----------------------------------------------------------


def missing_bar_data(
    notnull_counts: list[int], nrows: int, columns: list[str]
) -> ChartData:
    """Non-missing values per column."""
    return ChartData(
        kind="missing_bar",
        columns=[str(c) for c in columns],
        counts=[int(c) for c in notnull_counts],
        nrows=int(nrows),
    )


def missing_matrix_data(notnull: Any, columns: list[str], nrows: int) -> ChartData:
    """Shares of non-missing values, one row per band of rows.

    The shares are rounded to 4 decimals: the matrix draws them in 10% steps.
    """
    arr = np.asarray(notnull, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return ChartData(
        kind="missing_matrix",
        columns=[str(c) for c in columns],
        nrows=int(nrows),
        fractions=[[round(float(v), 4) for v in band] for band in arr],
    )


def missing_heatmap_data(
    corr_mat: pl.DataFrame, mask: Any, columns: list[str]
) -> ChartData:
    """Nullity correlation between the partially missing columns."""
    matrix = builders._matrix(corr_mat)
    return ChartData(
        kind="missing_heatmap",
        columns=[str(c) for c in columns],
        matrix=[[_finite_or_none(v) for v in row] for row in matrix],
        mask=np.asarray(mask).astype(bool).tolist(),
    )


# --- Scatter ------------------------------------------------------------------


def scatter_data(
    config: Settings,
    series1: Any,
    series2: Any,
    x_label: str,
    y_label: str,
    gridsize: int = 15,
) -> ChartData:
    """Scatter plot of two variables (complete pairs).

    Up to ``plot.scatter_threshold`` pairs the points are kept; above it they
    are counted in hexagons, so the chart holds at most ``gridsize`` squared
    cells whatever the number of rows.
    """
    xs = np.asarray(series1, dtype=float)
    ys = np.asarray(series2, dtype=float)
    n_total = len(xs)
    keep = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[keep], ys[keep]
    labels = {"x_label": str(x_label), "y_label": str(y_label), "n_points": xs.size}
    if n_total <= config.plot.scatter_threshold:
        return ChartData(kind="scatter", **labels, x=xs.tolist(), y=ys.tolist())
    x_range = svg.scatter_extent(xs)
    y_range = svg.scatter_extent(ys)
    aspect = svg.scatter_aspect(builders.SCATTER_SIZE, y_range)
    return ChartData(
        kind="hexbin",
        **labels,
        x_range=list(x_range),
        y_range=list(y_range),
        gridsize=gridsize,
        aspect=aspect,
        cells=svg.hexbin_cells(xs, ys, x_range, y_range, gridsize, aspect),
    )


# --- Rendering ----------------------------------------------------------------


def render_chart_data(config: Settings, data: ChartData | dict) -> str:
    """Draw stored chart data as inline SVG with the current settings."""
    kind = data.get("kind")
    if kind == "missing_bar":
        spec: Any = builders.missing_bar(
            config, data["counts"], data["nrows"], data["columns"]
        )
    elif kind == "missing_matrix":
        spec = builders.missing_matrix(
            config, data["fractions"], data["columns"], data["nrows"]
        )
    elif kind == "missing_heatmap":
        matrix = np.array(
            [[np.nan if v is None else v for v in row] for row in data["matrix"]],
            dtype=float,
        ).reshape(len(data["columns"]), len(data["columns"]))
        corr = pl.DataFrame(matrix, schema=data["columns"], orient="row")
        spec = builders.missing_heatmap(config, corr, data["mask"], data["columns"])
    elif kind in ("scatter", "hexbin"):
        spec = builders.scatter_from_data(config, data)
    else:
        raise ValueError(f"Unknown chart data kind: {kind!r}")
    return charts.render(spec)
