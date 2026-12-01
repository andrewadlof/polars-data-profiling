"""The JSON form of a description, and the description rebuilt from it.

``ProfileReport.to_json`` writes the description with ``description_to_dict``
and ``ProfileReport.from_json`` rebuilds it with ``description_from_dict``, so
a report can be rendered again, with the installed templates and charts,
without the data.

The JSON keeps the shape of the description (see ``docs/usage.md``), plus:

- ``schema_version``: ``"<major>.<minor>"``. A reader accepts the JSON of its
  own major version; minor versions only add entries.
- ``alerts``: one ``{"type", "column", "values"}`` object per alert.
- ``value_types``: the Python type of the values JSON cannot tell apart, by
  JSON Pointer (RFC 6901) to the value. A type is a name (``"datetime"``,
  ``"date"``, ``"time"``, ``"timedelta"``, ``"decimal"``, ``"tuple"``,
  ``"set"``, ``"ndarray"``, ``"Series"``, ``"histogram"``, ``"ValueCounts"``,
  ``"ChartData"``, ``"Sample"``) or an object with a ``"type"`` and:

  - ``"keys"`` for a dict whose keys are not all strings: the type of every key
    (``"int"``, ``"float"``, ``"bool"``, ``"none"`` or a scalar type above), or
    a list with the type of each key (``null`` for a string);
  - ``"columns"``, ``"dtypes"`` and ``"cells"`` (scalar type by column) for a
    ``DataFrame`` written as a list of rows.

Redaction (sensitive mode) is applied before the values are written, so a JSON
written in sensitive mode holds no value text, and neither does a report
rendered from it.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import math
import re
from decimal import Decimal
from typing import Any

import numpy as np
import polars as pl

from polars_data_profiling.config import Settings
from polars_data_profiling.model.alerts import Alert, AlertType
from polars_data_profiling.model.description import (
    BaseAnalysis,
    BaseDescription,
    TimeIndexAnalysis,
)
from polars_data_profiling.model.sample import Sample
from polars_data_profiling.model.summarizer import _redact_column
from polars_data_profiling.model.summary_algorithms import ValueCounts
from polars_data_profiling.visualisation.chart_data import ChartData

SCHEMA_VERSION = "1.0"

# Alerts whose values are the table statistics
TABLE_ALERTS = {AlertType.DUPLICATES, AlertType.NEAR_DUPLICATES, AlertType.EMPTY}

# The statistics written with each kind of alert
ALERT_VALUES: dict[AlertType, tuple[str, ...]] = {
    AlertType.CONSTANT: ("n_distinct",),
    AlertType.ZEROS: ("n_zeros", "p_zeros"),
    AlertType.HIGH_CORRELATION: ("corr", "fields"),
    AlertType.HIGH_CARDINALITY: ("n_distinct", "p_distinct", "n_distinct_estimated"),
    AlertType.DUPLICATES: ("n_duplicates", "p_duplicates"),
    AlertType.NEAR_DUPLICATES: ("n_near_dups", "p_near_dups"),
    AlertType.SKEWED: ("skewness",),
    AlertType.IMBALANCE: ("imbalance",),
    AlertType.MISSING: ("n_missing", "p_missing"),
    AlertType.INFINITE: ("n_infinite", "p_infinite"),
    AlertType.UNIQUE: ("n_distinct", "p_distinct", "n_unique", "p_unique"),
    AlertType.DIRTY_CATEGORY: ("n_fuzzy_vals", "p_fuzzy_vals"),
    AlertType.CONSTANT_LENGTH: ("min_length", "max_length"),
    AlertType.EMPTY: ("n",),
}

# Frame columns cast back to the dtype they were written with
_SIMPLE_DTYPES = {
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
    "Float32",
    "Float64",
    "String",
    "Boolean",
    "Date",
    "Time",
    "Categorical",
}
_PARAMETRIC_DTYPES = [
    (
        re.compile(
            r"^Datetime\(time_unit='(ms|us|ns)', time_zone=(?:None|'([^']+)')\)$"
        ),
        lambda m: pl.Datetime(m[1], m[2]),
    ),
    (
        re.compile(r"^Duration\(time_unit='(ms|us|ns)'\)$"),
        lambda m: pl.Duration(m[1]),
    ),
    (
        re.compile(r"^Decimal\(precision=(\d+|None), scale=(\d+)\)$"),
        lambda m: pl.Decimal(None if m[1] == "None" else int(m[1]), int(m[2])),
    ),
]


def _dtype(text: str | None) -> pl.DataType | None:
    """The dtype written as ``text`` (None: not one that is read back)."""
    if text in _SIMPLE_DTYPES:
        return getattr(pl, text)
    for pattern, build in _PARAMETRIC_DTYPES:
        if text and (match := pattern.match(text)):
            return build(match)
    return None


def redacts(config: Settings, var_type: Any) -> bool:
    """Whether the values of a variable of this type are redacted."""
    return (var_type == "Categorical" and config.vars.cat.redact) or (
        var_type == "Text" and config.vars.text.redact
    )


# --- Scalars ------------------------------------------------------------------


def _scalar_type(value: Any) -> str | None:
    """The type name of a scalar JSON writes as a string (None: no such)."""
    if isinstance(value, dt.datetime):
        return "datetime"
    if isinstance(value, dt.date):
        return "date"
    if isinstance(value, dt.time):
        return "time"
    if isinstance(value, dt.timedelta):
        return "timedelta"
    if isinstance(value, Decimal):
        return "decimal"
    return None


def _dtype_scalar_type(dtype: pl.DataType) -> str | None:
    base = dtype.base_type()
    return {
        pl.Datetime: "datetime",
        pl.Date: "date",
        pl.Time: "time",
        pl.Duration: "timedelta",
        pl.Decimal: "decimal",
    }.get(base)


_TIMEDELTA = re.compile(
    r"^(?:(?P<days>-?\d+) days?, )?(?P<h>\d+):(?P<m>\d\d):(?P<s>\d\d)(?:\.(?P<us>\d{1,6}))?$"
)


def _parse_scalar(text: Any, kind: str | None) -> Any:
    """The value of type ``kind`` written as ``text`` (``text`` if it cannot
    be read, for example a key replaced by redaction)."""
    if kind is None or not isinstance(text, str):
        return text
    try:
        if kind == "datetime":
            return dt.datetime.fromisoformat(text)
        if kind == "date":
            return dt.date.fromisoformat(text)
        if kind == "time":
            return dt.time.fromisoformat(text)
        if kind == "timedelta":
            match = _TIMEDELTA.match(text)
            if match is None:
                return text
            return dt.timedelta(
                days=int(match["days"] or 0),
                hours=int(match["h"]),
                minutes=int(match["m"]),
                seconds=int(match["s"]),
                microseconds=int((match["us"] or "0").ljust(6, "0")),
            )
        if kind == "decimal":
            return Decimal(text)
        if kind == "int":
            return int(text)
        if kind == "float":
            return float(text)
        if kind == "bool":
            return {"true": True, "false": False}.get(text, text)
        if kind == "none":
            return None if text == "null" else text
    except (ValueError, ArithmeticError):
        return text
    return text


def _float_text(value: float) -> str:
    """A float as ``json`` writes it."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return float.__repr__(value)


def _key(key: Any) -> tuple[str, str | None]:
    """A dict key as a JSON string, and its type when it is not a string."""
    if isinstance(key, str):
        return key, None
    if isinstance(key, np.generic):
        key = key.item()
    if isinstance(key, bool):
        return ("true" if key else "false"), "bool"
    if isinstance(key, int):
        return str(key), "int"
    if isinstance(key, float):
        return _float_text(key), "float"
    if key is None:
        return "null", "none"
    kind = _scalar_type(key)
    return str(key), kind


def _pointer(path: tuple[str, ...]) -> str:
    return "".join("/" + p.replace("~", "~0").replace("/", "~1") for p in path)


# --- Writing ------------------------------------------------------------------


class _Encoder:
    """Encode values as JSON values, recording the types JSON loses."""

    def __init__(self) -> None:
        self.types: dict[str, Any] = {}

    def _tag(self, path: tuple[str, ...], tag: Any) -> None:
        self.types[_pointer(path)] = tag

    def encode(self, o: Any, path: tuple[str, ...]) -> Any:
        if o is None or isinstance(o, bool | str):
            return o
        if isinstance(o, int | float):
            return o
        if isinstance(o, np.generic):
            return self.encode(o.item(), path)
        kind = _scalar_type(o)
        if kind is not None:
            self._tag(path, kind)
            return str(o)
        if isinstance(o, dict):
            return self._dict(o, path)
        if isinstance(o, pl.DataFrame):
            return self._frame(o, path)
        if isinstance(o, pl.Series):
            self._tag(path, "Series")
            return [self.encode(v, (*path, str(i))) for i, v in enumerate(o.to_list())]
        if isinstance(o, np.ndarray):
            self._tag(path, "ndarray")
            return [self.encode(v, (*path, str(i))) for i, v in enumerate(o.tolist())]
        if isinstance(o, tuple):
            if len(o) == 2 and all(isinstance(x, np.ndarray) for x in o):
                self._tag(path, "histogram")
                return {
                    "counts": self.encode(o[0].tolist(), (*path, "counts")),
                    "bin_edges": self.encode(o[1].tolist(), (*path, "bin_edges")),
                }
            self._tag(path, "tuple")
            return [self.encode(v, (*path, str(i))) for i, v in enumerate(o)]
        if isinstance(o, list):
            return [self.encode(v, (*path, str(i))) for i, v in enumerate(o)]
        if isinstance(o, set | frozenset):
            self._tag(path, "set")
            values = sorted(o, key=str)
            return [self.encode(v, (*path, str(i))) for i, v in enumerate(values)]
        if isinstance(o, Sample):
            self._tag(path, "Sample")
            return self._dict(o.model_dump(), path, tag=False)
        return str(o)

    def _dict(self, o: dict, path: tuple[str, ...], tag: bool = True) -> dict:
        out: dict[str, Any] = {}
        key_types: list[str | None] = []
        for key, value in o.items():
            text, kind = _key(key)
            key_types.append(kind)
            out[text] = self.encode(value, (*path, text))
        if not tag:
            return out
        name = {ValueCounts: "ValueCounts", ChartData: "ChartData"}.get(type(o), "dict")
        if any(k is not None for k in key_types):
            keys: Any = key_types
            if len(set(key_types)) == 1:
                keys = key_types[0]
            self._tag(path, {"type": name, "keys": keys})
        elif name != "dict":
            self._tag(path, name)
        return out

    def _frame(self, df: pl.DataFrame, path: tuple[str, ...]) -> list[dict]:
        cells = {
            name: kind
            for name, dtype in df.schema.items()
            if (kind := _dtype_scalar_type(dtype)) is not None
        }
        rows = []
        for i, row in enumerate(df.iter_rows(named=True)):
            rows.append(
                {
                    name: (
                        str(value)
                        if name in cells and value is not None
                        else self.encode(value, (*path, str(i), name))
                    )
                    for name, value in row.items()
                }
            )
        tag: dict[str, Any] = {
            "type": "DataFrame",
            "columns": list(df.columns),
            "dtypes": [str(d) for d in df.dtypes],
        }
        if cells:
            tag["cells"] = cells
        self._tag(path, tag)
        return rows


def _redacted_variables(variables: dict, config: Settings) -> dict:
    """The variables, with the values of the redacted ones replaced."""
    out = {}
    for name, column in variables.items():
        if not isinstance(column, dict) or not redacts(config, column.get("type")):
            out[name] = column
            continue
        original = dict(column)
        column = dict(column)
        for key, value in original.items():
            if isinstance(value, pl.Series):
                column[key] = value.to_list()
        column = _redact_column(column)
        for key, value in column.items():
            before = original.get(key)
            if value is before:
                continue
            if isinstance(before, pl.Series):
                column[key] = pl.Series(value, dtype=pl.String)
            elif isinstance(before, dict) and isinstance(value, dict):
                if type(before) is not dict:
                    value = type(before)(value)
                for inner, inner_value in value.items():
                    if isinstance(before.get(inner), ValueCounts):
                        value[inner] = ValueCounts(inner_value)
                column[key] = value
        out[name] = column
    return out


def _alert_to_dict(alert: Alert, encoder: _Encoder, path: tuple[str, ...]) -> dict:
    values = alert.values or {}
    keys = ALERT_VALUES.get(alert.alert_type, ())
    out: dict[str, Any] = {
        "type": alert.alert_type.name,
        "column": alert.column_name,
        "values": encoder.encode(
            {k: values[k] for k in keys if k in values}, (*path, "values")
        ),
    }
    if alert._is_empty:
        out["empty"] = True
    return out


def description_to_dict(description: BaseDescription, config: Settings) -> dict:
    """The JSON form of a description (see the module docstring)."""
    enc = _Encoder()
    analysis = description.analysis
    tia = description.time_index_analysis
    alerts = description.alerts
    if isinstance(alerts, tuple):  # comparison: alerts of each report
        alerts_json: Any = [
            [
                _alert_to_dict(a, enc, ("alerts", str(i), str(j)))
                for j, a in enumerate(group)
            ]
            for i, group in enumerate(alerts)
        ]
    else:
        alerts_json = [
            _alert_to_dict(a, enc, ("alerts", str(i))) for i, a in enumerate(alerts)
        ]
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": enc.encode(
            {
                "title": analysis.title,
                "date_start": analysis.date_start,
                "date_end": analysis.date_end,
            },
            ("analysis",),
        ),
        "time_index_analysis": enc.encode(
            None
            if tia is None
            else {
                "n_series": tia.n_series,
                "length": tia.length,
                "start": tia.start,
                "end": tia.end,
                "period": tia.period,
                "frequency": tia.frequency,
            },
            ("time_index_analysis",),
        ),
        "table": enc.encode(description.table, ("table",)),
        "variables": enc.encode(
            _redacted_variables(description.variables, config), ("variables",)
        ),
        "scatter": enc.encode(description.scatter, ("scatter",)),
        "correlations": enc.encode(description.correlations, ("correlations",)),
        "missing": enc.encode(description.missing, ("missing",)),
        "alerts": alerts_json,
        "package": enc.encode(description.package, ("package",)),
        "sample": enc.encode(description.sample, ("sample",)),
        "duplicates": enc.encode(description.duplicates, ("duplicates",)),
        "value_types": enc.types,
    }


# --- Reading ------------------------------------------------------------------


class _Decoder:
    """Rebuild values from JSON values and the recorded types."""

    def __init__(self, types: dict[str, Any]) -> None:
        self.types = types

    def decode(self, o: Any, path: tuple[str, ...]) -> Any:
        tag = self.types.get(_pointer(path))
        kind = tag.get("type") if isinstance(tag, dict) else tag
        if kind == "DataFrame":
            return self._frame(o, path, tag)
        if isinstance(o, dict):
            keys = tag.get("keys") if isinstance(tag, dict) else None
            value: Any = {}
            for i, (key, item) in enumerate(o.items()):
                key_type = keys[i] if isinstance(keys, list) else keys
                value[_parse_scalar(key, key_type)] = self.decode(item, (*path, key))
        elif isinstance(o, list):
            value = [self.decode(v, (*path, str(i))) for i, v in enumerate(o)]
        else:
            value = o
        return _wrap(kind, value)

    def _frame(self, rows: Any, path: tuple[str, ...], tag: dict) -> pl.DataFrame:
        columns = list(tag.get("columns", []))
        dtypes = dict(zip(columns, tag.get("dtypes", [])))
        cells = tag.get("cells", {})
        decoded = [
            {
                name: (
                    _parse_scalar(row.get(name), cells[name])
                    if name in cells
                    else self.decode(row.get(name), (*path, str(i), name))
                )
                for name in columns
            }
            for i, row in enumerate(rows or [])
        ]
        data = {name: [row[name] for row in decoded] for name in columns}
        series = []
        for name in columns:
            s = pl.Series(name, data[name], strict=False)
            dtype = _dtype(dtypes.get(name))
            if dtype is not None:
                with contextlib.suppress(pl.exceptions.PolarsError):
                    s = s.cast(dtype, strict=False)
            series.append(s)
        return pl.DataFrame(series)


def _wrap(kind: str | None, value: Any) -> Any:
    if kind is None or kind == "dict":
        return value
    if kind in ("datetime", "date", "time", "timedelta", "decimal"):
        return _parse_scalar(value, kind)
    if kind == "ValueCounts":
        return ValueCounts(value)
    if kind == "ChartData":
        return ChartData(value)
    if kind == "Series":
        return pl.Series(value, strict=False)
    if kind == "ndarray":
        return np.asarray(value)
    if kind == "histogram":
        return np.asarray(value["counts"]), np.asarray(value["bin_edges"])
    if kind == "tuple":
        return tuple(value)
    if kind == "set":
        return set(value)
    if kind == "Sample":
        return Sample(**value)
    return value


_ALERT_CLASSES: dict[AlertType, type[Alert]] = {}


def _alert_class(alert_type: AlertType) -> type[Alert]:
    if not _ALERT_CLASSES:
        for cls in Alert.__subclasses__():
            try:
                _ALERT_CLASSES[cls().alert_type] = cls
            except TypeError:  # pragma: no cover - a subclass with other arguments
                continue
    return _ALERT_CLASSES.get(alert_type, Alert)


def _alert_from_dict(
    data: dict, values: dict, config: Settings, table: dict, variables: dict
) -> Alert:
    alert_type = AlertType[data["type"]]
    column = data.get("column")
    if alert_type in TABLE_ALERTS:
        values = table
    elif alert_type != AlertType.HIGH_CORRELATION and column in variables:
        # A variable's alert holds its description, as when it was computed
        description = variables[column]
        if redacts(config, description.get("type")):
            values = {**description, "_redact": True}
        else:
            values = description
    cls = _alert_class(alert_type)
    if cls is Alert:
        alert = Alert(alert_type, values=values, column_name=column)
    else:
        alert = cls(values=values, column_name=column)
    alert._is_empty = bool(data.get("empty", False))
    return alert


def _inline(o: Any) -> bool:
    """Lists without objects are written on one line."""
    return isinstance(o, list) and all(
        not isinstance(v, dict | list) or _inline(v) for v in o
    )


def dumps(data: Any, indent: int = 4, level: int = 0) -> str:
    """JSON text with objects indented and lists of values on one line.

    Histograms, chart data and value lists stay compact: indenting every
    number of a hexbin plot or a missing-values matrix would make the file
    several times larger.
    """
    pad = " " * (indent * (level + 1))
    end = " " * (indent * level)
    if isinstance(data, dict) and data:
        items = [
            f"{pad}{json.dumps(str(k))}: {dumps(v, indent, level + 1)}"
            for k, v in data.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"
    if isinstance(data, list) and data and not _inline(data):
        items = [f"{pad}{dumps(v, indent, level + 1)}" for v in data]
        return "[\n" + ",\n".join(items) + "\n" + end + "]"
    return json.dumps(data)


def check_schema_version(data: dict) -> None:
    """Raise a ValueError unless this version can read the JSON (of a single
    report, with a schema version of the same major version)."""
    version = data.get("schema_version") if isinstance(data, dict) else None
    if version is None:
        raise ValueError(
            "This JSON has no schema_version: it was written by a version of "
            "polars-data-profiling before 0.4.0, or is not a profile report. "
            "Profile the data again to write a JSON that can be re-rendered."
        )
    if isinstance(data.get("table", {}).get("n"), list):
        raise ValueError(
            "A comparison report cannot be re-rendered from its JSON: re-render "
            "the report of each dataset and compare their descriptions."
        )
    major = str(version).split(".")[0]
    if major != SCHEMA_VERSION.split(".")[0]:
        raise ValueError(
            f"This JSON has schema version {version}; this version of "
            f"polars-data-profiling reads version {SCHEMA_VERSION.split('.')[0]}.x."
        )


def settings_from_dict(data: dict) -> Settings:
    """The settings the description was computed with."""
    config = data.get("package", {}).get("polars_data_profiling_config")
    if not config:
        return Settings()
    return Settings.model_validate(json.loads(config))


def description_from_dict(data: dict, config: Settings) -> BaseDescription:
    """Rebuild a description from its JSON form.

    Args:
        data: the parsed JSON written by ``description_to_dict``.
        config: the settings of the report (tell which variables are redacted).
    """
    check_schema_version(data)
    dec = _Decoder(data.get("value_types", {}))

    def part(name: str) -> Any:
        return dec.decode(data.get(name), (name,))

    analysis = part("analysis")
    tia = part("time_index_analysis")
    table = part("table")
    variables = part("variables")

    alerts = [
        _alert_from_dict(
            item,
            dec.decode(item.get("values", {}), ("alerts", str(i), "values")),
            config,
            table,
            variables,
        )
        for i, item in enumerate(data.get("alerts", []))
    ]

    return BaseDescription(
        analysis=BaseAnalysis(
            analysis["title"], analysis["date_start"], analysis["date_end"]
        ),
        time_index_analysis=TimeIndexAnalysis(**tia) if tia else None,
        table=table,
        variables=variables,
        scatter=part("scatter"),
        correlations=part("correlations"),
        missing=part("missing"),
        alerts=alerts,
        package=part("package"),
        sample=part("sample"),
        duplicates=part("duplicates"),
    )
