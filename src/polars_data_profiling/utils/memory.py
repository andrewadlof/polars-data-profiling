"""Choosing how a profile executes its queries from the size of the data.

``engine.memory_mode`` picks how queries run, never what the report contains:

- ``fast``: Polars' default engine for small frames and the streaming engine
  otherwise, with 16 columns per pass.
- ``low_memory``: the streaming engine, 4 columns per pass, and aggregations
  that change a column's length in a select of their own (mixing them with
  plain reductions makes the streaming engine buffer its input).
- ``auto``: ``fast`` when about three times the data fits in half of the
  available memory, ``low_memory`` otherwise.

:func:`resolve_engine` estimates the size of the data (the row count, from
Parquet metadata when the source allows, and the bytes per row of the first
rows) and the available memory, which costs about a tenth of a second, and
returns settings where every ``auto`` is replaced by its choice. The report
records those settings, so a run can be reproduced.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from polars_data_profiling.config import Settings

# Rows read to estimate the bytes per row.
SAMPLE_ROWS = 10_000
# Polars' default engine is used for data estimated below this size...
IN_MEMORY_MAX_BYTES = 1 << 30
# ... when this many times the data fits in half of the available memory.
IN_MEMORY_FACTOR = 5
# "auto" picks "fast" when this many times the data fits in half of it.
FAST_FACTOR = 3


@dataclass(frozen=True)
class DataSize:
    """Estimated size of the profiled data.

    Attributes:
        n_rows: number of rows.
        n_bytes: estimated size in memory, in bytes.
    """

    n_rows: int
    n_bytes: int


def estimate_size(frame: pl.LazyFrame | pl.DataFrame) -> DataSize:
    """Estimate the in-memory size of a frame without collecting it whole.

    The rows are counted with ``select(pl.len())`` (Parquet answers from its
    metadata) and the bytes per row come from the first rows.
    """
    if isinstance(frame, pl.DataFrame):
        return DataSize(frame.height, int(frame.estimated_size()))
    n_rows = int(frame.select(pl.len()).collect(engine="streaming").item())
    sample = frame.head(SAMPLE_ROWS).collect(engine="streaming")
    per_row = sample.estimated_size() / sample.height if sample.height else 0.0
    return DataSize(n_rows, int(per_row * n_rows))


def available_memory() -> int | None:
    """Bytes of memory available to this process, or None if unknown.

    The smaller of the available physical memory and the room left under the
    container's limit (cgroups), since the host's figures are reported inside
    Docker or Kubernetes.
    """
    candidates = [m for m in (_physical_available(), _cgroup_available()) if m]
    return min(candidates) if candidates else None


def _physical_available() -> int | None:
    try:
        import psutil  # optional

        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001 - not installed, or unsupported platform
        pass
    if sys.platform == "win32":
        return _windows_available()
    meminfo = _read_int_field(Path("/proc/meminfo"), "MemAvailable:")
    if meminfo is not None:
        return meminfo * 1024
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def _windows_available() -> int | None:
    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return int(status.ullAvailPhys)
    except (AttributeError, OSError):
        pass
    return None


def _cgroup_available() -> int | None:
    """Room left under the cgroup memory limit (v2, then v1)."""
    for limit_file, usage_file in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        limit = _read_int(Path(limit_file))
        # v1 reports "no limit" as a huge number
        if limit is None or limit >= 1 << 60:
            continue
        usage = _read_int(Path(usage_file)) or 0
        return max(limit - usage, 0)
    return None


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):  # missing, or "max"
        return None


def _read_int_field(path: Path, field: str) -> int | None:
    try:
        for line in path.read_text().splitlines():
            if line.startswith(field):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def choose_mode(size: DataSize, available: int | None) -> str:
    """``fast`` when ``FAST_FACTOR`` times the data fits in half of the
    available memory (or the memory is unknown), ``low_memory`` otherwise."""
    if available is None or FAST_FACTOR * size.n_bytes <= available / 2:
        return "fast"
    return "low_memory"


def choose_collect_engine(size: DataSize | None, available: int | None) -> str:
    """Polars' default engine ("auto", which runs most queries in memory) for
    small data that fits several times over, the streaming engine otherwise."""
    if size is None or size.n_bytes >= IN_MEMORY_MAX_BYTES:
        return "streaming"
    if available is not None and IN_MEMORY_FACTOR * size.n_bytes > available / 2:
        return "streaming"
    return "auto"


def resolve_engine(config: Settings, frame: pl.LazyFrame | pl.DataFrame) -> Settings:
    """Settings where ``memory_mode``, ``collect_engine`` and
    ``max_columns_per_pass`` hold the values this profile uses.

    Explicit ``collect_engine`` and ``max_columns_per_pass`` values are kept.
    A ``collect_engine`` left at "auto" stays "auto" (Polars' choice) for small
    data in ``fast`` mode. The data is only measured when a choice depends on
    its size.
    """
    engine = config.engine
    mode = engine.memory_mode
    needs_size = mode == "auto" or (mode == "fast" and engine.collect_engine == "auto")
    size = available = None
    if needs_size:
        size = estimate_size(frame)
        available = available_memory()
    if mode == "auto":
        mode = choose_mode(size, available)  # type: ignore[arg-type]

    collect_engine = engine.collect_engine
    if collect_engine == "auto":
        collect_engine = (
            choose_collect_engine(size, available) if mode == "fast" else "streaming"
        )
    resolved = engine.model_copy(update={"memory_mode": mode})
    resolved = resolved.model_copy(
        update={
            "collect_engine": collect_engine,
            "max_columns_per_pass": resolved.columns_per_pass,
        }
    )
    return config.model_copy(update={"engine": resolved})
