"""Lightweight stdlib CSV table helpers with seamless ``pandas`` fallback.

Pure stdlib at import time so lean ``annolid[gui]`` installations and frozen
desktop bundles (which intentionally exclude ``pandas``) can still load and
display tabular CSV files without raising ``ModuleNotFoundError``.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence


_MISSING_TOKENS = frozenset({"", "nan", "na", "n/a", "null", "none"})


def is_missing_value(value: Any) -> bool:
    """Return True when ``value`` represents a missing/NaN scalar."""
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return False
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return False
    pandas_mod = sys.modules.get("pandas")
    if pandas_mod is not None:
        try:
            result = pandas_mod.isna(value)
            if isinstance(result, bool):
                return result
        except (TypeError, ValueError):
            pass
    return False


def is_not_missing_value(value: Any) -> bool:
    """Return True when ``value`` is present and not NaN/NA."""
    return not is_missing_value(value)


def _is_int_token(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    if s[0] in ("+", "-"):
        s = s[1:]
    return bool(s) and s.isdigit()


def _try_parse_float(text: str) -> tuple[bool, float]:
    s = text.strip()
    if not s:
        return False, 0.0
    try:
        val = float(s)
    except ValueError:
        return False, 0.0
    return True, val


def _infer_column_values(raw_values: list[str]) -> list[Any]:
    """Infer pandas-like scalar types for a single CSV column."""
    non_empty = [v for v in raw_values if v.strip().lower() not in _MISSING_TOKENS]
    if not non_empty:
        return [None for _ in raw_values]

    if all(_is_int_token(v) for v in non_empty):
        out: list[Any] = []
        for v in raw_values:
            if v.strip().lower() in _MISSING_TOKENS:
                out.append(None)
            else:
                out.append(int(v.strip()))
        return out

    parsed_floats: list[tuple[bool, float]] = [_try_parse_float(v) for v in non_empty]
    if all(ok for ok, _ in parsed_floats):
        out_f: list[Any] = []
        for v in raw_values:
            if v.strip().lower() in _MISSING_TOKENS:
                out_f.append(None)
            else:
                val = float(v.strip())
                out_f.append(None if math.isnan(val) else val)
        return out_f

    lowered = [v.strip().lower() for v in non_empty]
    if all(tok in ("true", "false") for tok in lowered):
        out_b: list[Any] = []
        for v in raw_values:
            tok = v.strip().lower()
            if tok in _MISSING_TOKENS:
                out_b.append(None)
            else:
                out_b.append(tok == "true")
        return out_b

    return [None if v == "" else v for v in raw_values]


def _normalize_headers(raw_headers: Sequence[str]) -> list[str]:
    """Normalize empty/duplicate CSV column headers like ``pandas.read_csv``."""
    headers: list[str] = []
    seen: dict[str, int] = {}
    for idx, raw in enumerate(raw_headers):
        base = raw if raw.strip() else f"Unnamed: {idx}"
        count = seen.get(base, 0)
        if count == 0:
            name = base
        else:
            name = f"{base}.{count}"
            while name in seen:
                count += 1
                name = f"{base}.{count}"
        seen[base] = count + 1
        seen[name] = 1
        headers.append(name)
    return headers


class SimpleCsvColumn:
    """Lightweight 1D column view mirroring core ``pandas.Series`` operations."""

    def __init__(self, values: Sequence[Any], *, name: Optional[str] = None) -> None:
        self._values = list(values)
        self.name = name

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._values)

    def __getitem__(self, index: Any) -> Any:
        return self._values[index]

    def tolist(self) -> list[Any]:
        return list(self._values)

    def to_numpy(self):
        import numpy as np

        return np.asarray(self._values)

    @property
    def is_monotonic_increasing(self) -> bool:
        if len(self._values) <= 1:
            return True
        prev = self._values[0]
        if is_missing_value(prev):
            return False
        for current in self._values[1:]:
            if is_missing_value(current):
                return False
            try:
                if current < prev:
                    return False
            except TypeError:
                return False
            prev = current
        return True

    def sum(self) -> int | float:
        total: int | float = 0
        for val in self._values:
            if is_missing_value(val):
                continue
            if isinstance(val, bool):
                total += int(val)
            elif isinstance(val, (int, float)):
                total += val
            else:
                text = str(val).strip()
                if not text:
                    continue
                if _is_int_token(text):
                    total += int(text)
                else:
                    ok, parsed = _try_parse_float(text)
                    if ok and not math.isnan(parsed):
                        total += parsed
        return total

    def __eq__(self, other: object) -> list[bool]:  # type: ignore[override]
        return [val == other for val in self._values]

    def __ne__(self, other: object) -> list[bool]:  # type: ignore[override]
        return [val != other for val in self._values]


class _SimpleILoc:
    """Row positional indexer mirroring ``DataFrame.iloc``."""

    def __init__(self, table: "SimpleCsvTable") -> None:
        self._table = table

    def __getitem__(self, key: Any) -> Any:
        rows = self._table._rows
        columns = self._table._columns
        if isinstance(key, int):
            return dict(rows[key])
        if isinstance(key, slice):
            return SimpleCsvTable(columns, [dict(r) for r in rows[key]])
        if isinstance(key, Iterable):
            selected = [dict(rows[int(idx)]) for idx in key]
            return SimpleCsvTable(columns, selected)
        raise TypeError(f"Unsupported iloc indexer: {type(key).__name__}")


class _SimpleGroupBy:
    """Minimal groupby view exposing ``.indices`` like ``DataFrameGroupBy``."""

    def __init__(self, indices: dict[Any, list[int]]) -> None:
        self.indices = indices


class SimpleCsvTable:
    """Minimal pure-Python tabular container compatible with GUI CSV consumers."""

    def __init__(
        self,
        columns: Optional[Sequence[str]] = None,
        rows: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        inferred_cols = list(columns) if columns is not None else []
        materialized_rows: list[dict[str, Any]] = []
        if rows is not None:
            for row in rows:
                row_dict = dict(row)
                if columns is None:
                    for key in row_dict:
                        if key not in inferred_cols:
                            inferred_cols.append(str(key))
                materialized_rows.append(row_dict)
        self._columns: list[str] = [str(c) for c in inferred_cols]
        self._rows: list[dict[str, Any]] = materialized_rows

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    @property
    def empty(self) -> bool:
        return len(self._rows) == 0

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def iloc(self) -> _SimpleILoc:
        return _SimpleILoc(self)

    def iterrows(self) -> Iterator[tuple[int, dict[str, Any]]]:
        for idx, row in enumerate(self._rows):
            yield idx, dict(row)

    def head(self, n: int = 5) -> "SimpleCsvTable":
        return self.iloc[: max(0, int(n))]

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            if key not in self._columns:
                raise KeyError(key)
            return SimpleCsvColumn(
                [row.get(key) for row in self._rows],
                name=key,
            )
        if isinstance(key, Sequence) and not isinstance(key, (str, bytes)):
            items = list(key)
            if len(items) == len(self._rows) and all(
                isinstance(item, bool) for item in items
            ):
                filtered = [dict(row) for row, keep in zip(self._rows, items) if keep]
                return SimpleCsvTable(self._columns, filtered)
            if all(isinstance(item, str) for item in items):
                missing = [col for col in items if col not in self._columns]
                if missing:
                    raise KeyError(missing[0])
                projected = [{col: row.get(col) for col in items} for row in self._rows]
                return SimpleCsvTable(items, projected)
        raise KeyError(key)

    def __getattr__(self, name: str) -> Any:
        columns = object.__getattribute__(self, "_columns")
        if name in columns:
            return self[name]
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def to_dict(self, orient: str = "records") -> Any:
        if orient == "records":
            return [dict(row) for row in self._rows]
        if orient == "list":
            return {col: [row.get(col) for row in self._rows] for col in self._columns}
        raise ValueError(f"Unsupported orient: {orient!r}")

    def rename(
        self,
        *,
        columns: Optional[Mapping[str, str]] = None,
        inplace: bool = False,
    ) -> Optional["SimpleCsvTable"]:
        mapping = dict(columns or {})
        new_columns = [str(mapping.get(col, col)) for col in self._columns]
        if inplace:
            if mapping:
                self._columns = new_columns
                for row in self._rows:
                    updated: dict[str, Any] = {}
                    for old_key, val in row.items():
                        updated[str(mapping.get(old_key, old_key))] = val
                    row.clear()
                    row.update(updated)
            return None
        new_rows = [
            {str(mapping.get(k, k)): v for k, v in row.items()} for row in self._rows
        ]
        return SimpleCsvTable(new_columns, new_rows)

    def groupby(self, by: str, *, sort: bool = False) -> _SimpleGroupBy:
        if by not in self._columns:
            raise KeyError(by)
        grouped: dict[Any, list[int]] = {}
        for idx, row in enumerate(self._rows):
            key = row.get(by)
            if is_missing_value(key):
                continue
            grouped.setdefault(key, []).append(idx)
        if sort:
            grouped = {k: grouped[k] for k in sorted(grouped)}
        return _SimpleGroupBy(grouped)


def is_tabular_table(obj: Any) -> bool:
    """Return True when ``obj`` is a ``SimpleCsvTable`` or a ``pandas.DataFrame``."""
    if isinstance(obj, SimpleCsvTable):
        return True
    pandas_mod = sys.modules.get("pandas")
    if pandas_mod is not None:
        return isinstance(obj, pandas_mod.DataFrame)
    return False


def read_csv_fallback(
    filepath_or_buffer: str | os.PathLike[str] | Any,
    *,
    encoding: str = "utf-8-sig",
) -> SimpleCsvTable:
    """Read a CSV file or text stream into a ``SimpleCsvTable`` using stdlib ``csv``."""
    if isinstance(filepath_or_buffer, (str, os.PathLike)):
        path = Path(filepath_or_buffer)
        with path.open("r", encoding=encoding, newline="") as handle:
            raw_rows = list(csv.reader(handle))
    else:
        raw_rows = list(csv.reader(filepath_or_buffer))

    if not raw_rows:
        return SimpleCsvTable([], [])

    headers = _normalize_headers(raw_rows[0])
    num_cols = len(headers)
    data_rows = [row for row in raw_rows[1:] if row]
    if not data_rows:
        return SimpleCsvTable(headers, [])

    padded_rows = [
        list(row[:num_cols]) + [""] * max(0, num_cols - len(row)) for row in data_rows
    ]
    inferred_columns: list[list[Any]] = [
        _infer_column_values([row[col_idx] for row in padded_rows])
        for col_idx in range(num_cols)
    ]

    records: list[dict[str, Any]] = []
    for row_idx in range(len(padded_rows)):
        records.append(
            {
                headers[col_idx]: inferred_columns[col_idx][row_idx]
                for col_idx in range(num_cols)
            }
        )
    return SimpleCsvTable(headers, records)


def read_csv_table(
    filepath_or_buffer: str | os.PathLike[str] | Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Read CSV with ``pandas.read_csv`` when available, else stdlib ``SimpleCsvTable``."""
    try:
        import pandas as pd
    except ImportError:
        return read_csv_fallback(filepath_or_buffer)
    return pd.read_csv(filepath_or_buffer, *args, **kwargs)


__all__ = [
    "SimpleCsvColumn",
    "SimpleCsvTable",
    "is_missing_value",
    "is_not_missing_value",
    "is_tabular_table",
    "read_csv_fallback",
    "read_csv_table",
]
