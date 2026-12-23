"""DeepLabCut & Lightning Pose interoperability (single/multi-animal CSV, H5, config.yaml)."""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import io
import json
import logging
import math
from pathlib import Path
import pickletools
import re
import shutil
import struct
import tempfile
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

if TYPE_CHECKING:
    import pandas as pd

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.labelme_coco_csv import _sanitize_output_stem
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
    dedup_pairs,
    dedup_preserve_order,
    is_finite_number,
)
from annolid.utils.atomic_io import atomic_write_text

logger = logging.getLogger(__name__)

_COORD_NAMES = frozenset({"x", "y", "likelihood"})
_INDIVIDUAL_LEVEL_NAMES = frozenset({"individuals", "individual", "animals", "animal"})


def _require_pandas() -> Any:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "DeepLabCut / Lightning Pose table import and export require 'pandas'. "
            "Install it with: pip install pandas"
        ) from exc
    return pd


@dataclass(frozen=True)
class DLCProjectConfig:
    """Subset of DeepLabCut ``config.yaml`` metadata relevant for pose interop."""

    scorer: str = "annolid"
    multianimal: bool = False
    individuals: Tuple[str, ...] = ()
    bodyparts: Tuple[str, ...] = ()
    skeleton: Tuple[Tuple[str, str], ...] = ()
    config_path: Optional[Path] = None


@dataclass(frozen=True)
class DLCTableInfo:
    """Normalized DeepLabCut / Lightning Pose DataFrame plus parsed schema."""

    df: pd.DataFrame
    multi_animal: bool
    scorer: str
    individuals: Tuple[str, ...]
    bodyparts: Tuple[str, ...]
    has_likelihood: bool
    path_columns: Tuple[Tuple[Any, ...], ...] = ()
    keypoint_columns: Tuple[Tuple[Any, ...], ...] = ()


def detect_dlc_csv_header_levels(csv_path: Path) -> int:
    """Detect whether a DeepLabCut / Lightning Pose CSV has 3 or 4 header rows."""
    try:
        with Path(csv_path).open("r", encoding="utf-8-sig", errors="replace") as fh:
            lines = [fh.readline() for _ in range(5)]
    except OSError:
        return 3

    first_cells = [
        (next(csv.reader([line]), [""])[0] if line else "").strip().lower()
        for line in lines
    ]
    if (
        len(first_cells) >= 4
        and first_cells[0] == "scorer"
        and first_cells[1] in _INDIVIDUAL_LEVEL_NAMES
        and first_cells[2] == "bodyparts"
        and first_cells[3] == "coords"
    ):
        return 4
    if (
        len(first_cells) >= 3
        and first_cells[0] == "scorer"
        and first_cells[1] == "bodyparts"
        and first_cells[2] == "coords"
    ):
        return 3
    return 3


def is_dlc_csv_file(csv_path: Path) -> bool:
    """Return True if ``csv_path`` starts with a DeepLabCut 3- or 4-row multi-index header."""
    try:
        with Path(csv_path).open("r", encoding="utf-8-sig", errors="replace") as fh:
            lines = [fh.readline() for _ in range(4)]
    except OSError:
        return False
    first_cells = [
        (next(csv.reader([line]), [""])[0] if line else "").strip().lower()
        for line in lines
    ]
    if (
        len(first_cells) >= 4
        and first_cells[0] == "scorer"
        and first_cells[1] in _INDIVIDUAL_LEVEL_NAMES
        and first_cells[2] == "bodyparts"
        and first_cells[3] == "coords"
    ):
        return True
    if (
        len(first_cells) >= 3
        and first_cells[0] == "scorer"
        and first_cells[1] == "bodyparts"
        and first_cells[2] == "coords"
    ):
        return True
    return False


def _decode_h5_value(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _read_h5_axis_index(group: Any, axis_prefix: str) -> pd.Index:
    """Decode a Pandas HDFStore fixed-format axis (Index or MultiIndex) via h5py."""
    pd = _require_pandas()
    nlevels = group.attrs.get(f"{axis_prefix}_nlevels")
    if nlevels is not None and int(nlevels) > 1:
        levels: List[List[Any]] = []
        codes: List[List[int]] = []
        names: List[Optional[str]] = []
        for lvl in range(int(nlevels)):
            lvl_ds = group[f"{axis_prefix}_level{lvl}"]
            lbl_ds = group[f"{axis_prefix}_label{lvl}"]
            lvl_vals = [_decode_h5_value(v) for v in lvl_ds[()]]
            lbl_vals = [int(c) for c in lbl_ds[()]]
            levels.append(lvl_vals)
            codes.append(lbl_vals)
            raw_name = lvl_ds.attrs.get("name")
            if raw_name is not None:
                decoded = str(_decode_h5_value(raw_name)).strip()
                names.append(None if decoded in ("", "N.") else decoded)
            else:
                names.append(None)
        return pd.MultiIndex(levels=levels, codes=codes, names=names)

    raw_vals = [_decode_h5_value(v) for v in group[axis_prefix][()]]
    return pd.Index(raw_vals)


_MAX_PICKLE_OPS = 200_000
_PICKLE_MARK = object()


def _safe_unpickle_literals(raw: bytes) -> Any:
    """Safely decode a literal-only pickle payload (lists/tuples/dicts/primitives).

    Strictly forbids all object-instantiation and callable opcodes (``GLOBAL``,
    ``STACK_GLOBAL``, ``REDUCE``, ``NEWOBJ``, ``BUILD``, ``INST``, ``OBJ``, etc.)
    so untrusted HDF5 attributes cannot execute arbitrary code.
    """
    stack: List[Any] = []
    memo: Dict[int, Any] = {}
    op_count = 0

    def _pop_mark() -> List[Any]:
        items: List[Any] = []
        while stack:
            top = stack.pop()
            if top is _PICKLE_MARK:
                items.reverse()
                return items
            items.append(top)
        raise ValueError("Malformed pickle attribute: missing MARK sentinel.")

    for opcode, arg, _pos in pickletools.genops(raw):
        op_count += 1
        if op_count > _MAX_PICKLE_OPS:
            raise ValueError(
                f"HDF5 attribute exceeds safe pickle opcode limit ({_MAX_PICKLE_OPS})."
            )
        name = opcode.name
        if name in ("PROTO", "FRAME"):
            continue
        if name == "STOP":
            return stack[-1] if stack else None
        if name == "MARK":
            stack.append(_PICKLE_MARK)
        elif name == "NONE":
            stack.append(None)
        elif name == "NEWTRUE":
            stack.append(True)
        elif name == "NEWFALSE":
            stack.append(False)
        elif name in (
            "INT",
            "BININT",
            "BININT1",
            "BININT2",
            "LONG",
            "LONG1",
            "LONG4",
            "FLOAT",
            "BINFLOAT",
            "STRING",
            "BINSTRING",
            "SHORT_BINSTRING",
            "UNICODE",
            "BINUNICODE",
            "SHORT_BINUNICODE",
            "BINUNICODE8",
            "BINBYTES",
            "SHORT_BINBYTES",
            "BINBYTES8",
            "BYTEARRAY8",
        ):
            stack.append(arg)
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_SET":
            stack.append(set())
        elif name == "LIST":
            stack.append(_pop_mark())
        elif name == "TUPLE":
            stack.append(tuple(_pop_mark()))
        elif name == "TUPLE1":
            a = stack.pop()
            stack.append((a,))
        elif name == "TUPLE2":
            b = stack.pop()
            a = stack.pop()
            stack.append((a, b))
        elif name == "TUPLE3":
            c = stack.pop()
            b = stack.pop()
            a = stack.pop()
            stack.append((a, b, c))
        elif name == "DICT":
            items = _pop_mark()
            d: Dict[Any, Any] = {}
            for i in range(0, len(items) - 1, 2):
                d[items[i]] = items[i + 1]
            stack.append(d)
        elif name == "APPEND":
            val = stack.pop()
            stack[-1].append(val)
        elif name == "APPENDS":
            items = _pop_mark()
            stack[-1].extend(items)
        elif name == "SETITEM":
            val = stack.pop()
            key = stack.pop()
            stack[-1][key] = val
        elif name == "SETITEMS":
            items = _pop_mark()
            target = stack[-1]
            for i in range(0, len(items) - 1, 2):
                target[items[i]] = items[i + 1]
        elif name == "ADDITEMS":
            items = _pop_mark()
            stack[-1].update(items)
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[int(arg)] = stack[-1]
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo[int(arg)])
        elif name == "POP":
            stack.pop()
        elif name == "POP_MARK":
            _pop_mark()
        elif name == "DUP":
            stack.append(stack[-1])
        else:
            raise ValueError(
                f"Disallowed pickle opcode '{name}' in HDF5 attribute (only primitive literals allowed)."
            )
    return stack[-1] if stack else None


def _decode_pytables_attr(raw: Any) -> Any:
    """Decode a PyTables HDF5 attribute (native value, JSON, or safe literal pickle)."""
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        if raw.ndim == 0:
            return _decode_pytables_attr(raw.item())
        return [_decode_pytables_attr(v) for v in raw.tolist()]
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        data = bytes(raw)
        if not data:
            return ""
        # Check for pickle protocol 0-5 markers before falling back to JSON/UTF-8.
        if data[:1] in (b"\x80", b"(", b"]", b"}", b"I", b"S", b"V", b"N", b"c"):
            try:
                return _safe_unpickle_literals(data)
            except ValueError as exc:
                if "Disallowed pickle opcode" in str(exc):
                    raise
            except (
                EOFError,
                IndexError,
                KeyError,
                TypeError,
                AttributeError,
                RuntimeError,
                struct.error,
            ):
                logger.debug(
                    "PyTables attribute bytes could not be unpickled as literal; "
                    "falling back to UTF-8/JSON",
                    exc_info=True,
                )
        text = data.decode("utf-8", errors="replace").strip()
        if text.startswith(("[", "{")):
            try:
                return json.loads(text)
            except (json.JSONDecodeError, ValueError, TypeError):
                logger.debug(
                    "PyTables attribute bytes text is not valid JSON",
                    exc_info=True,
                )
        return text
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith(("[", "{")):
            try:
                return json.loads(stripped)
            except (json.JSONDecodeError, ValueError, TypeError):
                logger.debug(
                    "PyTables string attribute is not valid JSON",
                    exc_info=True,
                )
        return stripped
    if isinstance(raw, np.generic):
        return raw.item()
    return raw


def _get_group_or_table_attr(group: Any, table_ds: Any, key: str) -> Any:
    if key in group.attrs:
        return _decode_pytables_attr(group.attrs[key])
    if key in table_ds.attrs:
        return _decode_pytables_attr(table_ds.attrs[key])
    return None


def _coerce_column_tuple(col: Any) -> Any:
    if isinstance(col, (list, tuple)):
        return tuple(_decode_h5_value(part) for part in col)
    return _decode_h5_value(col)


def _read_pandas_table_hdf5_group(group: Any, h5_path: Path) -> pd.DataFrame:
    """Read a Pandas PyTables ``format='table'`` HDF5 group using only ``h5py``."""
    pd = _require_pandas()
    table_ds = group["table"]
    try:
        rows = table_ds[()]
    except OSError as exc:
        msg = str(exc).lower()
        if "filter" in msg or "blosc" in msg or "compression" in msg:
            raise ImportError(
                f"{h5_path.name} uses an HDF5 compression filter not installed in h5py ({exc}). "
                "Install 'hdf5plugin' or 'tables', or use the sibling DeepLabCut .csv file."
            ) from exc
        raise

    field_names = list(rows.dtype.names or ())
    if not field_names:
        raise ValueError(
            f"PyTables 'table' dataset in {h5_path.name} has no compound fields."
        )

    levels_attr = _get_group_or_table_attr(group, table_ds, "levels")
    level_fields = [str(lvl) for lvl in (levels_attr or []) if str(lvl) in field_names]

    if level_fields:
        idx_tuples = [
            tuple(_decode_h5_value(rows[lf][i]) for lf in level_fields)
            for i in range(len(rows))
        ]
        index: pd.Index = pd.MultiIndex.from_tuples(idx_tuples)
    elif "index" in field_names:
        index = pd.Index([_decode_h5_value(v) for v in rows["index"]])
    else:
        index = pd.RangeIndex(len(rows))

    # Resolve declared non-index column labels from PyTables metadata.
    non_index_axes = _get_group_or_table_attr(group, table_ds, "non_index_axes") or []
    declared_cols: List[Any] = []
    if isinstance(non_index_axes, list):
        for entry in non_index_axes:
            if (
                isinstance(entry, (list, tuple))
                and len(entry) >= 2
                and isinstance(entry[1], (list, tuple))
            ):
                declared_cols = [_coerce_column_tuple(c) for c in entry[1]]
                break

    values_cols_attr = _get_group_or_table_attr(group, table_ds, "values_cols")
    if isinstance(values_cols_attr, list) and values_cols_attr:
        block_fields = [str(c) for c in values_cols_attr if str(c) in field_names]
    else:
        block_fields = [
            fn for fn in field_names if fn != "index" and fn not in level_fields
        ]

    col_labels: List[Any] = []
    col_arrays: List[np.ndarray] = []
    n_rows = len(rows)

    for bfield in block_fields:
        if bfield in level_fields:
            continue
        raw_arr = np.asarray(rows[bfield])
        if raw_arr.ndim == 1:
            raw_arr = raw_arr.reshape(n_rows, 1)
        kind_cols = _get_group_or_table_attr(group, table_ds, f"{bfield}_kind")
        if isinstance(kind_cols, (list, tuple)):
            block_col_labels = [_coerce_column_tuple(c) for c in kind_cols]
        elif (
            declared_cols
            and len(block_fields) == 1
            and len(declared_cols) == raw_arr.shape[1]
        ):
            block_col_labels = list(declared_cols)
        else:
            block_col_labels = (
                [bfield]
                if raw_arr.shape[1] == 1
                else [f"{bfield}_{j}" for j in range(raw_arr.shape[1])]
            )

        for j in range(min(raw_arr.shape[1], len(block_col_labels))):
            col_labels.append(block_col_labels[j])
            col_arrays.append(raw_arr[:, j])

    if not col_labels:
        raise ValueError(
            f"No value columns could be decoded from PyTables table in {h5_path.name}."
        )

    # Reorder columns to match non_index_axes declaration order when available.
    by_col = {lbl: arr for lbl, arr in zip(col_labels, col_arrays)}
    if declared_cols and all(c in by_col for c in declared_cols):
        ordered_labels = list(declared_cols)
    else:
        ordered_labels = list(col_labels)

    if all(isinstance(c, tuple) for c in ordered_labels):
        columns: pd.Index = pd.MultiIndex.from_tuples(ordered_labels)
    else:
        columns = pd.Index(ordered_labels)

    matrix = np.column_stack(
        [
            pd.to_numeric(pd.Series(by_col[c]), errors="coerce").to_numpy(
                dtype=np.float64
            )
            for c in ordered_labels
        ]
    )
    return pd.DataFrame(matrix, index=index, columns=columns)


def _read_pandas_hdf5_via_h5py(h5_path: Path) -> pd.DataFrame:
    """Read a DeepLabCut Pandas HDF5 file (``fixed`` or ``table`` format) using only ``h5py``."""
    pd = _require_pandas()
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading DeepLabCut .h5 files requires 'h5py' (or 'tables'). "
            "Install with: pip install 'annolid[sleap]' or export a .csv from DeepLabCut."
        ) from exc

    with h5py.File(h5_path, "r") as h5:
        target_group = None
        for preferred in ("df_with_missing", "tracks", "keypoints", "df"):
            if preferred in h5 and isinstance(h5[preferred], h5py.Group):
                target_group = h5[preferred]
                break
        if target_group is None:
            for key in h5.keys():
                obj = h5[key]
                if isinstance(obj, h5py.Group) and (
                    "axis0" in obj or "axis0_level0" in obj or "table" in obj
                ):
                    target_group = obj
                    break
        if target_group is None:
            raise ValueError(
                f"Could not find a DeepLabCut DataFrame group in {h5_path}. "
                f"Root keys: {list(h5.keys())}"
            )

        if "table" in target_group and "block0_values" not in target_group:
            return _read_pandas_table_hdf5_group(target_group, h5_path)

        columns = _read_h5_axis_index(target_group, "axis0")
        index = _read_h5_axis_index(target_group, "axis1")
        n_rows = len(index)
        n_cols = len(columns)

        data = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
        n_blocks = int(target_group.attrs.get("nblocks", 0) or 0)
        if n_blocks <= 0:
            block_ids = sorted(
                int(k[5 : k.index("_values")])
                for k in target_group.keys()
                if k.startswith("block") and k.endswith("_values")
            )
        else:
            block_ids = list(range(n_blocks))

        if not block_ids:
            raise ValueError(f"No data blocks found in DeepLabCut HDF5 file: {h5_path}")

        col_positions_by_label: Dict[Any, deque[int]] = {}
        for col_pos, col_lbl in enumerate(columns.tolist()):
            col_positions_by_label.setdefault(col_lbl, deque()).append(col_pos)
        assigned_cols: set[int] = set()

        def _map_labels_to_positions(labels: Sequence[Any]) -> List[int]:
            positions: List[int] = []
            for lbl in labels:
                key = tuple(lbl) if isinstance(lbl, list) else lbl
                queue = col_positions_by_label.get(key)
                if queue:
                    pos = queue.popleft()
                    positions.append(pos)
                    assigned_cols.add(pos)
                else:
                    positions.append(-1)
            return positions

        for b_idx in block_ids:
            vals_key = f"block{b_idx}_values"
            items_key = f"block{b_idx}_items"
            if vals_key not in target_group:
                continue
            try:
                vals = np.asarray(target_group[vals_key][()])
            except OSError as exc:
                msg = str(exc).lower()
                if "filter" in msg or "blosc" in msg or "compression" in msg:
                    raise ImportError(
                        f"{h5_path.name} uses an HDF5 compression filter not installed in h5py ({exc}). "
                        "Install 'hdf5plugin' or 'tables', or use the sibling DeepLabCut .csv file."
                    ) from exc
                raise

            has_multi_items = (
                f"{items_key}_nlevels" in target_group.attrs
                and int(target_group.attrs[f"{items_key}_nlevels"]) > 1
            ) or f"{items_key}_level0" in target_group
            axis_fallback_key = f"{items_key}_axis"
            has_axis_fallback = (
                axis_fallback_key in target_group
                or f"{axis_fallback_key}_level0" in target_group
            )

            col_positions: Optional[List[int]] = None
            if has_multi_items:
                block_items_idx = _read_h5_axis_index(target_group, items_key)
                col_positions = _map_labels_to_positions(block_items_idx.tolist())
            elif items_key in target_group:
                raw_items = target_group[items_key][()]
                raw_arr = np.asarray(raw_items)
                if np.issubdtype(raw_arr.dtype, np.integer):
                    int_items = [int(i) for i in raw_arr.tolist()]
                    if not isinstance(columns, pd.MultiIndex) and all(
                        bool(col_positions_by_label.get(i)) for i in int_items
                    ):
                        col_positions = _map_labels_to_positions(int_items)
                    else:
                        col_positions = int_items
                        assigned_cols.update(
                            pos for pos in col_positions if 0 <= pos < n_cols
                        )
                else:
                    decoded_items = [_decode_h5_value(v) for v in raw_items]
                    col_positions = _map_labels_to_positions(decoded_items)
            elif has_axis_fallback:
                block_items_idx = _read_h5_axis_index(target_group, axis_fallback_key)
                col_positions = _map_labels_to_positions(block_items_idx.tolist())

            if vals.ndim == 1:
                if (
                    col_positions is not None
                    and len(col_positions) == 1
                    and vals.shape[0] == n_rows
                ):
                    vals = vals.reshape(n_rows, 1)
                elif (
                    col_positions is not None
                    and n_rows == 1
                    and vals.shape[0] == len(col_positions)
                ):
                    vals = vals.reshape(1, len(col_positions))
                else:
                    vals = vals.reshape(n_rows, -1)
            elif vals.ndim == 2:
                # Pandas fixed HDF5 stores values as (n_rows, n_block_cols) or transposed.
                if vals.shape[0] != n_rows and vals.shape[1] == n_rows:
                    vals = vals.T
                elif (
                    col_positions is not None
                    and vals.shape[0] == len(col_positions)
                    and vals.shape[1] == n_rows
                    and len(col_positions) != n_rows
                ):
                    vals = vals.T

            if col_positions is None:
                remaining = [p for p in range(n_cols) if p not in assigned_cols]
                col_positions = (
                    remaining[: vals.shape[1]]
                    if len(remaining) >= vals.shape[1]
                    else list(range(vals.shape[1]))
                )
                assigned_cols.update(pos for pos in col_positions if 0 <= pos < n_cols)

            for src_j, dst_col in enumerate(col_positions):
                if 0 <= dst_col < n_cols and src_j < vals.shape[1]:
                    try:
                        data[:, dst_col] = vals[:, src_j].astype(np.float64)
                    except (TypeError, ValueError):
                        pass

        return pd.DataFrame(data, index=index, columns=columns)


# Backward-compatible internal alias
_read_pandas_fixed_hdf5_via_h5py = _read_pandas_hdf5_via_h5py


def read_dlc_raw_dataframe(
    path: str | Path,
    *,
    for_training: bool = False,
) -> pd.DataFrame:
    """Read a DeepLabCut / Lightning Pose CSV or H5 file into a MultiIndex DataFrame."""
    pd = _require_pandas()
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"DeepLabCut file not found: {target}")

    suffix = target.suffix.lower()
    if suffix in (".h5", ".hdf", ".hdf5"):
        try:
            df = pd.read_hdf(target)
            if isinstance(df, pd.DataFrame):
                return df
        except ImportError:
            pass
        except (
            OSError,
            ValueError,
            LookupError,
            TypeError,
            RuntimeError,
            AttributeError,
            NotImplementedError,
        ):
            # Fall back to pure-h5py fixed-format reader before propagating error.
            logger.debug(
                "pandas.read_hdf failed for %s; falling back to h5py reader",
                target,
                exc_info=True,
            )
        return _read_pandas_fixed_hdf5_via_h5py(target)

    header_levels = detect_dlc_csv_header_levels(target)
    if for_training:
        df = pd.read_csv(target, header=list(range(header_levels)))
    else:
        df = pd.read_csv(target, header=list(range(header_levels)), index_col=0)
    return df


def _clean_multiindex_columns(columns: pd.Index) -> pd.MultiIndex:
    pd = _require_pandas()
    if not isinstance(columns, pd.MultiIndex):
        raise ValueError(
            "Expected a 3- or 4-level MultiIndex header for DeepLabCut data."
        )
    cleaned_tuples = [
        tuple(str(part).strip() for part in col) for col in columns.tolist()
    ]
    nlevels = columns.nlevels
    if nlevels == 4:
        names = ["scorer", "individuals", "bodyparts", "coords"]
    elif nlevels == 3:
        names = ["scorer", "bodyparts", "coords"]
    else:
        raise ValueError(
            f"Unsupported DeepLabCut column header depth: expected 3 or 4 levels, got {nlevels}."
        )
    return pd.MultiIndex.from_tuples(cleaned_tuples, names=names)


def parse_dlc_table(
    path: str | Path,
    *,
    is_multi_animal: Optional[bool] = None,
    for_training: bool = False,
) -> DLCTableInfo:
    """Load and normalize a DeepLabCut / Lightning Pose CSV or H5 table."""
    pd = _require_pandas()
    df = read_dlc_raw_dataframe(path, for_training=for_training)
    if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels not in (3, 4):
        raise ValueError(
            f"Not a valid DeepLabCut multi-index table ({Path(path).name}): "
            f"expected 3 or 4 header levels."
        )

    df = df.copy()
    df.columns = _clean_multiindex_columns(df.columns)
    nlevels = df.columns.nlevels
    detected_multi = nlevels == 4
    if is_multi_animal is not None and bool(is_multi_animal) != detected_multi:
        # Honor the actual file structure rather than crashing with a KeyError,
        # while allowing explicit single-animal hints only when compatible.
        multi_animal = detected_multi
    else:
        multi_animal = detected_multi

    kp_cols: List[Tuple[Any, ...]] = []
    path_cols: List[Tuple[Any, ...]] = []
    scorers: List[str] = []
    individuals: List[str] = []
    bodyparts: List[str] = []
    has_likelihood = False

    for col in df.columns:
        coord = str(col[-1]).strip().lower()
        scorer = str(col[0]).strip()
        if coord not in _COORD_NAMES:
            path_cols.append(tuple(col))
            continue
        if (
            not scorer
            or scorer.lower().startswith("unnamed:")
            or scorer.lower() == "scorer"
        ):
            path_cols.append(tuple(col))
            continue
        bp = str(col[-2]).strip()
        if not bp or bp.lower().startswith("unnamed:"):
            continue
        if scorer not in scorers:
            scorers.append(scorer)
        if multi_animal:
            ind = str(col[1]).strip()
            if (
                ind
                and not ind.lower().startswith("unnamed:")
                and ind not in individuals
            ):
                individuals.append(ind)
        if bp not in bodyparts:
            bodyparts.append(bp)
        if coord == "likelihood":
            has_likelihood = True
        kp_cols.append(tuple(col))

    if not kp_cols:
        raise ValueError(
            f"No DeepLabCut coordinate columns (x/y/likelihood) found in {Path(path).name}."
        )

    return DLCTableInfo(
        df=df,
        multi_animal=multi_animal,
        scorer=scorers[0] if scorers else "annolid",
        individuals=tuple(individuals),
        bodyparts=tuple(bodyparts),
        has_likelihood=has_likelihood,
        path_columns=tuple(path_cols),
        keypoint_columns=tuple(kp_cols),
    )


def read_dlc_project_config(config_path: str | Path) -> Optional[DLCProjectConfig]:
    """Parse a DeepLabCut ``config.yaml`` if it exists."""
    p = Path(config_path).expanduser()
    if not p.is_file():
        return None
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None

    scorer = str(raw.get("scorer") or "annolid").strip() or "annolid"
    multianimal = bool(raw.get("multianimalproject", False))

    raw_individuals = raw.get("individuals") or []
    individuals = dedup_preserve_order(
        raw_individuals if isinstance(raw_individuals, list) else []
    )
    if len(individuals) > 1:
        multianimal = True

    bp_list: List[str] = []
    for key in ("multianimalbodyparts", "bodyparts", "uniquebodyparts"):
        val = raw.get(key)
        if isinstance(val, list):
            bp_list.extend(str(item).strip() for item in val if str(item).strip())
    bodyparts = dedup_preserve_order(bp_list)

    skeleton_edges: List[Tuple[str, str]] = []
    raw_skel = raw.get("skeleton")
    if isinstance(raw_skel, list):
        for pair in raw_skel:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                a = str(pair[0]).strip()
                b = str(pair[1]).strip()
                if a and b and a != b:
                    skeleton_edges.append((a, b))

    return DLCProjectConfig(
        scorer=scorer,
        multianimal=multianimal,
        individuals=tuple(individuals),
        bodyparts=tuple(bodyparts),
        skeleton=tuple(dedup_pairs(skeleton_edges)),
        config_path=p,
    )


def discover_dlc_config_near(path: str | Path) -> Optional[DLCProjectConfig]:
    """Search ``path`` and up to 2 ancestor directories for a DLC ``config.yaml``."""
    start = Path(path).expanduser().resolve()
    search_dirs = [start if start.is_dir() else start.parent]
    for parent in list(search_dirs[0].parents)[:2]:
        search_dirs.append(parent)
    for folder in search_dirs:
        candidate = folder / "config.yaml"
        cfg = read_dlc_project_config(candidate)
        if cfg is not None and (cfg.bodyparts or cfg.skeleton or cfg.individuals):
            return cfg
    return None


def find_dlc_analysis_file_for_video(video_path: str | Path) -> Optional[Path]:
    """Locate a matching DeepLabCut / Lightning Pose analysis CSV or H5 beside ``video_path``.

    Search priority:
    1. Exact sibling ``<video_stem>.csv`` (preserves legacy Annolid contract)
    2. Filtered DLC CSV ``<video_stem>DLC_*filtered*.csv``
    3. Standard DLC CSV ``<video_stem>DLC_*.csv``
    4. Exact sibling ``<video_stem>.h5``
    5. Filtered DLC H5 ``<video_stem>DLC_*filtered*.h5``
    6. Standard DLC H5 ``<video_stem>DLC_*.h5``
    """
    vp = Path(video_path).expanduser()
    parent = vp.parent
    stem = vp.stem
    if not parent.is_dir():
        return None

    exact_csv = vp.with_suffix(".csv")
    if exact_csv.is_file() and is_dlc_csv_file(exact_csv):
        return exact_csv

    dlc_csvs = sorted(
        p for p in parent.glob(f"{stem}DLC_*.csv") if p.is_file() and is_dlc_csv_file(p)
    )
    filtered_csvs = [p for p in dlc_csvs if "filtered" in p.stem.lower()]
    if filtered_csvs:
        return filtered_csvs[-1]
    if dlc_csvs:
        return dlc_csvs[-1]

    # Lightning Pose sometimes names predictions `<video_stem>_predictions.csv`
    lp_csvs = sorted(
        p for p in parent.glob(f"{stem}*.csv") if p.is_file() and is_dlc_csv_file(p)
    )
    if lp_csvs:
        return lp_csvs[0]

    exact_h5 = vp.with_suffix(".h5")
    if exact_h5.is_file():
        return exact_h5

    dlc_h5s = sorted(p for p in parent.glob(f"{stem}DLC_*.h5") if p.is_file())
    filtered_h5s = [p for p in dlc_h5s if "filtered" in p.stem.lower()]
    if filtered_h5s:
        return filtered_h5s[-1]
    if dlc_h5s:
        return dlc_h5s[-1]

    return None


def _probe_video_dimensions(
    video_path: Optional[str | Path],
) -> Tuple[Optional[int], Optional[int]]:
    if not video_path:
        return None, None
    vp = Path(video_path).expanduser()
    if not vp.is_file():
        return None, None
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise OSError(f"Error opening video file: {vp}")
    try:
        ret, frame = cap.read()
        if ret and frame is not None and hasattr(frame, "shape"):
            h, w = int(frame.shape[0]), int(frame.shape[1])
            if w > 0 and h > 0:
                return w, h
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w > 0 and h > 0:
            return w, h
        raise OSError(f"Could not read the first frame from video: {vp}")
    finally:
        cap.release()


def read_dlc_analysis(
    source_path: str | Path,
    *,
    video_path: Optional[str | Path] = None,
    config_path: Optional[str | Path] = None,
    min_likelihood: Optional[float] = None,
    is_multi_animal: Optional[bool] = None,
    default_instance: str = "mouse",
) -> PoseDataset:
    """Read a DeepLabCut / Lightning Pose analysis CSV or H5 into a ``PoseDataset``."""
    pd = _require_pandas()
    table_path = Path(source_path).expanduser().resolve()
    table = parse_dlc_table(
        table_path, is_multi_animal=is_multi_animal, for_training=False
    )

    cfg = (
        read_dlc_project_config(config_path)
        if config_path
        else discover_dlc_config_near(table_path)
    )
    img_w, img_h = _probe_video_dimensions(video_path)

    df = table.df
    index_numeric = pd.to_numeric(df.index, errors="coerce")
    use_positional = bool(index_numeric.isna().any())
    frame_indices = (
        list(range(len(df)))
        if use_positional
        else [int(v) for v in index_numeric.tolist()]
    )

    # Pre-group column tuples per (individual, bodypart) for fast O(N) extraction.
    if table.multi_animal:
        instance_order = list(table.individuals)
    else:
        inst_default = str(default_instance or "mouse").strip() or "mouse"
        instance_order = [inst_default]

    col_lookup: Dict[Tuple[str, str], Dict[str, Tuple[Any, ...]]] = {}
    for col in table.keypoint_columns:
        coord = str(col[-1]).strip().lower()
        if table.multi_animal:
            ind = str(col[1]).strip()
            bp = str(col[2]).strip()
        else:
            ind = instance_order[0]
            bp = str(col[1]).strip()
        col_lookup.setdefault((ind, bp), {})[coord] = col

    # Extract numpy arrays per column once to avoid slow per-cell pandas lookups.
    col_arrays: Dict[Tuple[Any, ...], np.ndarray] = {}
    for col in table.keypoint_columns:
        series = df[col]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        col_arrays[col] = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=np.float64, copy=False
        )

    min_like_val = (
        float(min_likelihood)
        if min_likelihood is not None and is_finite_number(min_likelihood)
        else None
    )

    video_name = Path(video_path).stem if video_path else table_path.stem
    frames: List[PoseFrame] = []
    warnings: List[str] = []
    if use_positional:
        warnings.append(
            f"{table_path.name} has a non-numeric index; mapped rows to sequential frame indices."
        )

    for row_idx, frame_idx in enumerate(frame_indices):
        frame_instances: List[PoseInstance] = []
        for track_idx, ind in enumerate(instance_order):
            kps: Dict[str, PosePoint] = {}
            scores: List[float] = []
            for bp in table.bodyparts:
                coord_cols = col_lookup.get((ind, bp))
                if not coord_cols or "x" not in coord_cols or "y" not in coord_cols:
                    continue
                x_val = float(col_arrays[coord_cols["x"]][row_idx])
                y_val = float(col_arrays[coord_cols["y"]][row_idx])
                if not (math.isfinite(x_val) and math.isfinite(y_val)):
                    continue
                like_val: Optional[float] = None
                if "likelihood" in coord_cols:
                    raw_like = float(col_arrays[coord_cols["likelihood"]][row_idx])
                    if math.isfinite(raw_like):
                        like_val = raw_like
                if (
                    min_like_val is not None
                    and like_val is not None
                    and like_val < min_like_val
                ):
                    continue
                if like_val is not None:
                    scores.append(like_val)
                kps[bp] = PosePoint(
                    x=x_val,
                    y=y_val,
                    score=like_val,
                    visibility=int(KeypointVisibility.VISIBLE),
                )
            if kps:
                inst_score = float(np.mean(scores)) if scores else None
                frame_instances.append(
                    PoseInstance(
                        instance_name=ind,
                        keypoints=kps,
                        track_id=track_idx if table.multi_animal else None,
                        score=inst_score,
                        is_predicted=table.has_likelihood,
                    )
                )
        frames.append(
            PoseFrame(
                frame_index=int(frame_idx),
                instances=frame_instances,
                image_width=img_w,
                image_height=img_h,
                video_index=0,
                video_name=video_name,
            )
        )

    edges = list(cfg.skeleton) if cfg and cfg.skeleton else []
    ordered_kps = list(table.bodyparts)
    if cfg and cfg.bodyparts:
        # Preserve config bodypart order first, then any additional columns.
        ordered_kps = dedup_preserve_order(list(cfg.bodyparts) + ordered_kps)

    return PoseDataset(
        frames=frames,
        keypoints=ordered_kps,
        edges=edges,
        instances=list(instance_order) if table.multi_animal else [instance_order[0]],
        scorer=table.scorer,
        multi_animal=table.multi_animal,
        source_format="deeplabcut_h5"
        if table_path.suffix.lower() in (".h5", ".hdf", ".hdf5")
        else "deeplabcut_csv",
        video_paths={0: str(Path(video_path).expanduser())} if video_path else {},
        metadata={
            "source_path": str(table_path),
            "has_likelihood": table.has_likelihood,
            "config_path": str(cfg.config_path) if cfg and cfg.config_path else None,
        },
        warnings=warnings,
    )


def _build_single_animal_flat_columns(
    instances: Sequence[str],
    keypoints: Sequence[str],
) -> List[Tuple[str, str, str]]:
    """Return ``(instance_name, keypoint_name, csv_bodypart_name)`` triples for 3-level DLC output.

    Preserves all animals when ``multi_animal=False`` is explicitly requested on a
    multi-instance dataset (matching the 3-level SimBA / B-SOiD / VAME convention).
    """
    if len(instances) <= 1:
        inst0 = instances[0] if instances else "individual1"
        return [(inst0, bp, bp) for bp in keypoints]

    single_centroid_only = list(keypoints) == ["centroid"]
    flat_cols: List[Tuple[str, str, str]] = []
    used_names: set[str] = set()
    for ind in instances:
        for bp in keypoints:
            base = ind if single_centroid_only else f"{ind}_{bp}"
            col_name = base
            suffix = 2
            while col_name in used_names:
                col_name = f"{base}_{suffix}"
                suffix += 1
            used_names.add(col_name)
            flat_cols.append((ind, bp, col_name))
    return flat_cols


def _resolve_dlc_export_frames(
    dataset: PoseDataset,
    *,
    fill_missing_frames: bool = False,
    total_frames: Optional[int] = None,
) -> List[PoseFrame]:
    """Return frames to export, optionally padded to contiguous ``0..N-1`` rows."""
    sorted_frames = sorted(
        dataset.frames, key=lambda f: (int(f.video_index), int(f.frame_index))
    )
    if not fill_missing_frames and total_frames is None:
        return sorted_frames

    by_idx: Dict[int, PoseFrame] = {}
    for frame in sorted_frames:
        fidx = int(frame.frame_index)
        if fidx < 0:
            continue
        existing = by_idx.get(fidx)
        if existing is None:
            by_idx[fidx] = frame
        else:
            # Merge instances if duplicate frame indices exist.
            merged = list(existing.instances) + list(frame.instances)
            by_idx[fidx] = PoseFrame(
                frame_index=fidx,
                instances=merged,
                image_path=existing.image_path or frame.image_path,
                image_width=existing.image_width or frame.image_width,
                image_height=existing.image_height or frame.image_height,
                video_index=existing.video_index,
                video_name=existing.video_name or frame.video_name,
                source_json_path=existing.source_json_path or frame.source_json_path,
                source_image_path=existing.source_image_path or frame.source_image_path,
            )

    max_obs = max(by_idx.keys(), default=-1)
    n_frames = max(int(total_frames or 0), max_obs + 1)
    if n_frames <= 0:
        return []
    return [
        by_idx.get(fidx, PoseFrame(frame_index=fidx, instances=[]))
        for fidx in range(n_frames)
    ]


def write_dlc_analysis_csv(
    dataset: PoseDataset,
    output_csv: str | Path,
    *,
    scorer: Optional[str] = None,
    multi_animal: Optional[bool] = None,
    default_likelihood: float = 1.0,
    fill_missing_frames: bool = False,
    total_frames: Optional[int] = None,
) -> Path:
    """Export a ``PoseDataset`` to a DeepLabCut / Lightning Pose / SimBA / B-SOiD / VAME-compatible CSV.

    Produces:
    - 3 header rows (``scorer``, ``bodyparts``, ``coords``) for single-animal (or flattened) data, or
    - 4 header rows (``scorer``, ``individuals``, ``bodyparts``, ``coords``) for multi-animal data.
    """
    out_path = Path(output_csv).expanduser().resolve()
    keypoints = dataset.resolved_keypoints()
    if not keypoints:
        raise ValueError("Cannot export DeepLabCut CSV: dataset contains no keypoints.")

    scorer_name = str(scorer or dataset.scorer or "annolid").strip() or "annolid"
    use_multi = (
        bool(multi_animal) if multi_animal is not None else dataset.is_multi_animal()
    )
    instances, slot_map = dataset.resolve_instance_slots()
    if not instances:
        instances = ["individual1"]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    flat_cols: List[Tuple[str, str, str]] = []

    if use_multi:
        row_scorer = ["scorer"]
        row_ind = ["individuals"]
        row_bp = ["bodyparts"]
        row_coords = ["coords"]
        for ind in instances:
            for bp in keypoints:
                for coord in ("x", "y", "likelihood"):
                    row_scorer.append(scorer_name)
                    row_ind.append(ind)
                    row_bp.append(bp)
                    row_coords.append(coord)
        writer.writerow(row_scorer)
        writer.writerow(row_ind)
        writer.writerow(row_bp)
        writer.writerow(row_coords)
    else:
        flat_cols = _build_single_animal_flat_columns(instances, keypoints)
        row_scorer = ["scorer"]
        row_bp = ["bodyparts"]
        row_coords = ["coords"]
        for _ind, _bp, col_bp in flat_cols:
            for coord in ("x", "y", "likelihood"):
                row_scorer.append(scorer_name)
                row_bp.append(col_bp)
                row_coords.append(coord)
        writer.writerow(row_scorer)
        writer.writerow(row_bp)
        writer.writerow(row_coords)

    export_frames = _resolve_dlc_export_frames(
        dataset,
        fill_missing_frames=fill_missing_frames,
        total_frames=total_frames,
    )
    for frame in export_frames:
        row: List[Any] = [int(frame.frame_index)]
        by_inst: Dict[str, PoseInstance] = {}
        for inst in frame.instances:
            name = (
                slot_map.get(id(inst))
                or str(inst.instance_name or "").strip()
                or instances[0]
            )
            if name not in by_inst:
                by_inst[name] = inst

        if use_multi:
            for ind in instances:
                inst_obj = by_inst.get(ind)
                for bp in keypoints:
                    pt = inst_obj.keypoints.get(bp) if inst_obj is not None else None
                    if pt is not None and pt.is_valid:
                        like = (
                            float(pt.score)
                            if pt.score is not None and math.isfinite(float(pt.score))
                            else float(default_likelihood)
                        )
                        row.extend(
                            [f"{float(pt.x):.4f}", f"{float(pt.y):.4f}", f"{like:.6f}"]
                        )
                    else:
                        row.extend(["", "", ""])
        else:
            single_inst_mode = len(instances) == 1
            for ind, bp, _col_bp in flat_cols:
                inst_obj = by_inst.get(ind)
                if inst_obj is None and single_inst_mode and frame.instances:
                    inst_obj = frame.instances[0]
                pt = inst_obj.keypoints.get(bp) if inst_obj is not None else None
                if pt is not None and pt.is_valid:
                    like = (
                        float(pt.score)
                        if pt.score is not None and math.isfinite(float(pt.score))
                        else float(default_likelihood)
                    )
                    row.extend(
                        [f"{float(pt.x):.4f}", f"{float(pt.y):.4f}", f"{like:.6f}"]
                    )
                else:
                    row.extend(["", "", ""])
        writer.writerow(row)

    atomic_write_text(out_path, buf.getvalue(), encoding="utf-8")
    return out_path


def _encode_h5_string_array(values: Sequence[Any]) -> np.ndarray:
    """Encode strings as fixed-length UTF-8 byte array compatible with h5py & PyTables."""
    encoded = [str(v).encode("utf-8") for v in values]
    max_len = max((len(b) for b in encoded), default=1)
    return np.asarray(encoded, dtype=f"S{max(1, max_len)}")


def _write_h5_axis_index(group: Any, axis_prefix: str, index: pd.Index) -> None:
    """Write a Pandas Index or MultiIndex in standard HDFStore fixed format."""
    pd = _require_pandas()
    if isinstance(index, pd.MultiIndex):
        group.attrs[f"{axis_prefix}_variety"] = np.bytes_(b"multi")
        group.attrs[f"{axis_prefix}_nlevels"] = int(index.nlevels)
        for lvl in range(index.nlevels):
            lvl_vals = list(index.levels[lvl])
            codes = np.asarray(index.codes[lvl], dtype=np.int64)
            if lvl_vals and all(
                isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                for v in lvl_vals
            ):
                lvl_arr = np.asarray(lvl_vals, dtype=np.int64)
                kind = b"integer"
            else:
                lvl_arr = _encode_h5_string_array(lvl_vals)
                kind = b"string"
            lvl_ds = group.create_dataset(f"{axis_prefix}_level{lvl}", data=lvl_arr)
            lvl_ds.attrs["kind"] = np.bytes_(kind)
            lvl_ds.attrs["name"] = np.bytes_(
                str(index.names[lvl] or "N.").encode("utf-8")
            )
            lbl_ds = group.create_dataset(f"{axis_prefix}_label{lvl}", data=codes)
            lbl_ds.attrs["name"] = np.bytes_(b"N.")
        return

    group.attrs[f"{axis_prefix}_variety"] = np.bytes_(b"regular")
    vals = list(index)
    if vals and all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in vals
    ):
        arr = np.asarray(vals, dtype=np.int64)
        kind = b"integer"
    else:
        arr = _encode_h5_string_array(vals)
        kind = b"string"
    ds = group.create_dataset(axis_prefix, data=arr)
    ds.attrs["kind"] = np.bytes_(kind)
    ds.attrs["name"] = np.bytes_(str(index.name or "N.").encode("utf-8"))


def _write_pandas_fixed_hdf5(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    key: str = "df_with_missing",
) -> Path:
    """Write a DeepLabCut-compatible Pandas fixed-format HDF5 file atomically.

    Uses PyTables via ``DataFrame.to_hdf`` when ``tables`` is installed, and
    otherwise writes the standard Pandas HDFStore fixed-format schema directly
    with ``h5py`` (no PyTables dependency required).
    """
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=str(out.parent),
        prefix=f".{out.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp_fh:
        tmp_path = Path(tmp_fh.name)

    try:
        try:
            import tables as _tables  # noqa: F401

            df.to_hdf(str(tmp_path), key=key, mode="w", format="fixed")
            tmp_path.replace(out)
            return out
        except ImportError:
            pass

        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "Writing DeepLabCut .h5 files requires 'h5py' (or 'tables'). "
                "Install with: pip install 'annolid[sleap]'."
            ) from exc

        with h5py.File(tmp_path, "w") as h5:
            h5.attrs["TITLE"] = np.bytes_(b"")
            h5.attrs["CLASS"] = np.bytes_(b"GROUP")
            h5.attrs["VERSION"] = np.bytes_(b"1.0")
            h5.attrs["PYTABLES_FORMAT_VERSION"] = np.bytes_(b"2.1")

            grp = h5.create_group(key)
            grp.attrs["CLASS"] = np.bytes_(b"GROUP")
            grp.attrs["TITLE"] = np.bytes_(b"")
            grp.attrs["VERSION"] = np.bytes_(b"1.0")
            grp.attrs["pandas_type"] = np.bytes_(b"frame")
            grp.attrs["pandas_version"] = np.bytes_(b"0.15.2")
            grp.attrs["ndim"] = 2
            grp.attrs["nblocks"] = 1
            grp.attrs["encoding"] = np.bytes_(b"UTF-8")

            _write_h5_axis_index(grp, "axis0", df.columns)
            _write_h5_axis_index(grp, "axis1", df.index)

            matrix = np.asarray(df.to_numpy(dtype=np.float64), dtype=np.float64)
            vals_ds = grp.create_dataset("block0_values", data=matrix)
            vals_ds.attrs["transposed"] = 1
            grp.create_dataset(
                "block0_items", data=np.arange(df.shape[1], dtype=np.int64)
            )
            _write_h5_axis_index(grp, "block0_items_axis", df.columns)

        tmp_path.replace(out)
        return out
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _build_dlc_analysis_dataframe(
    dataset: PoseDataset,
    *,
    scorer: Optional[str] = None,
    multi_animal: Optional[bool] = None,
    default_likelihood: float = 1.0,
    fill_missing_frames: bool = False,
    total_frames: Optional[int] = None,
) -> pd.DataFrame:
    """Build a 3- or 4-level DeepLabCut analysis MultiIndex DataFrame."""
    pd = _require_pandas()
    keypoints = dataset.resolved_keypoints()
    if not keypoints:
        raise ValueError(
            "Cannot export DeepLabCut table: dataset contains no keypoints."
        )

    use_multi = (
        bool(multi_animal) if multi_animal is not None else dataset.is_multi_animal()
    )
    instances, slot_map = dataset.resolve_instance_slots()
    if not instances:
        instances = ["individual1"]
    scorer_name = str(scorer or dataset.scorer or "annolid").strip() or "annolid"

    tuples: List[Tuple[str, ...]] = []
    flat_cols: List[Tuple[str, str, str]] = []
    if use_multi:
        for ind in instances:
            for bp in keypoints:
                for coord in ("x", "y", "likelihood"):
                    tuples.append((scorer_name, ind, bp, coord))
        columns = pd.MultiIndex.from_tuples(
            tuples, names=["scorer", "individuals", "bodyparts", "coords"]
        )
    else:
        flat_cols = _build_single_animal_flat_columns(instances, keypoints)
        for _ind, _bp, col_bp in flat_cols:
            for coord in ("x", "y", "likelihood"):
                tuples.append((scorer_name, col_bp, coord))
        columns = pd.MultiIndex.from_tuples(
            tuples, names=["scorer", "bodyparts", "coords"]
        )

    export_frames = _resolve_dlc_export_frames(
        dataset,
        fill_missing_frames=fill_missing_frames,
        total_frames=total_frames,
    )
    frame_indices = [int(f.frame_index) for f in export_frames]
    matrix = np.full((len(export_frames), len(tuples)), np.nan, dtype=np.float64)

    single_inst_mode = len(instances) == 1
    for row_idx, frame in enumerate(export_frames):
        by_inst: Dict[str, PoseInstance] = {}
        for inst in frame.instances:
            name = (
                slot_map.get(id(inst))
                or str(inst.instance_name or "").strip()
                or instances[0]
            )
            if name not in by_inst:
                by_inst[name] = inst

        col_idx = 0
        if use_multi:
            for ind in instances:
                inst_obj = by_inst.get(ind)
                for bp in keypoints:
                    pt = inst_obj.keypoints.get(bp) if inst_obj is not None else None
                    if pt is not None and pt.is_valid:
                        like = (
                            float(pt.score)
                            if pt.score is not None and math.isfinite(float(pt.score))
                            else float(default_likelihood)
                        )
                        matrix[row_idx, col_idx] = float(pt.x)
                        matrix[row_idx, col_idx + 1] = float(pt.y)
                        matrix[row_idx, col_idx + 2] = like
                    col_idx += 3
        else:
            for ind, bp, _col_bp in flat_cols:
                inst_obj = by_inst.get(ind)
                if inst_obj is None and single_inst_mode and frame.instances:
                    inst_obj = frame.instances[0]
                pt = inst_obj.keypoints.get(bp) if inst_obj is not None else None
                if pt is not None and pt.is_valid:
                    like = (
                        float(pt.score)
                        if pt.score is not None and math.isfinite(float(pt.score))
                        else float(default_likelihood)
                    )
                    matrix[row_idx, col_idx] = float(pt.x)
                    matrix[row_idx, col_idx + 1] = float(pt.y)
                    matrix[row_idx, col_idx + 2] = like
                col_idx += 3

    return pd.DataFrame(
        matrix, index=pd.Index(frame_indices, dtype=np.int64), columns=columns
    )


def write_dlc_analysis_h5(
    dataset: PoseDataset,
    output_path: str | Path,
    *,
    scorer: Optional[str] = None,
    multi_animal: Optional[bool] = None,
    default_likelihood: float = 1.0,
    fill_missing_frames: bool = False,
    total_frames: Optional[int] = None,
) -> Path:
    """Export a ``PoseDataset`` to a DeepLabCut / Lightning Pose analysis ``.h5`` file."""
    df = _build_dlc_analysis_dataframe(
        dataset,
        scorer=scorer,
        multi_animal=multi_animal,
        default_likelihood=default_likelihood,
        fill_missing_frames=fill_missing_frames,
        total_frames=total_frames,
    )
    return _write_pandas_fixed_hdf5(df, output_path, key="df_with_missing")


def write_dlc_training_project(
    dataset: PoseDataset,
    output_dir: str | Path,
    *,
    scorer: Optional[str] = None,
    video_name: str = "video",
    copy_images: bool = True,
    write_config_yaml: bool = True,
    write_h5: bool = True,
    multi_animal: Optional[bool] = None,
) -> Dict[str, Any]:
    """Export a ``PoseDataset`` to a DeepLabCut / Lightning Pose training project.

    Writes:
    - ``<output_dir>/labeled-data/<video_name>/CollectedData_<scorer>.csv``
    - Sidecar images under ``<output_dir>/labeled-data/<video_name>/`` when source images exist
    - ``<output_dir>/config.yaml`` with bodyparts, individuals, and skeleton edges
    """
    pd = _require_pandas()
    out_root = Path(output_dir).expanduser().resolve()
    keypoints = dataset.resolved_keypoints()
    if not keypoints:
        raise ValueError(
            "Cannot export DeepLabCut project: dataset contains no keypoints."
        )

    scorer_name = _sanitize_output_stem(
        scorer or dataset.scorer or "annolid", fallback="annolid"
    )
    use_multi = (
        bool(multi_animal) if multi_animal is not None else dataset.is_multi_animal()
    )
    instances, slot_map = dataset.resolve_instance_slots()
    if not instances:
        instances = ["individual1"]

    video_folder_name = _sanitize_output_stem(video_name or "video", fallback="video")
    labeled_root = (out_root / "labeled-data").resolve()
    labeled_dir = (labeled_root / video_folder_name).resolve()
    if not labeled_dir.is_relative_to(labeled_root):
        raise ValueError(
            f"Refusing to write DLC training data outside output directory: {labeled_dir}"
        )
    labeled_dir.mkdir(parents=True, exist_ok=True)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    flat_cols: List[Tuple[str, str, str]] = []

    if use_multi:
        row_scorer = ["scorer", "", ""]
        row_ind = ["individuals", "", ""]
        row_bp = ["bodyparts", "", ""]
        row_coords = ["coords", "", ""]
        for ind in instances:
            for bp in keypoints:
                for coord in ("x", "y"):
                    row_scorer.append(scorer_name)
                    row_ind.append(ind)
                    row_bp.append(bp)
                    row_coords.append(coord)
        writer.writerow(row_scorer)
        writer.writerow(row_ind)
        writer.writerow(row_bp)
        writer.writerow(row_coords)
    else:
        flat_cols = _build_single_animal_flat_columns(instances, keypoints)
        row_scorer = ["scorer", "", ""]
        row_bp = ["bodyparts", "", ""]
        row_coords = ["coords", "", ""]
        for _ind, _bp, col_bp in flat_cols:
            for coord in ("x", "y"):
                row_scorer.append(scorer_name)
                row_bp.append(col_bp)
                row_coords.append(coord)
        writer.writerow(row_scorer)
        writer.writerow(row_bp)
        writer.writerow(row_coords)

    copied_images = 0
    rows_written = 0
    sorted_frames = sorted(dataset.frames, key=lambda f: (f.video_index, f.frame_index))
    used_vids = sorted({int(f.video_index) for f in sorted_frames})
    multi_video = len(used_vids) > 1
    video_prefixes: Dict[int, str] = {}
    if multi_video:
        raw_vnames: Dict[int, str] = {}
        for frame in sorted_frames:
            vid = int(frame.video_index)
            if vid not in raw_vnames:
                raw_vnames[vid] = _sanitize_output_stem(
                    frame.video_name, fallback=f"video{vid}"
                )
        vname_counts: Dict[str, int] = {}
        for vid in used_vids:
            vn = raw_vnames.get(vid, f"video{vid}")
            vname_counts[vn] = vname_counts.get(vn, 0) + 1
        for vid in used_vids:
            vn = raw_vnames.get(vid, f"video{vid}")
            video_prefixes[vid] = f"{vn}_{vid}" if vname_counts.get(vn, 0) > 1 else vn

    frame_img_names: List[str] = []
    used_img_names: set[str] = set()
    for frame in sorted_frames:
        raw_img = str(frame.image_path or "").strip().replace("\\", "/")
        if raw_img:
            raw_path = Path(raw_img)
            safe_stem = _sanitize_output_stem(
                raw_path.stem, fallback=f"img{int(frame.frame_index):06d}"
            )
            ext = (
                raw_path.suffix
                if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", raw_path.suffix or "")
                else ".png"
            )
            base_name = f"{safe_stem}{ext}"
        else:
            base_name = f"img{int(frame.frame_index):06d}.png"
        if multi_video:
            vprefix = video_prefixes.get(
                int(frame.video_index), f"video{int(frame.video_index)}"
            )
            if not base_name.startswith(f"{vprefix}_"):
                base_name = f"{vprefix}_{base_name}"
        candidate_name = base_name
        if candidate_name in used_img_names:
            cpath = Path(base_name)
            candidate_name = f"{cpath.stem}__v{int(frame.video_index)}_f{int(frame.frame_index)}{cpath.suffix}"
            suffix_n = 2
            while candidate_name in used_img_names:
                candidate_name = f"{cpath.stem}__v{int(frame.video_index)}_f{int(frame.frame_index)}_{suffix_n}{cpath.suffix}"
                suffix_n += 1
        used_img_names.add(candidate_name)
        frame_img_names.append(candidate_name)

    single_inst_mode = len(instances) == 1
    for frame, img_name in zip(sorted_frames, frame_img_names):
        if copy_images and frame.source_image_path:
            src_img = Path(frame.source_image_path)
            if src_img.is_file():
                dst_img = (labeled_dir / img_name).resolve()
                if not dst_img.is_relative_to(labeled_dir):
                    raise ValueError(
                        f"Refusing to write DLC image outside labeled directory: {dst_img}"
                    )
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)
                    copied_images += 1

        row: List[Any] = ["labeled-data", video_folder_name, img_name]
        by_inst: Dict[str, PoseInstance] = {}
        for inst in frame.instances:
            name = (
                slot_map.get(id(inst))
                or str(inst.instance_name or "").strip()
                or instances[0]
            )
            if name not in by_inst:
                by_inst[name] = inst

        if use_multi:
            for ind in instances:
                inst_obj = by_inst.get(ind)
                for bp in keypoints:
                    pt = inst_obj.keypoints.get(bp) if inst_obj is not None else None
                    if pt is not None and pt.is_valid:
                        row.extend([f"{float(pt.x):.4f}", f"{float(pt.y):.4f}"])
                    else:
                        row.extend(["", ""])
        else:
            for ind, bp, _col_bp in flat_cols:
                inst_obj = by_inst.get(ind)
                if inst_obj is None and single_inst_mode and frame.instances:
                    inst_obj = frame.instances[0]
                pt = inst_obj.keypoints.get(bp) if inst_obj is not None else None
                if pt is not None and pt.is_valid:
                    row.extend([f"{float(pt.x):.4f}", f"{float(pt.y):.4f}"])
                else:
                    row.extend(["", ""])
        writer.writerow(row)
        rows_written += 1

    csv_out = (labeled_dir / f"CollectedData_{scorer_name}.csv").resolve()
    if not csv_out.is_relative_to(labeled_dir):
        raise ValueError(
            f"Refusing to write DLC CSV outside labeled directory: {csv_out}"
        )
    atomic_write_text(csv_out, buf.getvalue(), encoding="utf-8")

    h5_out: Optional[Path] = None
    if write_h5:
        try:
            train_tuples: List[Tuple[str, ...]] = []
            if use_multi:
                for ind in instances:
                    for bp in keypoints:
                        for coord in ("x", "y"):
                            train_tuples.append((scorer_name, ind, bp, coord))
                train_cols = pd.MultiIndex.from_tuples(
                    train_tuples,
                    names=["scorer", "individuals", "bodyparts", "coords"],
                )
            else:
                for _ind, _bp, col_bp in flat_cols:
                    for coord in ("x", "y"):
                        train_tuples.append((scorer_name, col_bp, coord))
                train_cols = pd.MultiIndex.from_tuples(
                    train_tuples,
                    names=["scorer", "bodyparts", "coords"],
                )

            row_index_tuples: List[Tuple[str, str, str]] = []
            train_mat = np.full(
                (len(sorted_frames), len(train_tuples)), np.nan, dtype=np.float64
            )
            for r_i, (frame, img_name) in enumerate(
                zip(sorted_frames, frame_img_names)
            ):
                row_index_tuples.append(("labeled-data", video_folder_name, img_name))
                by_inst_h5: Dict[str, PoseInstance] = {}
                for inst in frame.instances:
                    nm = (
                        slot_map.get(id(inst))
                        or str(inst.instance_name or "").strip()
                        or instances[0]
                    )
                    if nm not in by_inst_h5:
                        by_inst_h5[nm] = inst
                c_i = 0
                if use_multi:
                    for ind in instances:
                        inst_obj = by_inst_h5.get(ind)
                        for bp in keypoints:
                            pt = (
                                inst_obj.keypoints.get(bp)
                                if inst_obj is not None
                                else None
                            )
                            if pt is not None and pt.is_valid:
                                train_mat[r_i, c_i] = float(pt.x)
                                train_mat[r_i, c_i + 1] = float(pt.y)
                            c_i += 2
                else:
                    for ind, bp, _col_bp in flat_cols:
                        inst_obj = by_inst_h5.get(ind)
                        if inst_obj is None and single_inst_mode and frame.instances:
                            inst_obj = frame.instances[0]
                        pt = (
                            inst_obj.keypoints.get(bp) if inst_obj is not None else None
                        )
                        if pt is not None and pt.is_valid:
                            train_mat[r_i, c_i] = float(pt.x)
                            train_mat[r_i, c_i + 1] = float(pt.y)
                        c_i += 2

            train_df = pd.DataFrame(
                train_mat,
                index=pd.MultiIndex.from_tuples(row_index_tuples),
                columns=train_cols,
            )
            h5_target = (labeled_dir / f"CollectedData_{scorer_name}.h5").resolve()
            if not h5_target.is_relative_to(labeled_dir):
                raise ValueError(
                    f"Refusing to write DLC H5 outside labeled directory: {h5_target}"
                )
            h5_out = _write_pandas_fixed_hdf5(
                train_df,
                h5_target,
                key="df_with_missing",
            )
        except ImportError:
            h5_out = None

    config_out: Optional[Path] = None
    if write_config_yaml:
        schema = dataset.to_pose_schema(preset="auto")
        if use_multi or len(instances) <= 1:
            config_skeleton = [[a, b] for a, b in schema.edges]
        else:
            col_lookup = {(ind, bp): col_bp for ind, bp, col_bp in flat_cols}
            config_skeleton = [
                [col_lookup[(ind, a)], col_lookup[(ind, b)]]
                for ind in instances
                for a, b in schema.edges
                if (ind, a) in col_lookup and (ind, b) in col_lookup
            ]
        config_payload: Dict[str, Any] = {
            "Task": out_root.name,
            "scorer": scorer_name,
            "multianimalproject": bool(use_multi),
            "project_path": str(out_root),
            "TrainingFraction": [0.95],
            "iteration": 0,
            "default_net_type": "dlcrnet_ms5" if use_multi else "resnet_50",
            "default_augmenter": "multi-animal-imgaug" if use_multi else "default",
            "snapshotindex": -1,
            "batch_size": 8,
            "cropping": False,
            "numframes2pick": max(20, rows_written),
            "skeleton": config_skeleton,
            "skeleton_color": "black",
            "pcutoff": 0.6,
            "dotsize": 8,
            "alphavalue": 0.7,
            "colormap": "rainbow",
        }
        if use_multi:
            config_payload["individuals"] = list(instances)
            config_payload["multianimalbodyparts"] = list(keypoints)
            config_payload["uniquebodyparts"] = []
            config_payload["bodyparts"] = "MULTI!"
        else:
            config_payload["bodyparts"] = [col_bp for _ind, _bp, col_bp in flat_cols]
        config_out = out_root / "config.yaml"
        atomic_write_text(
            config_out,
            yaml.safe_dump(config_payload, sort_keys=False),
            encoding="utf-8",
        )

    return {
        "output_dir": str(out_root),
        "collected_data_csv": str(csv_out),
        "collected_data_h5": str(h5_out) if h5_out else None,
        "config_yaml": str(config_out) if config_out else None,
        "frames_exported": rows_written,
        "images_copied": copied_images,
        "multi_animal": bool(use_multi),
        "keypoints": list(keypoints),
        "instances": list(instances),
    }


def _extract_training_row_image_parts(row_index: Any) -> Tuple[str, Optional[int]]:
    """Extract normalized relative image path and optional parsed frame index."""
    if isinstance(row_index, tuple):
        parts = [str(p).strip() for p in row_index if str(p).strip()]
        rel = "/".join(parts)
    else:
        rel = str(row_index or "").strip().replace("\\", "/")
    fname = Path(rel).name if rel else ""
    m = re.search(r"(\d+)(?=\.[^.]+$)", fname)
    frame_idx = int(m.group(1)) if m else None
    return rel, frame_idx


def read_dlc_training_project(
    source_path: str | Path,
    *,
    config_path: Optional[str | Path] = None,
    default_instance: str = "mouse",
    recursive: bool = True,
) -> PoseDataset:
    """Read DeepLabCut ``CollectedData_*.{csv,h5}`` training labels into a ``PoseDataset``."""
    pd = _require_pandas()
    root = Path(source_path).expanduser().resolve()
    table_files: List[Path] = []
    if root.is_file():
        table_files = [root]
    else:
        labeled_dir = (
            root / "labeled-data" if (root / "labeled-data").is_dir() else root
        )
        iterator = labeled_dir.rglob("*") if recursive else labeled_dir.glob("*")
        by_dir_stem: Dict[Tuple[Path, str], Path] = {}
        for p in sorted(iterator):
            if not p.is_file():
                continue
            low = p.name.lower()
            if not low.startswith("collecteddata_"):
                continue
            if p.suffix.lower() not in (".csv", ".h5", ".hdf", ".hdf5"):
                continue
            key = (p.parent, p.stem.lower())
            # Prefer CSV over H5 when both exist for the same stem to avoid duplicate frames.
            if key not in by_dir_stem or p.suffix.lower() == ".csv":
                by_dir_stem[key] = p
        table_files = sorted(by_dir_stem.values())

    if not table_files:
        raise FileNotFoundError(
            f"No DeepLabCut CollectedData_*.csv or .h5 files found under {root}."
        )

    cfg = (
        read_dlc_project_config(config_path)
        if config_path
        else discover_dlc_config_near(root)
    )
    if cfg is None and table_files:
        cfg = discover_dlc_config_near(table_files[0])

    frames: List[PoseFrame] = []
    all_keypoints: List[str] = list(cfg.bodyparts) if cfg and cfg.bodyparts else []
    all_instances: List[str] = []
    any_multi = False
    scorer_name: Optional[str] = cfg.scorer if cfg else None
    warnings: List[str] = []

    for vid_idx, table_path in enumerate(table_files):
        table = parse_dlc_table(table_path, for_training=True)
        if table.multi_animal:
            any_multi = True
        if not scorer_name and table.scorer:
            scorer_name = table.scorer
        all_keypoints = dedup_preserve_order(all_keypoints + list(table.bodyparts))

        if table.multi_animal:
            instance_order = list(table.individuals)
        else:
            inst_default = str(default_instance or "mouse").strip() or "mouse"
            instance_order = [inst_default]
        all_instances = dedup_preserve_order(all_instances + instance_order)

        col_lookup: Dict[Tuple[str, str], Dict[str, Tuple[Any, ...]]] = {}
        for col in table.keypoint_columns:
            coord = str(col[-1]).strip().lower()
            if table.multi_animal:
                ind = str(col[1]).strip()
                bp = str(col[2]).strip()
            else:
                ind = instance_order[0]
                bp = str(col[1]).strip()
            col_lookup.setdefault((ind, bp), {})[coord] = col

        df = table.df
        col_arrays: Dict[Tuple[Any, ...], np.ndarray] = {}
        for col in table.keypoint_columns:
            series = df[col]
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
            col_arrays[col] = pd.to_numeric(series, errors="coerce").to_numpy(
                dtype=np.float64, copy=False
            )

        video_folder_name = table_path.parent.name
        table_dir_resolved = table_path.parent.resolve()
        allowed_img_root = root.resolve() if root.is_dir() else table_dir_resolved
        for row_idx in range(len(df)):
            if table.path_columns:
                raw_row_key: Any = (
                    tuple(df[col].iloc[row_idx] for col in table.path_columns)
                    if len(table.path_columns) > 1
                    else df[table.path_columns[0]].iloc[row_idx]
                )
            else:
                raw_row_key = df.index[row_idx]
            rel_img, parsed_idx = _extract_training_row_image_parts(raw_row_key)
            rel_img_norm = rel_img.replace("\\", "/")
            frame_idx = parsed_idx if parsed_idx is not None else row_idx
            img_name = (
                Path(rel_img_norm).name if rel_img_norm else f"img{frame_idx:06d}.png"
            )
            candidate_img: Optional[Path] = None
            if img_name and img_name not in {".", ".."}:
                local_cand = (table_dir_resolved / img_name).resolve()
                if (
                    local_cand.is_relative_to(table_dir_resolved)
                    and local_cand.is_file()
                ):
                    candidate_img = local_cand
            if candidate_img is None and rel_img_norm:
                rel_path = Path(rel_img_norm)
                is_unsafe_rel = (
                    rel_path.is_absolute()
                    or rel_img_norm.startswith("/")
                    or (len(rel_img_norm) >= 2 and rel_img_norm[1] == ":")
                    or ".." in rel_path.parts
                )
                if not is_unsafe_rel:
                    alt_candidates: List[Path] = [allowed_img_root / rel_path]
                    if (
                        root.is_dir()
                        and rel_path.parts
                        and rel_path.parts[0] == root.name
                        and len(rel_path.parts) > 1
                    ):
                        alt_candidates.append(
                            allowed_img_root / Path(*rel_path.parts[1:])
                        )
                    for alt in alt_candidates:
                        alt_resolved = alt.resolve()
                        if (
                            alt_resolved.is_relative_to(allowed_img_root)
                            and alt_resolved.is_file()
                        ):
                            candidate_img = alt_resolved
                            break
                else:
                    warnings.append(
                        f"Skipped unsafe DLC training image path outside project root: {rel_img!r}"
                    )

            img_w: Optional[int] = None
            img_h: Optional[int] = None
            src_img_str: Optional[str] = None
            if candidate_img is not None and candidate_img.is_file():
                src_img_str = str(candidate_img)
                try:
                    from PIL import Image

                    with Image.open(candidate_img) as im:
                        img_w, img_h = int(im.width), int(im.height)
                except (ImportError, OSError, ValueError, TypeError):
                    logger.debug(
                        "Failed reading DLC training image dimensions for %s",
                        candidate_img,
                        exc_info=True,
                    )

            frame_instances: List[PoseInstance] = []
            for track_idx, ind in enumerate(instance_order):
                kps: Dict[str, PosePoint] = {}
                for bp in table.bodyparts:
                    coord_cols = col_lookup.get((ind, bp))
                    if not coord_cols or "x" not in coord_cols or "y" not in coord_cols:
                        continue
                    x_val = float(col_arrays[coord_cols["x"]][row_idx])
                    y_val = float(col_arrays[coord_cols["y"]][row_idx])
                    if not (math.isfinite(x_val) and math.isfinite(y_val)):
                        continue
                    kps[bp] = PosePoint(
                        x=x_val,
                        y=y_val,
                        score=None,
                        visibility=int(KeypointVisibility.VISIBLE),
                    )
                if kps:
                    frame_instances.append(
                        PoseInstance(
                            instance_name=ind,
                            keypoints=kps,
                            track_id=track_idx if table.multi_animal else None,
                            score=None,
                            is_predicted=False,
                        )
                    )
            frames.append(
                PoseFrame(
                    frame_index=int(frame_idx),
                    instances=frame_instances,
                    image_path=img_name,
                    source_image_path=src_img_str,
                    image_width=img_w,
                    image_height=img_h,
                    video_index=vid_idx,
                    video_name=video_folder_name,
                )
            )

    edges = list(cfg.skeleton) if cfg and cfg.skeleton else []
    return PoseDataset(
        frames=frames,
        keypoints=all_keypoints,
        edges=edges,
        instances=all_instances,
        scorer=scorer_name,
        multi_animal=any_multi,
        source_format="deeplabcut_training",
        metadata={
            "source_root": str(root),
            "table_files": [str(p) for p in table_files],
            "config_path": str(cfg.config_path) if cfg and cfg.config_path else None,
        },
        warnings=warnings,
    )
