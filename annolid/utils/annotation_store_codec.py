"""Pure codec, frame-parsing, byte-needle matching, and LabelMe stub helpers for AnnotationStore.

Kept strictly free of optional ML/scientific/GUI dependencies so lean
``annolid[gui]`` installs import this module cleanly.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from annolid.utils.logger import logger


class AnnotationStoreError(Exception):
    """Raised when annotation store operations fail."""


STORE_SUFFIX = "_annotations.ndjson"
STUB_VERSION = 1

_FRAME_PATTERN = re.compile(r'"frame"\s*:\s*(-?\d+)')
_FRAME_FIRST_PATTERN = re.compile(r'^\s*\{\s*"frame"\s*:\s*(-?\d+)(?=\s*[,}])')
_FRAME_LAST_PATTERN = re.compile(r',\s*"frame"\s*:\s*(-?\d+)\s*\}\s*$')
_FRAME_FIRST_BYTES_PATTERN = re.compile(rb'^\s*\{\s*"frame"\s*:\s*(-?\d+)(?=\s*[,}])')
_FRAME_LAST_BYTES_PATTERN = re.compile(rb',\s*"frame"\s*:\s*(-?\d+)\s*\}\s*$')

_ORIGINAL_JSON_LOAD = getattr(json, "_annolid_original_json_load", None) or json.load


def _raw_str_ends_with_brace(raw_line: str) -> bool:
    idx = len(raw_line) - 1
    while idx >= 0 and raw_line[idx] in " \t\r\n":
        idx -= 1
    return idx >= 0 and raw_line[idx] == "}"


def _raw_str_starts_with_brace(raw_line: str) -> bool:
    idx = 0
    length = len(raw_line)
    while idx < length and raw_line[idx] in " \t\r\n":
        idx += 1
    return idx < length and raw_line[idx] == "{"


def _raw_bytes_ends_with_brace(raw_line: bytes) -> bool:
    idx = len(raw_line) - 1
    while idx >= 0 and raw_line[idx] in (32, 9, 13, 10):
        idx -= 1
    return idx >= 0 and raw_line[idx] == 125


def _raw_bytes_starts_with_brace(raw_line: bytes) -> bool:
    idx = 0
    length = len(raw_line)
    while idx < length and raw_line[idx] in (32, 9, 13, 10):
        idx += 1
    return idx < length and raw_line[idx] == 123


def derive_store_path(
    frame_path: Path,
    store_name: Optional[str] = None,
    *,
    store_suffix: str = STORE_SUFFIX,
) -> Path:
    """Resolve and validate the NDJSON store path for a frame JSON/image path."""
    directory = frame_path.parent
    if store_name:
        raw_name = str(store_name).strip()
        cand_rel = Path(raw_name)
        if (
            not raw_name
            or cand_rel.is_absolute()
            or "/" in raw_name
            or "\\" in raw_name
            or cand_rel.name != raw_name
            or raw_name in {".", ".."}
        ):
            raise AnnotationStoreError(
                f"Unsafe annotation_store name {store_name!r}; expected a plain filename inside {directory}."
            )
        resolved_dir = directory.resolve()
        target = (directory / raw_name).resolve()
        if target.parent != resolved_dir:
            raise AnnotationStoreError(
                f"Annotation store path {target} escapes frame directory {resolved_dir}."
            )
        return directory / raw_name
    return directory / f"{directory.name}{store_suffix}"


def frame_number_from_path(frame_path: Union[str, Path]) -> Optional[int]:
    """Extract the trailing integer frame index from a frame filename stem."""
    frame_path = Path(frame_path)
    parts = frame_path.stem.split("_")
    if not parts:
        return None
    candidate = parts[-1]
    if candidate.isascii() and candidate.isdigit():
        return int(candidate)
    return None


def discover_manual_seed_frames(folder: Path) -> Set[int]:
    """Return frame indices that have sibling manual 9-digit ``.png`` + ``.json`` seeds."""
    seeds: Set[int] = set()
    if not folder.exists() or not folder.is_dir():
        return seeds

    stem_prefix = f"{folder.name}_".lower()
    for png_path in folder.glob("*.png"):
        stem = png_path.stem.lower()
        if not stem.startswith(stem_prefix):
            continue
        suffix = stem[len(stem_prefix) :]
        if len(suffix) != 9 or not (suffix.isascii() and suffix.isdigit()):
            continue
        if png_path.with_suffix(".json").exists():
            seeds.add(int(suffix))
    return seeds


def legacy_frame_for_index(
    record_index: int,
    manual_seeds: Optional[Union[Set[int], Sequence[int]]] = None,
    *,
    manual_seeds_fn: Optional[Callable[[], Set[int]]] = None,
    sorted_non_negative_seeds: Optional[Sequence[int]] = None,
) -> Optional[int]:
    """Map legacy frameless row index ``N`` onto the Nth non-manual frame in O(log S)."""
    if isinstance(record_index, bool):
        return None
    try:
        target_index = int(record_index)
    except (TypeError, ValueError):
        return None
    if target_index < 0:
        return None

    if sorted_non_negative_seeds is not None:
        sorted_seeds: Sequence[int] = sorted_non_negative_seeds
    else:
        seeds = (
            manual_seeds
            if manual_seeds is not None
            else (manual_seeds_fn() if manual_seeds_fn is not None else set())
        )
        if not seeds:
            return target_index
        sorted_seeds = sorted(int(s) for s in seeds if int(s) >= 0)

    if not sorted_seeds:
        return target_index

    # Find smallest k in [0, len(sorted_seeds)] with sorted_seeds[k] - k > target_index.
    lo = 0
    hi = len(sorted_seeds)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_seeds[mid] - mid <= target_index:
            lo = mid + 1
        else:
            hi = mid
    return target_index + lo


def explicit_frame_for_record(record: Any) -> Optional[int]:
    """Extract an explicit integer ``frame`` field from a decoded record dict."""
    if not isinstance(record, dict):
        return None
    frame_value = record.get("frame")
    if isinstance(frame_value, bool):
        return None
    if isinstance(frame_value, float):
        if not math.isfinite(frame_value) or not frame_value.is_integer():
            return None
        return int(frame_value)
    try:
        return int(frame_value)
    except (TypeError, ValueError):
        return None


def frame_key_for_record(
    record: Dict[str, Any],
    fallback_index: Optional[int] = None,
    *,
    legacy_frame_fn: Optional[Callable[[int], Optional[int]]] = None,
) -> Optional[int]:
    """Resolve the frame index from explicit metadata, ``imagePath``, or legacy index."""
    explicit_frame = explicit_frame_for_record(record)
    if explicit_frame is not None:
        return explicit_frame

    image_path = record.get("imagePath")
    if image_path:
        inferred = frame_number_from_path(image_path)
        if inferred is not None:
            return inferred

    if fallback_index is None:
        return None
    if legacy_frame_fn is not None:
        return legacy_frame_fn(fallback_index)
    return legacy_frame_for_index(fallback_index)


def frame_number_from_raw_line(raw_line: str) -> Optional[int]:
    """Fast-extract top-level ``frame`` from a text NDJSON line, avoiding JSON parse when possible."""
    head = raw_line[:128]
    match = _FRAME_FIRST_PATTERN.search(head)
    if match is not None and _raw_str_ends_with_brace(raw_line):
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            return None
    tail = raw_line[-128:] if len(raw_line) > 128 else raw_line
    match = _FRAME_LAST_PATTERN.search(tail)
    if match is not None and _raw_str_starts_with_brace(raw_line):
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            return None

    if '"frame"' not in raw_line:
        return None
    try:
        payload = json.loads(raw_line)
    except json.JSONDecodeError:
        return None
    return explicit_frame_for_record(payload)


def frame_number_from_raw_bytes(raw_line: bytes) -> Optional[int]:
    """Fast-extract top-level ``frame`` from a binary NDJSON line, avoiding JSON parse when possible."""
    head = raw_line[:128]
    match = _FRAME_FIRST_BYTES_PATTERN.search(head)
    if match is not None and _raw_bytes_ends_with_brace(raw_line):
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            return None
    tail = raw_line[-128:] if len(raw_line) > 128 else raw_line
    match = _FRAME_LAST_BYTES_PATTERN.search(tail)
    if match is not None and _raw_bytes_starts_with_brace(raw_line):
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            return None

    if b'"frame"' not in raw_line:
        return None
    try:
        payload = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return explicit_frame_for_record(payload)


def is_legacy_frameless_raw_bytes(raw_line: bytes) -> bool:
    """Return True if a raw binary NDJSON line is a valid JSON object lacking ``frame``."""
    stripped = raw_line.strip()
    if not stripped.startswith(b"{") or b'"frame"' in stripped:
        return False
    try:
        parsed = json.loads(stripped.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(parsed, dict) and explicit_frame_for_record(parsed) is None


def serialize_record_line(record: Mapping[str, Any]) -> str:
    """Serialize a record dictionary as a compact single-line JSON string."""
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def encode_frame_record(
    record: Dict[str, Any],
) -> Tuple[Any, Optional[int], Dict[str, Any], bytes]:
    """Validate and encode a single record with ``frame`` positioned first for fast scanning."""
    frame = record.get("frame")
    if frame is None or isinstance(frame, bool):
        raise AnnotationStoreError("Record must include a non-boolean 'frame' key.")
    try:
        frame_key: Any = int(frame)
        offset_frame_key: Optional[int] = int(frame_key)
    except (TypeError, ValueError):
        frame_key = frame
        offset_frame_key = None
    serializable_record: Dict[str, Any] = {"frame": record["frame"]}
    for k, v in record.items():
        if k != "frame":
            serializable_record[k] = v
    raw_line = serialize_record_line(serializable_record).encode("utf-8") + b"\n"
    return (frame_key, offset_frame_key, serializable_record, raw_line)


def encode_frame_records(
    records: Iterable[Dict[str, Any]],
) -> list[Tuple[Any, Optional[int], Dict[str, Any], bytes]]:
    """Encode an iterable of frame records into ``(frame_key, offset_key, record, raw_bytes)`` tuples."""
    return [encode_frame_record(record) for record in records]


def normalize_put_record(frame: int, record: Dict[str, Any]) -> Dict[str, Any]:
    """Return a shallow copy of ``record`` with a validated integer ``frame`` key placed first."""
    if isinstance(frame, bool):
        raise AnnotationStoreError(f"Invalid frame number: {frame!r}")
    try:
        frame_key = int(frame)
    except (TypeError, ValueError) as exc:
        raise AnnotationStoreError(f"Invalid frame number: {frame!r}") from exc
    payload: Dict[str, Any] = {"frame": frame_key}
    for k, v in record.items():
        if k != "frame":
            payload[k] = v
    return payload


def normalize_put_records(
    records: Mapping[int, Dict[str, Any]],
) -> list[Dict[str, Any]]:
    """Normalize a ``{frame: record}`` mapping for bulk ``put_frames`` appends."""
    return [normalize_put_record(frame, record) for frame, record in records.items()]


def normalize_update_records(
    updates: Mapping[int, Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    """Validate and normalize a ``{frame: record}`` mapping for ``update_frames``."""
    normalized: Dict[int, Dict[str, Any]] = {}
    for frame, record in updates.items():
        if frame is None or isinstance(frame, bool):
            raise AnnotationStoreError(
                "A non-boolean integer frame is required to update a record."
            )
        try:
            frame_key = int(frame)
        except (TypeError, ValueError) as exc:
            raise AnnotationStoreError(f"Invalid frame number: {frame!r}") from exc
        replacement: Dict[str, Any] = {"frame": frame_key}
        for k, v in record.items():
            if k != "frame":
                replacement[k] = v
        normalized[frame_key] = replacement
    return normalized


def normalize_protected_frames(
    protected_frames: Optional[Iterable[int]],
) -> Set[int]:
    """Normalize an optional iterable of protected frame indices into a ``set[int]``."""
    protected: Set[int] = set()
    if protected_frames is None:
        return protected
    for frame in protected_frames:
        if frame is None:
            continue
        try:
            protected.add(int(frame))
        except (TypeError, ValueError):
            logger.warning(
                "Ignoring non-integer protected frame entry %r during store pruning.",
                frame,
            )
    return protected


def raw_lines_need_frame_migration(raw_lines: Iterable[str]) -> bool:
    """Return True if any valid JSON object line lacks an explicit ``frame`` field."""
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if explicit_frame_for_record(record) is None:
            return True
    return False


def binary_stream_needs_frame_migration(fh: Any) -> bool:
    """Return True if any binary NDJSON line in ``fh`` lacks an explicit ``frame`` field."""
    for raw_line in fh:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if frame_number_from_raw_bytes(raw_line) is not None:
            continue
        try:
            record = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if explicit_frame_for_record(record) is None:
            return True
    return False


def scan_latest_frame_offsets(
    fh: Any,
    *,
    needles: Optional[Tuple[bytes, ...]] = None,
) -> Tuple[Dict[int, int], Dict[int, int], int, bool]:
    """Scan a binary NDJSON stream for latest byte offsets per frame (and optional needle hits)."""
    latest_offsets: Dict[int, int] = {}
    matched_latest_offsets: Dict[int, int] = {}
    total_lines = 0
    has_legacy_frameless = False
    while True:
        line_offset = int(fh.tell())
        raw_line = fh.readline()
        if raw_line == b"":
            break
        line_frame = frame_number_from_raw_bytes(raw_line)
        if line_frame is None:
            if not has_legacy_frameless and is_legacy_frameless_raw_bytes(raw_line):
                has_legacy_frameless = True
            continue
        total_lines += 1
        latest_offsets[line_frame] = line_offset
        if needles is not None:
            if raw_bytes_contain_any_needle(raw_line, needles):
                matched_latest_offsets[line_frame] = line_offset
            else:
                matched_latest_offsets.pop(line_frame, None)
    return latest_offsets, matched_latest_offsets, total_lines, has_legacy_frameless


def scan_compaction_index(fh: Any) -> Tuple[Dict[int, int], Dict[int, int], int]:
    """Scan a binary NDJSON stream to locate the latest line index and offset for every frame."""
    last_line_by_frame: Dict[int, int] = {}
    last_offset_by_frame: Dict[int, int] = {}
    total_valid_lines = 0
    line_idx = 0
    while True:
        offset = int(fh.tell())
        raw_line = fh.readline()
        if raw_line == b"":
            break
        if raw_line.strip():
            frame_num = frame_number_from_raw_bytes(raw_line)
            if frame_num is not None:
                total_valid_lines += 1
                last_line_by_frame[frame_num] = line_idx
                last_offset_by_frame[frame_num] = offset
        line_idx += 1
    return last_line_by_frame, last_offset_by_frame, total_valid_lines


def scan_update_line_indices(
    fh: Any,
    target_frames: Mapping[int, Any],
    *,
    store_path: Path,
) -> Dict[int, int]:
    """Locate the latest line index for every frame in ``target_frames``."""
    last_line_for_update: Dict[int, int] = {}
    for line_idx, raw_line in enumerate(fh):
        if not raw_line.strip():
            continue
        payload_frame = frame_number_from_raw_bytes(raw_line)
        if payload_frame is None:
            try:
                parsed = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            payload_frame = explicit_frame_for_record(parsed)
            if payload_frame is None:
                raise AnnotationStoreError(
                    f"Frame metadata missing while updating {store_path}."
                )
        if payload_frame in target_frames:
            last_line_for_update[payload_frame] = line_idx
    return last_line_for_update


def parse_ndjson_records_stream(
    fh: Any,
    *,
    store_path: Path,
) -> Dict[int, Dict[str, Any]]:
    """Parse all valid NDJSON records from a text stream into ``{frame: latest_record}``."""
    records: Dict[int, Dict[str, Any]] = {}
    for line in fh:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            logger.warning(
                "Skipping invalid annotation store line in %s",
                store_path,
            )
            continue
        frame = explicit_frame_for_record(data)
        if frame is None:
            logger.warning(
                "Skipping annotation store row without explicit frame in %s",
                store_path,
            )
            continue
        records[int(frame)] = data
    return records


def read_matched_offsets_from_stream(
    fh: Any,
    matched_latest_offsets: Mapping[int, int],
    *,
    record_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Read and decode matched NDJSON records from a binary stream in sorted offset order."""
    results: Dict[int, Dict[str, Any]] = {}
    if not matched_latest_offsets:
        return results
    seeks = sorted(
        ((offset, frame) for frame, offset in matched_latest_offsets.items()),
        key=lambda item: item[0],
    )
    for offset, frame in seeks:
        fh.seek(offset)
        raw_line = fh.readline()
        data = decode_ndjson_frame_record(raw_line, int(frame))
        if data is None:
            continue
        if record_predicate is not None and not record_predicate(data):
            continue
        results[int(frame)] = data
    return results


def merge_frame_numbers(
    base_frames: list[int],
    extra_frames: Set[int],
) -> list[int]:
    """Append unseen frame numbers from ``extra_frames`` onto ``base_frames``."""
    if not extra_frames:
        return base_frames
    seen = set(base_frames)
    base_frames.extend(f for f in extra_frames if f not in seen)
    return base_frames


def migrate_raw_lines_with_explicit_frames(
    raw_lines: Iterable[str],
    *,
    infer_frame_fn: Callable[[Dict[str, Any], int], Optional[int]],
    store_path: Path,
) -> Tuple[list[str], Dict[int, Dict[str, Any]], bool]:
    """Rewrite legacy NDJSON text lines so every valid dict row has explicit ``frame``."""
    rewritten_lines: list[str] = []
    cache_records: Dict[int, Dict[str, Any]] = {}
    needs_rewrite = False
    record_index = 0
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            rewritten_lines.append(raw_line)
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            rewritten_lines.append(raw_line)
            continue
        if not isinstance(record, dict):
            rewritten_lines.append(raw_line)
            continue

        explicit_frame = explicit_frame_for_record(record)
        if explicit_frame is None:
            inferred_frame = infer_frame_fn(record, record_index)
            if inferred_frame is None:
                raise AnnotationStoreError(
                    f"Legacy annotation store row {record_index} in {store_path} is missing frame metadata and cannot be inferred."
                )
            record = dict(record)
            record["frame"] = int(inferred_frame)
            cache_records[int(inferred_frame)] = dict(record)
            needs_rewrite = True
        else:
            cache_records[int(explicit_frame)] = dict(record)
        rewritten_lines.append(serialize_record_line(record))
        record_index += 1
    return rewritten_lines, cache_records, needs_rewrite


def iter_updated_ndjson_lines(
    raw_lines: Iterable[str],
    normalized_updates: Mapping[int, Dict[str, Any]],
    last_line_for_update: Mapping[int, int],
) -> Iterable[str]:
    """Stream updated NDJSON lines, replacing the latest row per updated frame and dropping older duplicates."""
    for line_idx, raw_line in enumerate(raw_lines):
        stripped = raw_line.strip()
        if not stripped:
            yield raw_line if raw_line.endswith("\n") else f"{raw_line}\n"
            continue
        payload_frame = frame_number_from_raw_line(raw_line)
        if payload_frame in normalized_updates:
            if last_line_for_update[payload_frame] == line_idx:
                yield serialize_record_line(normalized_updates[payload_frame]) + "\n"
            # Drop older superseded rows for updated frames.
            continue
        yield raw_line if raw_line.endswith("\n") else f"{raw_line}\n"


def iter_updated_ndjson_bytes(
    raw_lines: Iterable[bytes],
    normalized_updates: Mapping[int, Dict[str, Any]],
    last_line_for_update: Mapping[int, int],
) -> Iterable[bytes]:
    """Binary counterpart to ``iter_updated_ndjson_lines`` preserving untouched raw bytes."""
    for line_idx, raw_line in enumerate(raw_lines):
        if not raw_line.strip():
            yield raw_line if raw_line.endswith(b"\n") else raw_line + b"\n"
            continue
        payload_frame = frame_number_from_raw_bytes(raw_line)
        if payload_frame in normalized_updates:
            if last_line_for_update[payload_frame] == line_idx:
                yield (
                    serialize_record_line(normalized_updates[payload_frame]).encode(
                        "utf-8"
                    )
                    + b"\n"
                )
            continue
        yield raw_line if raw_line.endswith(b"\n") else raw_line + b"\n"


def decode_ndjson_frame_record(
    raw_line: bytes,
    expected_frame: int,
) -> Optional[Dict[str, Any]]:
    """Decode one UTF-8 NDJSON line and verify it is a dict matching ``expected_frame``."""
    try:
        data = json.loads(raw_line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if explicit_frame_for_record(data) != expected_frame:
        return None
    return data


def normalize_byte_needles(needles: Iterable[bytes]) -> Tuple[bytes, ...]:
    """Normalize an iterable of byte needles into a non-empty tuple of ``bytes``."""
    return tuple(bytes(n) for n in needles if n)


def raw_bytes_contain_any_needle(raw_line: bytes, needles: Tuple[bytes, ...]) -> bool:
    """Return True if ``raw_line`` contains any byte needle."""
    return any(needle in raw_line for needle in needles)


def record_matches_byte_needles(
    record: Dict[str, Any],
    needles: Tuple[bytes, ...],
    *,
    record_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> bool:
    """Evaluate predicate or compact-JSON byte-needle containment on an in-memory record."""
    if record_predicate is not None:
        return bool(record_predicate(record))
    try:
        encoded = serialize_record_line(record).encode("utf-8")
    except (TypeError, ValueError):
        return False
    return raw_bytes_contain_any_needle(encoded, needles)


def apply_buffered_needle_overlay(
    results: Dict[int, Dict[str, Any]],
    buffered: Mapping[Any, Any],
    needles: Tuple[bytes, ...],
    *,
    record_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Overlay active buffered writes onto needle-matched results, clearing superseded matches."""
    for frame_key, rec in buffered.items():
        if not isinstance(rec, dict):
            continue
        try:
            f_int = int(frame_key)
        except (TypeError, ValueError):
            continue
        if record_matches_byte_needles(rec, needles, record_predicate=record_predicate):
            results[f_int] = rec
        else:
            results.pop(f_int, None)
    return results


def filter_records_by_byte_needles(
    records: Mapping[Any, Any],
    needles: Tuple[bytes, ...],
    *,
    buffered: Optional[Mapping[Any, Any]] = None,
    record_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Filter an in-memory record mapping by byte needles/predicate and optional buffered overlay."""
    matched: Dict[int, Dict[str, Any]] = {}
    for frame_key, rec in records.items():
        if not isinstance(rec, dict):
            continue
        try:
            f_int = int(frame_key)
        except (TypeError, ValueError):
            continue
        if record_matches_byte_needles(rec, needles, record_predicate=record_predicate):
            matched[f_int] = rec
    if buffered:
        apply_buffered_needle_overlay(
            matched, buffered, needles, record_predicate=record_predicate
        )
    return matched


def build_labelme_stub_payload(
    store_name: str,
    frame: int,
    record: Mapping[str, Any],
    *,
    stub_version: int = STUB_VERSION,
) -> Dict[str, Any]:
    """Build the compact LabelMe JSON stub referencing an ``AnnotationStore`` frame."""
    stub: Dict[str, Any] = {
        "annotation_store": store_name,
        "frame": frame,
        "version": stub_version,
        "imagePath": record.get("imagePath"),
        "imageHeight": record.get("imageHeight"),
        "imageWidth": record.get("imageWidth"),
    }
    if record.get("caption") is not None:
        stub["caption"] = record["caption"]
    if record.get("flags"):
        stub["flags"] = record["flags"]
    return stub


_LABELME_STANDARD_RECORD_KEYS = frozenset(
    {
        "version",
        "flags",
        "shapes",
        "imagePath",
        "imageData",
        "imageHeight",
        "imageWidth",
        "caption",
        "otherData",
        "frame",
    }
)


def _record_to_labelme_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    import copy

    payload: Dict[str, Any] = {
        "version": record.get("version") or "annolid",
        "flags": copy.deepcopy(record.get("flags", {})),
        "shapes": copy.deepcopy(record.get("shapes", [])),
        "imagePath": record.get("imagePath"),
        "imageData": record.get("imageData"),
        "imageHeight": record.get("imageHeight"),
        "imageWidth": record.get("imageWidth"),
        "caption": record.get("caption"),
    }

    for key, value in record.items():
        if key not in _LABELME_STANDARD_RECORD_KEYS:
            payload[key] = copy.deepcopy(value)

    for key, value in (record.get("otherData") or {}).items():
        payload[key] = copy.deepcopy(value)

    return payload


def _load_from_store(path: Path) -> Dict[str, Any]:
    from annolid.utils.annotation_store import AnnotationStore

    frame = AnnotationStore.frame_number_from_path(path)
    if frame is None:
        raise AnnotationStoreError(f"Cannot infer frame number from path {path}")
    store = AnnotationStore.for_frame_path(path)
    record = store.get_frame_fast(frame)
    if record is None:
        raise AnnotationStoreError(
            f"Frame {frame} not present in store {store.store_path}"
        )
    return _record_to_labelme_payload(record)


def _resolve_stub(data: Dict[str, Any], source: Union[str, Path]) -> Dict[str, Any]:
    from annolid.utils.annotation_store import AnnotationStore

    annotation_store = data.get("annotation_store")
    if not annotation_store:
        return data

    frame = data.get("frame")
    if frame is None:
        raise AnnotationStoreError("Annotation stub missing frame identifier.")

    store = AnnotationStore.for_frame_path(source, annotation_store)
    record = store.get_frame_fast(frame)
    if record is None and not isinstance(frame, int):
        try:
            int(frame)
        except (TypeError, ValueError):
            record = store.get_frame(frame)
    if record is None:
        raise AnnotationStoreError(
            f"Frame {frame} not present in store {store.store_path}"
        )

    return _record_to_labelme_payload(record)


def load_labelme_json(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a labelme-style JSON file with annotation store support."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = _ORIGINAL_JSON_LOAD(fh)
    except FileNotFoundError:
        return _load_from_store(path)

    if not isinstance(data, dict) or "annotation_store" not in data:
        return data

    return _resolve_stub(data, path)


def _patched_json_load(fp, *args, **kwargs):
    result = _ORIGINAL_JSON_LOAD(fp, *args, **kwargs)
    if (
        not isinstance(result, dict)
        or "annotation_store" not in result
        or "shapes" in result
    ):
        return result
    if os.environ.get("ANNOLID_DISABLE_JSON_LOAD_SHIM", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return result

    source_name = getattr(fp, "name", None)
    if not source_name or not isinstance(source_name, (str, os.PathLike)):
        return result

    try:
        return _resolve_stub(result, Path(source_name))
    except AnnotationStoreError as exc:
        logger.warning(
            "Failed to resolve annotation store reference for %s: %s", source_name, exc
        )
        return result


def install_labelme_json_store_hook() -> bool:
    """Install the idempotent ``json.load`` shim for AnnotationStore stub files."""
    if getattr(json, "_annolid_store_patched", False):
        return False
    json._annolid_original_json_load = _ORIGINAL_JSON_LOAD
    json._annolid_store_patched = True
    json.load = _patched_json_load
    return True


__all__ = [
    "AnnotationStoreError",
    "STORE_SUFFIX",
    "STUB_VERSION",
    "_FRAME_FIRST_BYTES_PATTERN",
    "_FRAME_FIRST_PATTERN",
    "_FRAME_LAST_BYTES_PATTERN",
    "_FRAME_LAST_PATTERN",
    "_FRAME_PATTERN",
    "_ORIGINAL_JSON_LOAD",
    "_load_from_store",
    "_patched_json_load",
    "_record_to_labelme_payload",
    "_resolve_stub",
    "apply_buffered_needle_overlay",
    "binary_stream_needs_frame_migration",
    "build_labelme_stub_payload",
    "decode_ndjson_frame_record",
    "derive_store_path",
    "discover_manual_seed_frames",
    "encode_frame_record",
    "encode_frame_records",
    "explicit_frame_for_record",
    "filter_records_by_byte_needles",
    "frame_key_for_record",
    "frame_number_from_path",
    "frame_number_from_raw_bytes",
    "frame_number_from_raw_line",
    "install_labelme_json_store_hook",
    "is_legacy_frameless_raw_bytes",
    "iter_updated_ndjson_bytes",
    "iter_updated_ndjson_lines",
    "legacy_frame_for_index",
    "load_labelme_json",
    "merge_frame_numbers",
    "migrate_raw_lines_with_explicit_frames",
    "normalize_byte_needles",
    "normalize_protected_frames",
    "normalize_put_record",
    "normalize_put_records",
    "normalize_update_records",
    "parse_ndjson_records_stream",
    "raw_bytes_contain_any_needle",
    "raw_lines_need_frame_migration",
    "read_matched_offsets_from_stream",
    "record_matches_byte_needles",
    "scan_compaction_index",
    "scan_latest_frame_offsets",
    "scan_update_line_indices",
    "serialize_record_line",
]
