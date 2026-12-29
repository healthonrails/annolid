"""Framework-agnostic named experimental epoch specifications and frame/time resolvers.

Supports arbitrary non-uniform experimental intervals such as fear-conditioning
``Baseline`` / ``CS1`` / ``ITI1`` / ``CS2`` blocks, optogenetic laser ON/OFF
epochs, pharmacological pre/post windows, or BORIS event-derived epochs.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

__all__ = [
    "EPOCH_SCHEMA_VERSION",
    "EpochSpecificationError",
    "EpochSpec",
    "ResolvedEpoch",
    "parse_epoch_specs",
    "epochs_from_behavior_events",
    "resolve_epoch_bounds",
    "write_epochs_json",
]

EPOCH_SCHEMA_VERSION = "annolid_epochs/v1"
_VALID_UNITS = frozenset({"seconds", "frames"})
_UNIT_ALIASES = {
    "s": "seconds",
    "sec": "seconds",
    "secs": "seconds",
    "second": "seconds",
    "seconds": "seconds",
    "f": "frames",
    "frm": "frames",
    "frame": "frames",
    "frames": "frames",
}
_INLINE_SPEC_RE = re.compile(
    r"^\s*([^=:@]+?)\s*=\s*(-?\d+(?:\.\d+)?)\s*[:\-]\s*(-?\d+(?:\.\d+)?)"
    r"(?:\s*@\s*([A-Za-z]+))?\s*$"
)


class EpochSpecificationError(ValueError):
    """Raised when an experimental epoch definition or file cannot be parsed."""


def _normalize_unit(raw: Any, *, default: str = "seconds") -> str:
    if raw is None or str(raw).strip() == "":
        norm = _UNIT_ALIASES.get(str(default).strip().lower())
    else:
        norm = _UNIT_ALIASES.get(str(raw).strip().lower())
    if norm not in _VALID_UNITS:
        raise EpochSpecificationError(
            f"Unsupported epoch unit {raw!r}; expected 'seconds' or 'frames'."
        )
    return norm


@dataclass(frozen=True)
class EpochSpec:
    """Named experimental interval in either ``seconds`` or ``frames``."""

    name: str
    start: float
    end: float
    unit: str = "seconds"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cleaned_name = str(self.name or "").strip()
        if not cleaned_name:
            raise EpochSpecificationError("Epoch name must be a non-empty string.")
        norm_unit = _normalize_unit(self.unit)
        try:
            start_v = float(self.start)
            end_v = float(self.end)
        except (TypeError, ValueError) as exc:
            raise EpochSpecificationError(
                f"Epoch '{cleaned_name}' bounds must be numeric, got ({self.start!r}, {self.end!r})."
            ) from exc
        if not (math.isfinite(start_v) and math.isfinite(end_v)):
            raise EpochSpecificationError(
                f"Epoch '{cleaned_name}' bounds must be finite, got ({start_v}, {end_v})."
            )
        if start_v < 0.0:
            raise EpochSpecificationError(
                f"Epoch '{cleaned_name}' start must be >= 0, got {start_v}."
            )
        if end_v <= start_v:
            raise EpochSpecificationError(
                f"Epoch '{cleaned_name}' end ({end_v}) must be greater than start ({start_v})."
            )
        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "start", start_v)
        object.__setattr__(self, "end", end_v)
        object.__setattr__(self, "unit", norm_unit)
        object.__setattr__(
            self,
            "metadata",
            dict(self.metadata) if isinstance(self.metadata, Mapping) else {},
        )

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "name": self.name,
            "start": self.start,
            "end": self.end,
            "unit": self.unit,
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class ResolvedEpoch:
    """Epoch resolved into explicit half-open frame ``[start_frame, end_frame)`` and time ``[start_s, end_s)`` bounds."""

    name: str
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    unit: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def frame_count(self) -> int:
        return max(0, int(self.end_frame) - int(self.start_frame))

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.end_s) - float(self.start_s))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "frame_count": int(self.frame_count),
            "start_s": round(float(self.start_s), 6),
            "end_s": round(float(self.end_s), 6),
            "duration_s": round(float(self.duration_s), 6),
            "unit": self.unit,
            "metadata": dict(self.metadata),
        }


def _parse_single_mapping_item(
    item: Mapping[str, Any],
    *,
    default_unit: str,
) -> EpochSpec:
    name = item.get("name", item.get("epoch", item.get("label", "")))
    unit = _normalize_unit(item.get("unit"), default=default_unit)
    if "start_frame" in item and "end_frame" in item:
        start = item["start_frame"]
        end = item["end_frame"]
        unit = "frames"
    elif "start_s" in item and "end_s" in item:
        start = item["start_s"]
        end = item["end_s"]
        unit = "seconds"
    else:
        if "start" not in item or "end" not in item:
            raise EpochSpecificationError(
                f"Epoch mapping {dict(item)!r} must define 'start' and 'end'."
            )
        start = item["start"]
        end = item["end"]
    meta = item.get("metadata")
    return EpochSpec(
        name=str(name),
        start=float(start),
        end=float(end),
        unit=unit,
        metadata=dict(meta) if isinstance(meta, Mapping) else {},
    )


def _parse_inline_epoch_string(
    raw_text: str,
    *,
    default_unit: str,
) -> List[EpochSpec]:
    specs: List[EpochSpec] = []
    parts = [p.strip() for p in re.split(r"[,;\n]+", raw_text) if p.strip()]
    if not parts:
        raise EpochSpecificationError("Epoch specification string is empty.")
    for token in parts:
        match = _INLINE_SPEC_RE.match(token)
        if not match:
            raise EpochSpecificationError(
                f"Invalid epoch token {token!r}. Expected 'Name=start:end' or 'Name=start:end@frames'."
            )
        name, start_str, end_str, unit_tok = match.groups()
        specs.append(
            EpochSpec(
                name=name.strip(),
                start=float(start_str),
                end=float(end_str),
                unit=_normalize_unit(unit_tok, default=default_unit),
            )
        )
    return specs


def _load_epochs_from_file(path: Path, *, default_unit: str) -> List[EpochSpec]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Epoch file not found: {resolved}")
    suffix = resolved.suffix.lower()
    if suffix == ".csv":
        specs: List[EpochSpec] = []
        with open(resolved, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise EpochSpecificationError(f"Epoch CSV {resolved} has no headers.")
            for raw_row in reader:
                norm_row = {
                    str(k or "").strip().lower(): (
                        v.strip() if isinstance(v, str) else v
                    )
                    for k, v in raw_row.items()
                }
                if not any(norm_row.values()):
                    continue
                specs.append(
                    _parse_single_mapping_item(norm_row, default_unit=default_unit)
                )
        if not specs:
            raise EpochSpecificationError(f"No epochs found in CSV: {resolved}")
        return specs

    raw_text = resolved.read_text(encoding="utf-8")
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise EpochSpecificationError(
                f"PyYAML is required to load YAML epoch file: {resolved}"
            ) from exc
        payload = yaml.safe_load(raw_text)
    else:
        payload = json.loads(raw_text)
    return parse_epoch_specs(payload, default_unit=default_unit)


def parse_epoch_specs(
    raw: Union[
        None,
        str,
        Path,
        Mapping[str, Any],
        Sequence[Union[EpochSpec, Mapping[str, Any]]],
    ],
    *,
    default_unit: str = "seconds",
) -> List[EpochSpec]:
    """Parse named experimental epochs from strings, files, dicts, or sequences.

    Supported formats:
    - ``Sequence[EpochSpec | dict]``
    - ``dict`` with an ``"epochs"`` list/mapping (optional top-level ``"unit"``)
    - ``dict`` mapping ``epoch_name -> (start, end)``
    - Compact CLI string: ``"Baseline=0:180,CS1=180:210,ITI1=210:270"``
      (optionally suffixing ``@frames`` or ``@s`` per item)
    - Path to a ``.json``, ``.yaml``/``.yml``, or ``.csv`` file
    """
    if raw is None:
        return []
    unit_default = _normalize_unit(default_unit)

    if isinstance(raw, Path):
        return _load_epochs_from_file(raw, default_unit=unit_default)

    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if "\n" not in text and len(text) < 512 and not text.startswith(("{", "[")):
            try:
                candidate_path = Path(text).expanduser()
                if candidate_path.is_file():
                    return _load_epochs_from_file(
                        candidate_path, default_unit=unit_default
                    )
            except OSError:
                pass
        if text.startswith("{") or text.startswith("["):
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError as exc:
                raise EpochSpecificationError(
                    f"Malformed JSON epoch specification: {exc}"
                ) from exc
            return parse_epoch_specs(decoded, default_unit=unit_default)
        return _parse_inline_epoch_string(text, default_unit=unit_default)

    if isinstance(raw, Mapping):
        local_default = _normalize_unit(raw.get("unit"), default=unit_default)
        if "epochs" in raw:
            return parse_epoch_specs(raw["epochs"], default_unit=local_default)
        if "name" in raw and (
            ("start" in raw and "end" in raw)
            or ("start_frame" in raw and "end_frame" in raw)
            or ("start_s" in raw and "end_s" in raw)
        ):
            return [_parse_single_mapping_item(raw, default_unit=local_default)]
        specs: List[EpochSpec] = []
        for key, val in raw.items():
            if isinstance(val, Mapping):
                merged = dict(val)
                merged.setdefault("name", str(key))
                specs.append(
                    _parse_single_mapping_item(merged, default_unit=local_default)
                )
            elif isinstance(val, (tuple, list)) and len(val) in {2, 3}:
                item_unit = (
                    _normalize_unit(val[2], default=local_default)
                    if len(val) == 3
                    else local_default
                )
                specs.append(
                    EpochSpec(
                        name=str(key),
                        start=float(val[0]),
                        end=float(val[1]),
                        unit=item_unit,
                    )
                )
            else:
                raise EpochSpecificationError(
                    f"Epoch '{key}' value must be a (start, end) pair or dict, got {val!r}."
                )
        return specs

    if isinstance(raw, Sequence):
        specs = []
        for item in raw:
            if isinstance(item, EpochSpec):
                specs.append(item)
            elif isinstance(item, Mapping):
                specs.append(
                    _parse_single_mapping_item(item, default_unit=unit_default)
                )
            else:
                raise EpochSpecificationError(
                    f"Unsupported epoch entry {item!r}; expected EpochSpec or mapping."
                )
        return specs

    raise EpochSpecificationError(
        f"Unsupported epoch specification type: {type(raw).__name__}"
    )


def epochs_from_behavior_events(
    events_source: Union[Path, str, Iterable[Mapping[str, Any]]],
    *,
    behavior_filter: Optional[Sequence[str]] = None,
    subject: Optional[str] = None,
    pre_window_s: float = 0.0,
    post_window_s: float = 0.0,
    include_iti: bool = False,
) -> List[EpochSpec]:
    """Derive named experimental epochs (in seconds) from a BORIS / Annolid behavior event CSV or rows.

    Each matched cue interval (e.g., ``Tone`` or ``Laser_ON``) generates
    ``<Behavior>_1``, ``<Behavior>_2``, ... plus optional ``Pre_<Behavior>_k``,
    ``Post_<Behavior>_k``, and ``ITI_k`` intervals between consecutive cues.
    """
    from annolid.behavior.time_budget import extract_behavior_intervals

    if isinstance(events_source, (Path, str)):
        src_path = Path(events_source).expanduser().resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Behavior events CSV not found: {src_path}")
        with open(src_path, "r", encoding="utf-8-sig", newline="") as handle:
            rows: List[Mapping[str, Any]] = list(csv.DictReader(handle))
    else:
        rows = list(events_source)

    intervals, _warnings = extract_behavior_intervals(rows)
    allowed_behaviors = (
        {str(b).strip().lower() for b in behavior_filter if str(b).strip()}
        if behavior_filter
        else None
    )
    target_subject = str(subject).strip().lower() if subject else None

    matched = []
    for iv in intervals:
        if iv.end <= iv.start:
            continue
        if (
            allowed_behaviors is not None
            and iv.behavior.strip().lower() not in allowed_behaviors
        ):
            continue
        if target_subject is not None and iv.subject.strip().lower() != target_subject:
            continue
        matched.append(iv)

    matched.sort(key=lambda iv: (iv.start, iv.end, iv.behavior))
    pre_w = max(0.0, float(pre_window_s))
    post_w = max(0.0, float(post_window_s))

    counts_by_beh: Dict[str, int] = {}
    epochs: List[EpochSpec] = []
    for idx, iv in enumerate(matched):
        beh_name = iv.behavior.strip()
        counts_by_beh[beh_name] = counts_by_beh.get(beh_name, 0) + 1
        occ = counts_by_beh[beh_name]
        if pre_w > 0.0:
            pre_start = max(0.0, iv.start - pre_w)
            if iv.start > pre_start:
                epochs.append(
                    EpochSpec(
                        name=f"Pre_{beh_name}_{occ}",
                        start=pre_start,
                        end=iv.start,
                        unit="seconds",
                        metadata={
                            "source_behavior": beh_name,
                            "role": "pre",
                            "trial": occ,
                        },
                    )
                )
        epochs.append(
            EpochSpec(
                name=f"{beh_name}_{occ}",
                start=iv.start,
                end=iv.end,
                unit="seconds",
                metadata={
                    "source_behavior": beh_name,
                    "subject": iv.subject,
                    "role": "event",
                    "trial": occ,
                },
            )
        )
        if post_w > 0.0:
            epochs.append(
                EpochSpec(
                    name=f"Post_{beh_name}_{occ}",
                    start=iv.end,
                    end=iv.end + post_w,
                    unit="seconds",
                    metadata={
                        "source_behavior": beh_name,
                        "role": "post",
                        "trial": occ,
                    },
                )
            )
        if include_iti and idx + 1 < len(matched):
            next_iv = matched[idx + 1]
            if next_iv.start > iv.end:
                epochs.append(
                    EpochSpec(
                        name=f"ITI_{idx + 1}",
                        start=iv.end,
                        end=next_iv.start,
                        unit="seconds",
                        metadata={"role": "iti", "index": idx + 1},
                    )
                )
    return epochs


def _time_to_frame_index(
    t_sec: float,
    *,
    fps: Optional[float],
    timestamps: Any = None,
) -> int:
    if timestamps is not None and getattr(timestamps, "timestamps_s", None) is not None:
        ts_arr = timestamps.timestamps_s
        if len(ts_arr) > 0:
            import numpy as np

            idx = int(np.searchsorted(ts_arr, float(t_sec), side="left"))
            return max(0, idx)
    if fps is None or not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise EpochSpecificationError(
            "Positive fps or FrameTimestamps is required to resolve seconds-based epochs to frames."
        )
    raw = float(t_sec) * float(fps)
    return max(0, int(round(raw)))


def _frame_to_time_s(
    frame_idx: int,
    *,
    fps: Optional[float],
    timestamps: Any = None,
) -> float:
    if timestamps is not None and hasattr(timestamps, "time_for_frame"):
        fallback = float(fps) if (fps is not None and float(fps) > 0.0) else 30.0
        return float(timestamps.time_for_frame(int(frame_idx), fallback_fps=fallback))
    if fps is not None and math.isfinite(float(fps)) and float(fps) > 0.0:
        return float(frame_idx) / float(fps)
    return float(frame_idx)


def resolve_epoch_bounds(
    epochs: Sequence[EpochSpec],
    *,
    fps: Optional[float] = None,
    timestamps: Any = None,
    total_frames: Optional[int] = None,
    start_frame_offset: int = 0,
) -> List[ResolvedEpoch]:
    """Resolve ``EpochSpec`` definitions into concrete half-open frame & time windows.

    All returned epochs have ``start_frame``/``end_frame`` in absolute video frame
    coordinates (clamped to ``[start_frame_offset, total_frames]`` when
    ``total_frames`` is provided) and explicit ``start_s``/``end_s``.
    """
    eff_fps: Optional[float] = None
    if fps is not None and math.isfinite(float(fps)) and float(fps) > 0.0:
        eff_fps = float(fps)
    elif timestamps is not None and hasattr(timestamps, "effective_fps"):
        raw_ts_fps = getattr(timestamps, "effective_fps")
        ts_fps = float(raw_ts_fps() if callable(raw_ts_fps) else raw_ts_fps)
        if math.isfinite(ts_fps) and ts_fps > 0.0:
            eff_fps = ts_fps

    offset = max(0, int(start_frame_offset))
    max_frame = int(total_frames) if total_frames is not None else None
    resolved: List[ResolvedEpoch] = []

    for spec in epochs:
        if spec.unit == "frames":
            s_frame = offset + int(round(spec.start))
            e_frame = offset + int(round(spec.end))
            if max_frame is not None:
                s_frame = min(max(offset, s_frame), max_frame)
                e_frame = min(max(s_frame, e_frame), max_frame)
            s_sec = _frame_to_time_s(s_frame, fps=eff_fps, timestamps=timestamps)
            e_sec = _frame_to_time_s(e_frame, fps=eff_fps, timestamps=timestamps)
        else:
            s_sec = float(spec.start)
            e_sec = float(spec.end)
            s_frame = _time_to_frame_index(s_sec, fps=eff_fps, timestamps=timestamps)
            e_frame = _time_to_frame_index(e_sec, fps=eff_fps, timestamps=timestamps)
            if max_frame is not None:
                s_frame = min(max(0, s_frame), max_frame)
                e_frame = min(max(s_frame, e_frame), max_frame)

        resolved.append(
            ResolvedEpoch(
                name=spec.name,
                start_frame=int(s_frame),
                end_frame=int(e_frame),
                start_s=float(s_sec),
                end_s=float(e_sec),
                unit=spec.unit,
                metadata=dict(spec.metadata),
            )
        )
    return resolved


def write_epochs_json(
    epochs: Sequence[EpochSpec], output_path: Union[Path, str]
) -> Path:
    """Atomically write an ``annolid_epochs/v1`` JSON file."""
    from annolid.utils.atomic_io import atomic_write_json

    target = Path(output_path).expanduser().resolve()
    payload = {
        "schema": EPOCH_SCHEMA_VERSION,
        "epochs": [spec.to_dict() for spec in epochs],
    }
    atomic_write_json(target, payload, indent=2)
    return target
