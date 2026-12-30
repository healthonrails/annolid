"""External physiological and hardware time-series streams synchronized with behavior.

Supports BORIS ``plot_data`` external CSV/TSV streams (fiber photometry dF/F,
heart rate, temperature, rotary encoder speed, Bpod analog/TTL traces, USV power):
- 1-based BORIS column specifications (``"1,2"``) as well as named CSV/TSV headers
  (``"time,dff"``) or single-column uniform-rate traces (``sampling_rate_hz``).
- Millisecond ``time_offset_s`` alignment against primary video time.
- Baseline subtraction (``subtract_first_value`` / BORIS ``substract_first_value``).
- O(log N) binary-search playhead lookup and peak-preserving min-max envelope
  decimation for smooth real-time GUI rendering on high-rate recordings.
- Behavior-aligned bout signal summaries and deterministic SVG rendering.
"""

from __future__ import annotations

import ast
from collections import defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from pathlib import Path
import re
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from annolid.behavior.event_utils import parse_recording_seconds
from annolid.behavior.time_budget import BehaviorInterval
from annolid.utils.atomic_io import atomic_write_text

__all__ = [
    "ExternalDataError",
    "UnsafeConverterError",
    "ExternalDataStreamSpec",
    "LoadedExternalStream",
    "ExternalBoutSummaryRow",
    "ClockSyncFit",
    "SyncLedPulseReport",
    "PeriEventHistogramResult",
    "compile_safe_boris_converter",
    "evaluate_safe_boris_converter",
    "inspect_external_data_columns",
    "load_external_data_stream",
    "summarize_external_stream_by_behavior",
    "estimate_sync_offset_and_drift",
    "estimate_audio_pulse_sync_offset",
    "extract_sync_led_pulses_from_video",
    "compute_peri_event_histogram",
    "render_peth_svg",
    "write_peth_svg",
    "write_peth_csv",
    "render_external_data_svg",
    "write_external_data_svg",
]


class ExternalDataError(Exception):
    """Raised when an external time-series file cannot be parsed or aligned."""


class UnsafeConverterError(ExternalDataError):
    """Raised when a BORIS converter expression contains disallowed AST constructs."""


_ISO_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T\s]")


def _iso8601_to_seconds(value: object) -> float:
    txt = str(value or "").strip()
    if not txt:
        raise ValueError("Empty ISO-8601 timestamp.")
    if txt.endswith("Z") or txt.endswith("z"):
        txt = txt[:-1] + "+00:00"
    dt = datetime.fromisoformat(txt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(dt.timestamp())


def _hhmmss_to_seconds(value: object) -> float:
    parsed = parse_recording_seconds(value)
    if parsed is None:
        raise ValueError(f"Cannot parse HH:MM:SS timestamp: {value!r}")
    return float(parsed)


_BUILTIN_CONVERTERS: Dict[str, Callable[[str], float]] = {
    "hhmmss_2_seconds": _hhmmss_to_seconds,
    "hhmmss_to_seconds": _hhmmss_to_seconds,
    "iso8601_2_seconds": _iso8601_to_seconds,
    "iso8601_to_seconds": _iso8601_to_seconds,
    "epoch_ms_2_seconds": lambda s: float(s) / 1000.0,
    "ms_to_seconds": lambda s: float(s) / 1000.0,
    "epoch_us_2_seconds": lambda s: float(s) / 1_000_000.0,
    "us_to_seconds": lambda s: float(s) / 1_000_000.0,
    "invert": lambda s: -float(s),
    "invert_value": lambda s: -float(s),
}

_SAFE_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "float": float,
    "int": int,
    "str": str,
    "len": len,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "hhmmss_2_seconds": _hhmmss_to_seconds,
    "iso8601_2_seconds": _iso8601_to_seconds,
}
_SAFE_STR_METHODS = frozenset({"split", "strip", "lstrip", "rstrip", "replace"})
_MAX_AST_STEPS = 128


def _validate_converter_ast(tree: ast.Module) -> None:
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > _MAX_AST_STEPS:
            raise UnsafeConverterError(
                f"Converter exceeds maximum AST complexity ({_MAX_AST_STEPS} nodes)."
            )
        if isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
                ast.While,
                ast.For,
                ast.AsyncFor,
                ast.With,
                ast.AsyncWith,
                ast.Try,
                ast.Raise,
                ast.Delete,
                ast.Global,
                ast.Nonlocal,
                ast.Yield,
                ast.YieldFrom,
                ast.Await,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
            ),
        ):
            raise UnsafeConverterError(
                f"Disallowed construct '{type(node).__name__}' in BORIS converter."
            )
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise UnsafeConverterError(
                f"Disallowed identifier '{node.id}' in BORIS converter."
            )
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _SAFE_STR_METHODS:
                raise UnsafeConverterError(
                    f"Disallowed attribute access '.{node.attr}' in BORIS converter."
                )
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _SAFE_FUNCTIONS:
                    raise UnsafeConverterError(
                        f"Disallowed function call '{node.func.id}()' in BORIS converter."
                    )
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in _SAFE_STR_METHODS:
                    raise UnsafeConverterError(
                        f"Disallowed method call '.{node.func.attr}()' in BORIS converter."
                    )
            else:
                raise UnsafeConverterError(
                    "Dynamic call targets are disallowed in BORIS converters."
                )


def _eval_safe_expr(node: ast.AST, env: Dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool)) or node.value is None:
            return node.value
        raise UnsafeConverterError(
            f"Unsupported constant type: {type(node.value).__name__}"
        )
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ExternalDataError(f"Undefined variable '{node.id}' in converter.")
        return env[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        items = [_eval_safe_expr(elt, env) for elt in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.UnaryOp):
        val = _eval_safe_expr(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.Not):
            return not val
        raise UnsafeConverterError(
            f"Unsupported unary operator: {type(node.op).__name__}"
        )
    if isinstance(node, ast.BinOp):
        left = _eval_safe_expr(node.left, env)
        right = _eval_safe_expr(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            if isinstance(left, str) or isinstance(right, str):
                raise UnsafeConverterError(
                    "String repetition is disallowed in converters."
                )
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            if isinstance(left, str):
                raise UnsafeConverterError(
                    "String formatting is disallowed in converters."
                )
            return left % right
        if isinstance(node.op, ast.Pow):
            if abs(float(right)) > 100.0:
                raise UnsafeConverterError(
                    "Exponent magnitude exceeds safe limit (100)."
                )
            return left**right
        raise UnsafeConverterError(
            f"Unsupported binary operator: {type(node.op).__name__}"
        )
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            res: Any = True
            for v in node.values:
                res = _eval_safe_expr(v, env)
                if not res:
                    return res
            return res
        if isinstance(node.op, ast.Or):
            res = False
            for v in node.values:
                res = _eval_safe_expr(v, env)
                if res:
                    return res
            return res
        raise UnsafeConverterError(
            f"Unsupported boolean operator: {type(node.op).__name__}"
        )
    if isinstance(node, ast.Compare):
        cur = _eval_safe_expr(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            nxt = _eval_safe_expr(comp, env)
            if isinstance(op, ast.Eq):
                ok = cur == nxt
            elif isinstance(op, ast.NotEq):
                ok = cur != nxt
            elif isinstance(op, ast.Lt):
                ok = cur < nxt
            elif isinstance(op, ast.LtE):
                ok = cur <= nxt
            elif isinstance(op, ast.Gt):
                ok = cur > nxt
            elif isinstance(op, ast.GtE):
                ok = cur >= nxt
            else:
                raise UnsafeConverterError(
                    f"Unsupported comparison operator: {type(op).__name__}"
                )
            if not ok:
                return False
            cur = nxt
        return True
    if isinstance(node, ast.IfExp):
        cond = _eval_safe_expr(node.test, env)
        return (
            _eval_safe_expr(node.body, env)
            if cond
            else _eval_safe_expr(node.orelse, env)
        )
    if isinstance(node, ast.Subscript):
        container = _eval_safe_expr(node.value, env)
        if not isinstance(container, (str, list, tuple)):
            raise UnsafeConverterError(
                "Subscript is allowed only on strings, lists, or tuples."
            )
        sl = node.slice
        if isinstance(sl, ast.Slice):
            lo = _eval_safe_expr(sl.lower, env) if sl.lower is not None else None
            hi = _eval_safe_expr(sl.upper, env) if sl.upper is not None else None
            st = _eval_safe_expr(sl.step, env) if sl.step is not None else None
            return container[slice(lo, hi, st)]
        idx = _eval_safe_expr(sl, env)
        return container[int(idx)]
    if isinstance(node, ast.Call):
        args = [_eval_safe_expr(a, env) for a in node.args]
        if node.keywords:
            raise UnsafeConverterError(
                "Keyword arguments are disallowed in BORIS converters."
            )
        if isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCTIONS[node.func.id]
            return fn(*args)
        if isinstance(node.func, ast.Attribute):
            recv = _eval_safe_expr(node.func.value, env)
            if not isinstance(recv, str) or node.func.attr not in _SAFE_STR_METHODS:
                raise UnsafeConverterError(
                    f"Method '.{node.func.attr}()' is only allowed on str values."
                )
            return getattr(recv, node.func.attr)(*args)
    raise UnsafeConverterError(f"Unsupported AST expression '{type(node).__name__}'.")


def compile_safe_boris_converter(
    spec_or_code: object,
    *,
    registry: Optional[Mapping[str, Any]] = None,
) -> Callable[[str], float]:
    """Compile a BORIS converter name, dict, or ``INPUT``/``OUTPUT`` snippet safely without ``eval``."""
    if isinstance(spec_or_code, Mapping):
        code_raw = str(spec_or_code.get("code") or "").strip()
        name_raw = str(spec_or_code.get("name") or "").strip()
        if not code_raw and name_raw:
            return compile_safe_boris_converter(name_raw, registry=registry)
        target_str = code_raw
    else:
        target_str = str(spec_or_code or "").strip()

    if not target_str:
        return lambda s: float(s)

    lower_key = target_str.lower()
    if lower_key in _BUILTIN_CONVERTERS:
        return _BUILTIN_CONVERTERS[lower_key]

    if registry:
        reg_lower = {str(k).strip().lower(): v for k, v in registry.items()}
        if lower_key in reg_lower:
            entry = reg_lower[lower_key]
            if isinstance(entry, Mapping) and entry.get("code"):
                target_str = str(entry["code"]).strip()
            elif isinstance(entry, str) and entry.strip().lower() != lower_key:
                target_str = entry.strip()
                if target_str.lower() in _BUILTIN_CONVERTERS:
                    return _BUILTIN_CONVERTERS[target_str.lower()]

    try:
        tree = ast.parse(target_str, mode="exec")
    except SyntaxError as exc:
        raise UnsafeConverterError(
            f"Syntax error in BORIS converter '{target_str}': {exc}"
        ) from exc

    _validate_converter_ast(tree)
    statements = list(tree.body)
    if not statements:
        return lambda s: float(s)

    for stmt in statements:
        if not isinstance(stmt, (ast.Assign, ast.Expr)):
            raise UnsafeConverterError(
                f"Disallowed statement '{type(stmt).__name__}' in BORIS converter."
            )
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise UnsafeConverterError(
                    "Chained assignments are disallowed in BORIS converters."
                )
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                continue
            if isinstance(tgt, (ast.Tuple, ast.List)) and all(
                isinstance(e, ast.Name) for e in tgt.elts
            ):
                continue
            raise UnsafeConverterError(
                "Converter assignments may only bind variable names."
            )

    def _runner(raw_input: str) -> float:
        text_in = str(raw_input).strip()
        num_in: Any = text_in
        try:
            num_in = float(text_in)
        except ValueError:
            num_in = text_in
        # Provide INPUT as raw string (matching BORIS contract where INPUT is str)
        # while x / val is pre-parsed float when numeric for convenience.
        env: Dict[str, Any] = {
            "INPUT": text_in,
            "x": num_in,
            "math_pi": math.pi,
            "math_e": math.e,
        }
        last_val: Any = None
        for stmt in statements:
            if isinstance(stmt, ast.Expr):
                last_val = _eval_safe_expr(stmt.value, env)
            elif isinstance(stmt, ast.Assign):
                val = _eval_safe_expr(stmt.value, env)
                tgt = stmt.targets[0]
                if isinstance(tgt, ast.Name):
                    env[tgt.id] = val
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    seq = list(val)
                    if len(seq) != len(tgt.elts):
                        raise ExternalDataError(
                            f"Tuple unpacking mismatch in converter: expected {len(tgt.elts)}, got {len(seq)}."
                        )
                    for name_node, item_val in zip(tgt.elts, seq):
                        assert isinstance(name_node, ast.Name)
                        env[name_node.id] = item_val
                last_val = val
        result = env["OUTPUT"] if "OUTPUT" in env else last_val
        if result is None:
            raise ExternalDataError("Converter produced None.")
        out_f = float(result)
        if not math.isfinite(out_f):
            raise ExternalDataError("Converter produced non-finite float.")
        return out_f

    return _runner


def evaluate_safe_boris_converter(
    spec_or_code: object,
    raw_input: object,
    *,
    registry: Optional[Mapping[str, Any]] = None,
) -> float:
    """Evaluate a BORIS converter safely on a single ``raw_input`` value."""
    fn = compile_safe_boris_converter(spec_or_code, registry=registry)
    return fn(str(raw_input))


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ExternalDataStreamSpec:
    """Configuration for a synchronized external CSV/TSV data trace (BORIS ``plot_data``)."""

    file_path: str
    columns: str = "1,2"
    title: str = ""
    variable_name: str = ""
    color: str = "#2563eb"
    time_offset_s: float = 0.0
    time_interval_s: float = 60.0
    subtract_first_value: bool = False
    sampling_rate_hz: Optional[float] = None
    converters: Dict[str, Any] = field(default_factory=dict)
    converter_definitions: Dict[str, Any] = field(default_factory=dict)

    @property
    def display_label(self) -> str:
        if self.variable_name.strip():
            return self.variable_name.strip()
        if self.title.strip():
            return self.title.strip()
        return Path(self.file_path).stem or "Stream"

    def with_offset(self, time_offset_s: float) -> "ExternalDataStreamSpec":
        return ExternalDataStreamSpec(
            file_path=self.file_path,
            columns=self.columns,
            title=self.title,
            variable_name=self.variable_name,
            color=self.color,
            time_offset_s=float(time_offset_s),
            time_interval_s=self.time_interval_s,
            subtract_first_value=self.subtract_first_value,
            sampling_rate_hz=self.sampling_rate_hz,
            converters=dict(self.converters),
            converter_definitions=dict(self.converter_definitions),
        )

    def to_boris_plot_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "file_path": self.file_path,
            "columns": self.columns or "1,2",
            "title": self.title or self.display_label,
            "variable_name": self.variable_name or self.display_label,
            "converters": dict(self.converters),
            "time_interval": int(round(max(1.0, float(self.time_interval_s)))),
            "time_offset": float(self.time_offset_s),
            "substract_first_value": "True" if self.subtract_first_value else "False",
            "color": self.color or "#2563eb",
        }
        if self.sampling_rate_hz is not None and self.sampling_rate_hz > 0:
            payload["sampling_rate_hz"] = float(self.sampling_rate_hz)
        return payload

    @classmethod
    def from_boris_plot_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        project_converters: Optional[Mapping[str, Any]] = None,
    ) -> "ExternalDataStreamSpec":
        file_path = str(raw.get("file_path") or raw.get("path") or "").strip()
        columns = str(raw.get("columns") or "1,2").strip() or "1,2"
        title = str(raw.get("title") or "").strip()
        var_name = str(raw.get("variable_name") or raw.get("label") or "").strip()
        color = str(raw.get("color") or "#2563eb").strip() or "#2563eb"
        # Convert Qt GlobalColor names occasionally stored by older BORIS versions
        qt_color_map = {
            "b": "#2563eb",
            "g": "#16a34a",
            "r": "#dc2626",
            "c": "#0891b2",
            "m": "#9333ea",
            "y": "#ca8a04",
            "k": "#0f172a",
        }
        color = qt_color_map.get(color.lower(), color)
        try:
            offset_s = float(raw.get("time_offset", raw.get("offset", 0.0)) or 0.0)
        except (TypeError, ValueError):
            offset_s = 0.0
        try:
            interval_s = float(
                raw.get("time_interval", raw.get("window", 60.0)) or 60.0
            )
        except (TypeError, ValueError):
            interval_s = 60.0
        # Support both BORIS's historical spelling ("substract_first_value") and standard spelling
        sub_first = _parse_bool(
            raw.get("substract_first_value", raw.get("subtract_first_value", False))
        )
        sr_raw = raw.get("sampling_rate_hz")
        sr_val: Optional[float] = None
        if sr_raw is not None:
            try:
                sr_f = float(sr_raw)
                if sr_f > 0 and math.isfinite(sr_f):
                    sr_val = sr_f
            except (TypeError, ValueError):
                sr_val = None
        conv = raw.get("converters")
        conv_dict = dict(conv) if isinstance(conv, Mapping) else {}
        defs: Dict[str, Any] = {}
        if project_converters and conv_dict:
            proj_lower = {
                str(k).strip().lower(): (str(k), v)
                for k, v in project_converters.items()
            }
            for ref in conv_dict.values():
                if isinstance(ref, str) and ref.strip().lower() in proj_lower:
                    orig_k, orig_v = proj_lower[ref.strip().lower()]
                    defs[orig_k] = orig_v
        return cls(
            file_path=file_path,
            columns=columns,
            title=title,
            variable_name=var_name,
            color=color,
            time_offset_s=offset_s,
            time_interval_s=max(0.5, interval_s),
            subtract_first_value=sub_first,
            sampling_rate_hz=sr_val,
            converters=conv_dict,
            converter_definitions=defs,
        )


@dataclass
class LoadedExternalStream:
    """In-memory sorted NumPy representation of an external time-series stream."""

    spec: ExternalDataStreamSpec
    resolved_path: Path
    times_raw: np.ndarray
    values: np.ndarray

    @property
    def label(self) -> str:
        return self.spec.display_label

    @property
    def sample_count(self) -> int:
        return int(self.times_raw.shape[0])

    @property
    def time_bounds(self) -> Tuple[float, float]:
        if self.times_raw.size == 0:
            return (0.0, 0.0)
        off = float(self.spec.time_offset_s)
        return (float(self.times_raw[0]) + off, float(self.times_raw[-1]) + off)

    def with_offset(self, time_offset_s: float) -> "LoadedExternalStream":
        return LoadedExternalStream(
            spec=self.spec.with_offset(time_offset_s),
            resolved_path=self.resolved_path,
            times_raw=self.times_raw,
            values=self.values,
        )

    def value_at_time(self, video_time_s: float) -> Optional[float]:
        """Interpolate stream value at ``video_time_s`` in O(log N) time."""
        n = int(self.times_raw.size)
        if n == 0:
            return None
        t_query = float(video_time_s) - float(self.spec.time_offset_s)
        if n == 1:
            return (
                float(self.values[0])
                if abs(t_query - float(self.times_raw[0])) <= 1.0
                else None
            )

        t_min = float(self.times_raw[0])
        t_max = float(self.times_raw[-1])
        dt_est = max(1e-3, (t_max - t_min) / max(1, n - 1))
        if t_query < t_min - dt_est or t_query > t_max + dt_est:
            return None
        if t_query <= t_min:
            return float(self.values[0])
        if t_query >= t_max:
            return float(self.values[-1])

        idx = int(np.searchsorted(self.times_raw, t_query, side="left"))
        t0 = float(self.times_raw[idx - 1])
        t1 = float(self.times_raw[idx])
        v0 = float(self.values[idx - 1])
        v1 = float(self.values[idx])
        span = t1 - t0
        if span <= 1e-12:
            return v1
        alpha = (t_query - t0) / span
        return v0 + alpha * (v1 - v0)

    def window_slice(
        self,
        center_time_s: float,
        window_width_s: Optional[float] = None,
        *,
        max_points: int = 1200,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(video_times, values)`` within ``[center - W/2, center + W/2]``.

        Uses O(log N) binary search and peak-preserving min-max envelope decimation
        when the window exceeds ``max_points``.
        """
        if self.times_raw.size == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        off = float(self.spec.time_offset_s)
        if window_width_s is None:
            window_width_s = float(self.spec.time_interval_s)
        if window_width_s <= 0:
            raw_t = self.times_raw
            raw_v = self.values
        else:
            half_w = 0.5 * float(window_width_s)
            q_start = float(center_time_s) - half_w - off
            q_end = float(center_time_s) + half_w - off
            i0 = max(0, int(np.searchsorted(self.times_raw, q_start, side="left")) - 1)
            i1 = min(
                int(self.times_raw.size),
                int(np.searchsorted(self.times_raw, q_end, side="right")) + 1,
            )
            raw_t = self.times_raw[i0:i1]
            raw_v = self.values[i0:i1]

        count = int(raw_t.size)
        if count <= max(4, int(max_points)):
            return raw_t + off, raw_v

        # Min-max envelope decimation: each bucket emits its chronological (min, max) pair
        n_buckets = max(2, int(max_points) // 2)
        edges = np.linspace(0, count, n_buckets + 1, dtype=int)
        out_t: List[float] = []
        out_v: List[float] = []
        for b in range(n_buckets):
            s_i = int(edges[b])
            e_i = int(edges[b + 1])
            if e_i <= s_i:
                continue
            seg_v = raw_v[s_i:e_i]
            min_rel = int(np.argmin(seg_v))
            max_rel = int(np.argmax(seg_v))
            if min_rel == max_rel:
                out_t.append(float(raw_t[s_i + min_rel]) + off)
                out_v.append(float(seg_v[min_rel]))
            elif min_rel < max_rel:
                out_t.append(float(raw_t[s_i + min_rel]) + off)
                out_v.append(float(seg_v[min_rel]))
                out_t.append(float(raw_t[s_i + max_rel]) + off)
                out_v.append(float(seg_v[max_rel]))
            else:
                out_t.append(float(raw_t[s_i + max_rel]) + off)
                out_v.append(float(seg_v[max_rel]))
                out_t.append(float(raw_t[s_i + min_rel]) + off)
                out_v.append(float(seg_v[min_rel]))
        return np.asarray(out_t, dtype=np.float64), np.asarray(out_v, dtype=np.float64)


@dataclass(frozen=True)
class ExternalBoutSummaryRow:
    """Summary of an external physiological/hardware trace within behavioral bouts."""

    stream_label: str
    subject: str
    behavior: str
    bouts: int
    samples: int
    mean_value: float
    std_value: float
    min_value: float
    max_value: float


def _detect_delimiter(sample_lines: Sequence[str], suffix: str) -> str:
    if suffix == ".tsv":
        return "\t"
    for line in sample_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for cand in ("\t", ",", ";"):
            if cand in stripped:
                return cand
    return ","


def inspect_external_data_columns(path: Path | str) -> List[str]:
    """Inspect column headers (or synthetic 1-based labels) of an external CSV/TSV file."""
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise ExternalDataError(f"External data file not found: {target}")
    lines = [
        ln
        for ln in target.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        return []
    delim = _detect_delimiter(lines[:10], target.suffix.lower())
    first_cells = [c.strip() for c in next(csv.reader([lines[0]], delimiter=delim), [])]
    has_non_numeric = any(
        parse_recording_seconds(c) is None and c != "" for c in first_cells
    )
    if has_non_numeric:
        return [
            f"{idx + 1}: {name or f'col_{idx + 1}'}"
            for idx, name in enumerate(first_cells)
        ]
    return [f"{idx + 1}: col_{idx + 1}" for idx in range(len(first_cells))]


def _resolve_column_index(
    token: str, header_cells: Optional[Sequence[str]], ncols: int
) -> int:
    cleaned = token.strip()
    if not cleaned:
        raise ExternalDataError(
            "Empty column specifier in external data configuration."
        )
    # Support "1: time" UI display format as well as BORIS 1-based integer index "1"
    if ":" in cleaned:
        prefix = cleaned.split(":", 1)[0].strip()
        if prefix.isdigit():
            cleaned = prefix
    if cleaned.isdigit():
        idx_1based = int(cleaned)
        if idx_1based < 1 or idx_1based > max(1, ncols):
            raise ExternalDataError(
                f"1-based column index {idx_1based} is out of range for file with {ncols} column(s)."
            )
        return idx_1based - 1
    if header_cells:
        lower_map = {str(h).strip().lower(): i for i, h in enumerate(header_cells)}
        if cleaned.lower() in lower_map:
            return lower_map[cleaned.lower()]
    raise ExternalDataError(
        f"Column '{token}' not found in external data headers {list(header_cells or ())}."
    )


def _looks_like_data_cell(cell: str) -> bool:
    if parse_recording_seconds(cell) is not None:
        return True
    return bool(_ISO_DATE_PREFIX_RE.match(cell.strip()))


def _resolve_column_converter(
    col_0based: Optional[int],
    role: str,
    header_cells: Optional[Sequence[str]],
    converters_map: Mapping[str, Any],
    registry: Mapping[str, Any],
) -> Optional[Callable[[str], float]]:
    if col_0based is None or not converters_map:
        return None
    candidates = [str(col_0based + 1), role]
    if header_cells and col_0based < len(header_cells) and header_cells[col_0based]:
        candidates.append(header_cells[col_0based].strip())
    lower_conv = {str(k).strip().lower(): v for k, v in converters_map.items()}
    for cand in candidates:
        if cand.lower() in lower_conv and lower_conv[cand.lower()]:
            return compile_safe_boris_converter(
                lower_conv[cand.lower()], registry=registry
            )
    return None


def load_external_data_stream(
    spec_or_path: ExternalDataStreamSpec | Path | str,
    *,
    base_dir: Optional[Path | str] = None,
    project_converters: Optional[Mapping[str, Any]] = None,
    **overrides: Any,
) -> LoadedExternalStream:
    """Load and validate an external CSV/TSV data trace (executing safe BORIS converters)."""
    if isinstance(spec_or_path, ExternalDataStreamSpec):
        base_spec = spec_or_path
    else:
        base_spec = ExternalDataStreamSpec(file_path=str(spec_or_path))

    if overrides:
        spec_dict: Dict[str, Any] = {
            "file_path": base_spec.file_path,
            "columns": base_spec.columns,
            "title": base_spec.title,
            "variable_name": base_spec.variable_name,
            "color": base_spec.color,
            "time_offset_s": base_spec.time_offset_s,
            "time_interval_s": base_spec.time_interval_s,
            "subtract_first_value": base_spec.subtract_first_value,
            "sampling_rate_hz": base_spec.sampling_rate_hz,
            "converters": dict(base_spec.converters),
            "converter_definitions": dict(base_spec.converter_definitions),
        }
        spec_dict.update(overrides)
        spec = ExternalDataStreamSpec(**spec_dict)
    else:
        spec = base_spec

    raw_p = Path(spec.file_path).expanduser()
    candidates = [raw_p]
    if not raw_p.is_absolute() and base_dir is not None:
        candidates.insert(0, Path(base_dir).expanduser().resolve() / raw_p)
        candidates.append(Path(base_dir).expanduser().resolve() / raw_p.name)

    resolved: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            break
    if resolved is None:
        raise ExternalDataError(f"External data file not found: {spec.file_path}")

    text = resolved.read_text(encoding="utf-8-sig", errors="replace")
    lines = [
        ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ExternalDataError(f"External data file is empty: {resolved}")

    delim = _detect_delimiter(lines[:15], resolved.suffix.lower())
    reader_rows = list(csv.reader(lines, delimiter=delim))
    if not reader_rows:
        raise ExternalDataError(f"No rows found in external data file: {resolved}")

    # Skip any leading metadata/header rows until data rows begin
    header_cells: Optional[List[str]] = None
    data_start = 0
    for idx, r in enumerate(reader_rows[:20]):
        if not r:
            continue
        non_empty = [c.strip() for c in r if c is not None and c.strip() != ""]
        if not non_empty:
            continue
        parsed_probe = [_looks_like_data_cell(c) for c in non_empty[:2]]
        if all(parsed_probe):
            data_start = idx
            break
        header_cells = [c.strip() for c in r]
        data_start = idx + 1

    data_rows = reader_rows[data_start:]
    if not data_rows:
        raise ExternalDataError(
            f"External data file contains no numeric data rows: {resolved}"
        )

    max_cols = max(len(r) for r in data_rows)
    col_tokens = [t.strip() for t in str(spec.columns or "1,2").split(",") if t.strip()]
    if len(col_tokens) == 1:
        if spec.sampling_rate_hz is None or spec.sampling_rate_hz <= 0:
            if max_cols >= 2:
                time_col_idx: Optional[int] = 0
                val_col_idx = _resolve_column_index(
                    col_tokens[0], header_cells, max_cols
                )
            else:
                raise ExternalDataError(
                    "Single-column external data requires positive sampling_rate_hz."
                )
        else:
            time_col_idx = None
            val_col_idx = _resolve_column_index(col_tokens[0], header_cells, max_cols)
    else:
        time_col_idx = _resolve_column_index(col_tokens[0], header_cells, max_cols)
        val_col_idx = _resolve_column_index(col_tokens[1], header_cells, max_cols)

    merged_registry: Dict[str, Any] = dict(spec.converter_definitions)
    if project_converters:
        merged_registry.update(project_converters)
    time_converter = _resolve_column_converter(
        time_col_idx, "time", header_cells, spec.converters, merged_registry
    )
    val_converter = _resolve_column_converter(
        val_col_idx, "value", header_cells, spec.converters, merged_registry
    )

    times_list: List[float] = []
    vals_list: List[float] = []
    sr = float(spec.sampling_rate_hz or 1.0)

    for sample_idx, row in enumerate(data_rows):
        if val_col_idx >= len(row):
            continue
        raw_val = row[val_col_idx].strip()
        if not raw_val:
            continue
        try:
            v_num = (
                float(val_converter(raw_val))
                if val_converter is not None
                else float(raw_val)
            )
        except (ValueError, ZeroDivisionError):
            continue
        if not math.isfinite(v_num):
            continue

        if time_col_idx is None:
            t_num = float(sample_idx) / sr
        else:
            if time_col_idx >= len(row):
                continue
            raw_t_cell = row[time_col_idx].strip()
            if not raw_t_cell:
                continue
            if time_converter is not None:
                try:
                    t_parsed: Optional[float] = float(time_converter(raw_t_cell))
                except (ValueError, ZeroDivisionError):
                    continue
            else:
                t_parsed = parse_recording_seconds(raw_t_cell)
                if t_parsed is None and _ISO_DATE_PREFIX_RE.match(raw_t_cell):
                    try:
                        t_parsed = _iso8601_to_seconds(raw_t_cell)
                    except ValueError:
                        t_parsed = None
            if t_parsed is None or not math.isfinite(t_parsed):
                continue
            t_num = float(t_parsed)

        times_list.append(t_num)
        vals_list.append(v_num)

    if not times_list:
        raise ExternalDataError(
            f"No valid numeric (time, value) samples parsed from {resolved}"
        )

    t_arr = np.asarray(times_list, dtype=np.float64)
    v_arr = np.asarray(vals_list, dtype=np.float64)
    if t_arr.size > 1 and np.any(np.diff(t_arr) < 0):
        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        v_arr = v_arr[order]

    if spec.subtract_first_value and v_arr.size > 0:
        v_arr = v_arr - float(v_arr[0])

    # Auto-populate variable_name from header when left empty
    if (
        not spec.variable_name.strip()
        and not spec.title.strip()
        and header_cells
        and val_col_idx < len(header_cells)
        and header_cells[val_col_idx]
    ):
        spec = ExternalDataStreamSpec(
            file_path=spec.file_path,
            columns=spec.columns,
            title=spec.title,
            variable_name=header_cells[val_col_idx],
            color=spec.color,
            time_offset_s=spec.time_offset_s,
            time_interval_s=spec.time_interval_s,
            subtract_first_value=spec.subtract_first_value,
            sampling_rate_hz=spec.sampling_rate_hz,
            converters=dict(spec.converters),
            converter_definitions=dict(spec.converter_definitions),
        )

    return LoadedExternalStream(
        spec=spec,
        resolved_path=resolved,
        times_raw=t_arr,
        values=v_arr,
    )


def summarize_external_stream_by_behavior(
    stream: LoadedExternalStream,
    intervals: Iterable[BehaviorInterval],
) -> List[ExternalBoutSummaryRow]:
    """Summarize external signal statistics across behavioral intervals/points."""
    eff_t = stream.times_raw + float(stream.spec.time_offset_s)
    grouped: Dict[Tuple[str, str], List[BehaviorInterval]] = defaultdict(list)
    for iv in intervals:
        grouped[(iv.subject, iv.behavior)].append(iv)

    rows: List[ExternalBoutSummaryRow] = []
    for (subject, behavior), bouts in sorted(grouped.items()):
        collected: List[np.ndarray] = []
        for iv in bouts:
            if abs(iv.end - iv.start) <= 1e-9:
                pt_val = stream.value_at_time(iv.start)
                if pt_val is not None:
                    collected.append(np.asarray([pt_val], dtype=np.float64))
            else:
                i0 = int(np.searchsorted(eff_t, iv.start, side="left"))
                i1 = int(np.searchsorted(eff_t, iv.end, side="right"))
                if i1 > i0:
                    collected.append(stream.values[i0:i1])
                else:
                    mid_val = stream.value_at_time(0.5 * (iv.start + iv.end))
                    if mid_val is not None:
                        collected.append(np.asarray([mid_val], dtype=np.float64))
        if not collected:
            continue
        cat_vals = np.concatenate(collected)
        std_val = float(np.std(cat_vals, ddof=1)) if cat_vals.size >= 2 else 0.0
        rows.append(
            ExternalBoutSummaryRow(
                stream_label=stream.label,
                subject=subject,
                behavior=behavior,
                bouts=len(bouts),
                samples=int(cat_vals.size),
                mean_value=float(np.mean(cat_vals)),
                std_value=std_val,
                min_value=float(np.min(cat_vals)),
                max_value=float(np.max(cat_vals)),
            )
        )
    return rows


def _xml_escape(text: object) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_external_data_svg(
    streams: Sequence[LoadedExternalStream],
    *,
    intervals: Iterable[BehaviorInterval] = (),
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    playhead_time: Optional[float] = None,
    title: str = "Synchronized External Data Streams",
    width: int = 920,
    height: int = 280,
) -> str:
    """Render a deterministic, standalone SVG plot of external data traces and behavior bouts."""
    if not streams:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 120" width="{width}" height="120">'
            f'<rect width="{width}" height="120" fill="#ffffff"/>'
            f'<text x="{width / 2:.1f}" y="65" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#64748b">No external data streams loaded.</text>'
            "</svg>"
        )

    bounds = [s.time_bounds for s in streams if s.sample_count > 0]
    t0 = (
        float(start_time)
        if start_time is not None
        else min((b[0] for b in bounds), default=0.0)
    )
    t1 = (
        float(end_time)
        if end_time is not None
        else max((b[1] for b in bounds), default=t0 + 1.0)
    )
    if t1 <= t0 + 1e-6:
        t1 = t0 + 1.0
    span = t1 - t0
    center = 0.5 * (t0 + t1)

    left_pad = 72.0
    right_pad = 24.0
    top_pad = 42.0
    bottom_pad = 40.0
    plot_w = max(120.0, float(width) - left_pad - right_pad)
    plot_h = max(80.0, float(height) - top_pad - bottom_pad)

    sliced: List[Tuple[LoadedExternalStream, np.ndarray, np.ndarray]] = []
    y_min = float("inf")
    y_max = float("-inf")
    for st in streams:
        ts, vs = st.window_slice(center, span, max_points=1200)
        mask = (ts >= t0) & (ts <= t1)
        ts = ts[mask]
        vs = vs[mask]
        if vs.size > 0:
            y_min = min(y_min, float(np.min(vs)))
            y_max = max(y_max, float(np.max(vs)))
        sliced.append((st, ts, vs))

    if not math.isfinite(y_min) or not math.isfinite(y_max):
        y_min, y_max = -1.0, 1.0
    elif abs(y_max - y_min) <= 1e-9:
        y_min -= 1.0
        y_max += 1.0
    else:
        pad = 0.06 * (y_max - y_min)
        y_min -= pad
        y_max += pad

    def _x_of(t_val: float) -> float:
        return left_pad + ((t_val - t0) / span) * plot_w

    def _y_of(v_val: float) -> float:
        return top_pad + (1.0 - (v_val - y_min) / (y_max - y_min)) * plot_h

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left_pad}" y="24" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#0f172a">{_xml_escape(title)}</text>',
        f'<rect x="{left_pad}" y="{top_pad}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    # Shaded behavioral intervals behind traces
    for iv in intervals:
        if iv.end <= t0 or iv.start >= t1 or iv.end <= iv.start:
            continue
        ix0 = _x_of(max(t0, iv.start))
        ix1 = _x_of(min(t1, iv.end))
        svg.append(
            f'<rect x="{ix0:.1f}" y="{top_pad:.1f}" width="{max(1.5, ix1 - ix0):.1f}" height="{plot_h:.1f}" '
            f'fill="#fde68a" fill-opacity="0.32">'
            f"<title>{_xml_escape(iv.subject)} - {_xml_escape(iv.behavior)}</title></rect>"
        )

    # Trace polylines + legend
    legend_x = left_pad + plot_w
    for idx, (st, ts, vs) in enumerate(sliced):
        col = st.spec.color or "#2563eb"
        if ts.size >= 2:
            pts = " ".join(
                f"{_x_of(float(tx)):.1f},{_y_of(float(vx)):.1f}"
                for tx, vx in zip(ts, vs)
            )
            svg.append(
                f'<polyline fill="none" stroke="{_xml_escape(col)}" stroke-width="1.6" points="{pts}"/>'
            )
        elif ts.size == 1:
            svg.append(
                f'<circle cx="{_x_of(float(ts[0])):.1f}" cy="{_y_of(float(vs[0])):.1f}" r="3" fill="{_xml_escape(col)}"/>'
            )
        lx = max(left_pad + 180.0, legend_x - idx * 130.0)
        svg.append(
            f'<text x="{lx:.1f}" y="24" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="600" fill="{_xml_escape(col)}">● {_xml_escape(st.label)}</text>'
        )

    if playhead_time is not None and t0 <= float(playhead_time) <= t1:
        px = _x_of(float(playhead_time))
        svg.append(
            f'<line x1="{px:.1f}" y1="{top_pad:.1f}" x2="{px:.1f}" y2="{top_pad + plot_h:.1f}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4,3"/>'
        )

    # Axes labels
    for frac in (0.0, 0.5, 1.0):
        vy = top_pad + (1.0 - frac) * plot_h
        v_lbl = y_min + frac * (y_max - y_min)
        svg.append(
            f'<text x="{left_pad - 6:.1f}" y="{vy + 3.5:.1f}" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{v_lbl:.2f}</text>'
        )
    for ti in range(6):
        frac = ti / 5.0
        tx = left_pad + frac * plot_w
        t_lbl = t0 + frac * span
        svg.append(
            f'<text x="{tx:.1f}" y="{top_pad + plot_h + 16:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{t_lbl:.1f}s</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


def write_external_data_svg(
    streams: Sequence[LoadedExternalStream],
    output_path: Path | str,
    **kwargs: Any,
) -> Path:
    dst = Path(output_path)
    atomic_write_text(
        dst, render_external_data_svg(streams, **kwargs), encoding="utf-8"
    )
    return dst


@dataclass(frozen=True)
class ClockSyncFit:
    """Linear clock alignment mapping video timestamps to external hardware clock."""

    offset_s: float
    drift_scale: float
    drift_ppm: float
    matched_events: int
    rmse_ms: float
    max_residual_ms: float

    def video_to_external(self, video_t: np.ndarray | float) -> np.ndarray | float:
        return self.drift_scale * video_t + self.offset_s

    def external_to_video(self, external_t: np.ndarray | float) -> np.ndarray | float:
        return (external_t - self.offset_s) / self.drift_scale

    def to_dict(self) -> Dict[str, Any]:
        return {
            "offset_s": round(float(self.offset_s), 6),
            "drift_scale": round(float(self.drift_scale), 9),
            "drift_ppm": round(float(self.drift_ppm), 3),
            "matched_events": int(self.matched_events),
            "rmse_ms": round(float(self.rmse_ms), 4),
            "max_residual_ms": round(float(self.max_residual_ms), 4),
        }


def estimate_sync_offset_and_drift(
    video_event_times_s: Sequence[float],
    external_event_times_s: Sequence[float],
) -> ClockSyncFit:
    """Fit ``t_ext = drift_scale * t_vid + offset_s`` from matched LED/TTL/audio sync pulses."""
    vt = np.asarray(video_event_times_s, dtype=np.float64)
    et = np.asarray(external_event_times_s, dtype=np.float64)
    if vt.ndim != 1 or et.ndim != 1 or vt.size != et.size or vt.size == 0:
        raise ExternalDataError(
            "video_event_times_s and external_event_times_s must be non-empty 1-D sequences of equal length."
        )
    if not (np.all(np.isfinite(vt)) and np.all(np.isfinite(et))):
        raise ExternalDataError("Sync event times must all be finite.")

    if vt.size == 1 or float(np.ptp(vt)) <= 1e-9:
        offset = float(np.mean(et - vt))
        resid = (vt + offset) - et
        rmse_ms = float(np.sqrt(np.mean(resid * resid))) * 1000.0
        max_ms = float(np.max(np.abs(resid))) * 1000.0
        return ClockSyncFit(
            offset_s=offset,
            drift_scale=1.0,
            drift_ppm=0.0,
            matched_events=int(vt.size),
            rmse_ms=rmse_ms,
            max_residual_ms=max_ms,
        )

    slope, intercept = np.polyfit(vt, et, deg=1)
    slope_f = float(slope)
    intercept_f = float(intercept)
    if not math.isfinite(slope_f) or slope_f <= 0.0:
        raise ExternalDataError(
            f"Degenerate clock drift fit (slope={slope_f!r}); check pulse ordering."
        )
    pred = slope_f * vt + intercept_f
    resid = pred - et
    rmse_ms = float(np.sqrt(np.mean(resid * resid))) * 1000.0
    max_ms = float(np.max(np.abs(resid))) * 1000.0
    return ClockSyncFit(
        offset_s=intercept_f,
        drift_scale=slope_f,
        drift_ppm=(slope_f - 1.0) * 1_000_000.0,
        matched_events=int(vt.size),
        rmse_ms=rmse_ms,
        max_residual_ms=max_ms,
    )


@dataclass(frozen=True)
class SyncLedPulseReport:
    """Detected optical Sync LED pulse onsets from a video ROI and optional TTL clock fit."""

    video_path: str
    roi_xywh: Tuple[int, int, int, int]
    fps: float
    frames_sampled: int
    threshold_luminance: float
    pulse_frames: Tuple[int, ...]
    pulse_times_s: Tuple[float, ...]
    clock_fit: Optional[ClockSyncFit] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "annolid_sync_led_pulses/v1",
            "video_path": self.video_path,
            "roi_xywh": list(self.roi_xywh),
            "fps": round(float(self.fps), 4),
            "frames_sampled": int(self.frames_sampled),
            "threshold_luminance": round(float(self.threshold_luminance), 3),
            "pulse_count": len(self.pulse_times_s),
            "pulse_frames": list(self.pulse_frames),
            "pulse_times_s": [round(float(t), 6) for t in self.pulse_times_s],
            "clock_fit": self.clock_fit.to_dict()
            if self.clock_fit is not None
            else None,
        }


def extract_sync_led_pulses_from_video(
    video_path: Path | str,
    roi_xywh: Tuple[int, int, int, int],
    *,
    threshold: Optional[float] = None,
    min_refractory_frames: int = 2,
    fps_override: Optional[float] = None,
    max_frames: Optional[int] = None,
    external_ttl_times_s: Optional[Sequence[float]] = None,
) -> SyncLedPulseReport:
    """Extract rising-edge optical Sync LED pulse times from a video ROI (plus optional TTL fit)."""
    import cv2

    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")
    x, y, w, h = (int(v) for v in roi_xywh)
    if w <= 0 or h <= 0:
        raise ExternalDataError("Sync LED ROI width and height must be positive.")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise ExternalDataError(
            f"Unable to open video for LED pulse detection: {vpath}"
        )

    try:
        fps = (
            float(fps_override)
            if (fps_override is not None and float(fps_override) > 0.0)
            else float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        )
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0

        lum_vals: List[float] = []
        frame_idx = 0
        limit = (
            int(max_frames)
            if (max_frames is not None and int(max_frames) > 0)
            else None
        )
        while True:
            if limit is not None and frame_idx >= limit:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            fh, fw = frame.shape[:2]
            x0 = max(0, min(fw - 1, x))
            y0 = max(0, min(fh - 1, y))
            x1 = max(x0 + 1, min(fw, x + w))
            y1 = max(y0 + 1, min(fh, y + h))
            patch = frame[y0:y1, x0:x1]
            lum_vals.append(float(np.mean(patch)))
            frame_idx += 1
    finally:
        cap.release()

    if not lum_vals:
        raise ExternalDataError(f"Video contains no readable frames: {vpath}")

    arr = np.asarray(lum_vals, dtype=np.float64)
    if threshold is not None and math.isfinite(float(threshold)):
        thr = float(threshold)
    else:
        lo = float(np.percentile(arr, 10.0))
        hi = float(np.percentile(arr, 98.0))
        if hi - lo < 5.0:
            thr = hi + 1.0
        else:
            thr = 0.5 * (lo + hi)

    high = arr >= thr
    pulse_frames: List[int] = []
    min_gap = max(1, int(min_refractory_frames))
    last_f = -min_gap - 1
    for i in range(arr.size):
        is_rise = bool(high[i]) and (i > 0 and not bool(high[i - 1]))
        if is_rise and (i - last_f) >= min_gap:
            pulse_frames.append(i)
            last_f = i

    pulse_times = tuple(float(f) / fps for f in pulse_frames)
    fit: Optional[ClockSyncFit] = None
    if external_ttl_times_s is not None and len(pulse_times) >= 1:
        ext_list = [float(t) for t in external_ttl_times_s]
        n_match = min(len(pulse_times), len(ext_list))
        if n_match >= 1:
            fit = estimate_sync_offset_and_drift(
                pulse_times[:n_match], ext_list[:n_match]
            )

    return SyncLedPulseReport(
        video_path=str(vpath),
        roi_xywh=(x, y, w, h),
        fps=fps,
        frames_sampled=int(arr.size),
        threshold_luminance=thr,
        pulse_frames=tuple(pulse_frames),
        pulse_times_s=pulse_times,
        clock_fit=fit,
    )


def estimate_audio_pulse_sync_offset(
    signal_a: np.ndarray,
    sr_a: float,
    signal_b: np.ndarray,
    sr_b: float,
    *,
    envelope_hz: float = 200.0,
    max_lag_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Estimate lag ``offset_s`` (``t_b ≈ t_a + offset_s``) via FFT envelope cross-correlation.

    Designed for aligning camera audio claps, tone bursts, or TTL audio pulses against
    a secondary camera or electrophysiology/photometry audio channel in pure NumPy.
    """
    a = np.asarray(signal_a, dtype=np.float64).ravel()
    b = np.asarray(signal_b, dtype=np.float64).ravel()
    sra = float(sr_a)
    srb = float(sr_b)
    if a.size < 4 or b.size < 4 or sra <= 0.0 or srb <= 0.0:
        raise ExternalDataError(
            "Both audio signals must be non-empty with positive sample rates."
        )

    env_hz = max(10.0, min(float(envelope_hz), sra, srb))

    def _to_envelope(x: np.ndarray, sr: float) -> np.ndarray:
        # Compute local RMS over exact fractional bin boundaries (k * sr / env_hz)
        # so mismatched sample rates (e.g. 44.1 kHz vs 48 kHz) share identical env_hz
        # with zero clock drift and never fail on short clips.
        duration_s = float(x.size) / sr
        n_bins = max(2, int(math.floor(duration_s * env_hz)))
        if n_bins > x.size:
            # Very short signal: interpolate magnitude envelope onto exact env_hz grid
            t_src = np.arange(x.size, dtype=np.float64) / sr
            t_dst = np.linspace(0.0, max(t_src[-1], 1.0 / env_hz), n_bins)
            env = np.interp(t_dst, t_src, np.abs(x))
        else:
            edges = np.linspace(0.0, float(n_bins) * (sr / env_hz), n_bins + 1)
            starts = np.clip(np.floor(edges[:-1]).astype(np.int64), 0, x.size - 1)
            ends = np.clip(np.floor(edges[1:]).astype(np.int64), starts + 1, x.size)
            sq = x * x
            csum = np.empty(x.size + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(sq, out=csum[1:])
            counts = np.maximum(1, ends - starts)
            env = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / counts))
        env = env - float(np.mean(env))
        sd = float(np.std(env))
        return env / sd if sd > 1e-12 else env

    ea = _to_envelope(a, sra)
    eb = _to_envelope(b, srb)
    n_fft = 1 << int(math.ceil(math.log2(max(2, ea.size + eb.size - 1))))
    fa = np.fft.rfft(ea, n=n_fft)
    fb = np.fft.rfft(eb, n=n_fft)
    # Cross-correlation R[lag] = sum_n ea[n] * eb[n + lag]
    cc = np.fft.irfft(np.conj(fa) * fb, n=n_fft)
    # Re-order lags into [-(ea.size-1) .. +(eb.size-1)]
    neg_len = ea.size - 1
    pos_len = eb.size
    cc_ordered = np.concatenate([cc[n_fft - neg_len :], cc[:pos_len]])
    lags = np.arange(-neg_len, pos_len, dtype=np.int64)

    if max_lag_s is not None and float(max_lag_s) > 0.0:
        max_bins = int(round(float(max_lag_s) * env_hz))
        mask = np.abs(lags) <= max_bins
        if np.any(mask):
            cc_ordered = cc_ordered[mask]
            lags = lags[mask]

    best_i = int(np.argmax(cc_ordered))
    best_lag_bins = int(lags[best_i])
    denom = max(1e-12, float(np.linalg.norm(ea) * np.linalg.norm(eb)))
    peak_corr = float(cc_ordered[best_i]) / denom
    # Sub-bin parabolic interpolation around peak
    sub_shift = 0.0
    if 0 < best_i < cc_ordered.size - 1:
        y_l, y_c, y_r = (
            float(cc_ordered[best_i - 1]),
            float(cc_ordered[best_i]),
            float(cc_ordered[best_i + 1]),
        )
        d_parab = y_l - 2.0 * y_c + y_r
        if abs(d_parab) > 1e-12:
            sub_shift = float(np.clip(0.5 * (y_l - y_r) / d_parab, -0.5, 0.5))

    offset_s = (float(best_lag_bins) + sub_shift) / env_hz
    return {
        "schema": "annolid_audio_pulse_sync/v1",
        "offset_s": round(offset_s, 6),
        "peak_correlation": round(float(np.clip(peak_corr, -1.0, 1.0)), 6),
        "envelope_hz": round(env_hz, 3),
        "lag_bins": best_lag_bins,
    }


@dataclass(frozen=True)
class PeriEventHistogramResult:
    """Event-locked peri-event trace statistics, trial matrix, and permutation null band."""

    stream_label: str
    behavior: str
    subject: Optional[str]
    align_to: str
    n_trials: int
    zscore_baseline: bool
    baseline_window_s: Optional[Tuple[float, float]]
    bin_centers_s: np.ndarray
    mean_trace: np.ndarray
    sem_trace: np.ndarray
    trial_matrix: np.ndarray
    trial_anchor_times_s: np.ndarray
    trial_durations_s: np.ndarray
    perm_ci_low: Optional[np.ndarray]
    perm_ci_high: Optional[np.ndarray]
    significant_bins: np.ndarray
    post_auc: float
    peak_value: float
    peak_latency_s: float
    n_permutations: int
    perm_p_values: Optional[np.ndarray] = None
    perm_q_values_bh: Optional[np.ndarray] = None
    significant_bins_fdr: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        def _clean_arr(arr: Optional[np.ndarray]) -> Optional[List[Optional[float]]]:
            if arr is None:
                return None
            return [
                round(float(v), 6) if math.isfinite(float(v)) else None
                for v in arr.tolist()
            ]

        return {
            "schema": "peri_event_histogram/v1",
            "stream_label": self.stream_label,
            "behavior": self.behavior,
            "subject": self.subject,
            "align_to": self.align_to,
            "n_trials": int(self.n_trials),
            "zscore_baseline": bool(self.zscore_baseline),
            "baseline_window_s": (
                [float(self.baseline_window_s[0]), float(self.baseline_window_s[1])]
                if self.baseline_window_s is not None
                else None
            ),
            "n_permutations": int(self.n_permutations),
            "post_auc": round(float(self.post_auc), 6)
            if math.isfinite(self.post_auc)
            else None,
            "peak_value": round(float(self.peak_value), 6)
            if math.isfinite(self.peak_value)
            else None,
            "peak_latency_s": round(float(self.peak_latency_s), 6)
            if math.isfinite(self.peak_latency_s)
            else None,
            "significant_bin_count": int(np.sum(self.significant_bins)),
            "bin_centers_s": _clean_arr(self.bin_centers_s),
            "mean_trace": _clean_arr(self.mean_trace),
            "sem_trace": _clean_arr(self.sem_trace),
            "perm_ci_low": _clean_arr(self.perm_ci_low),
            "perm_ci_high": _clean_arr(self.perm_ci_high),
            "significant_bins": [bool(x) for x in self.significant_bins.tolist()],
        }


def compute_peri_event_histogram(
    stream: LoadedExternalStream,
    intervals: Iterable[BehaviorInterval],
    *,
    behavior: Optional[str] = None,
    subject: Optional[str] = None,
    align_to: str = "onset",
    pre_s: float = 5.0,
    post_s: float = 10.0,
    bin_s: float = 0.1,
    baseline_window: Optional[Tuple[float, float]] = None,
    zscore: bool = True,
    n_permutations: int = 200,
    seed: int = 0,
    clock_fit: Optional[ClockSyncFit] = None,
) -> PeriEventHistogramResult:
    """Compute Bento-style event-locked PETH with baseline z-scoring and circular-shift null CI."""
    align_norm = str(align_to or "onset").strip().lower()
    if align_norm not in {"onset", "offset"}:
        raise ExternalDataError(
            f"align_to must be 'onset' or 'offset', got {align_to!r}."
        )
    pre_v = max(0.0, float(pre_s))
    post_v = max(0.0, float(post_s))
    step_v = float(bin_s)
    if not math.isfinite(step_v) or step_v <= 0.0:
        raise ExternalDataError(f"bin_s must be positive, got {bin_s!r}.")
    if pre_v + post_v <= 0.0:
        raise ExternalDataError("PETH window pre_s + post_s must be positive.")

    beh_filter = str(behavior).strip().lower() if behavior else None
    subj_filter = str(subject).strip().lower() if subject else None

    matched: List[BehaviorInterval] = []
    for iv in intervals:
        if beh_filter is not None and str(iv.behavior).strip().lower() != beh_filter:
            continue
        if subj_filter is not None and str(iv.subject).strip().lower() != subj_filter:
            continue
        matched.append(iv)

    if not matched:
        raise ExternalDataError(
            f"No behavior events matched filter (behavior={behavior!r}, subject={subject!r})."
        )

    eff_beh = behavior or (
        matched[0].behavior
        if len({iv.behavior for iv in matched}) == 1
        else "all_behaviors"
    )
    if clock_fit is not None:
        eff_t = np.asarray(
            clock_fit.external_to_video(stream.times_raw), dtype=np.float64
        )
    else:
        eff_t = stream.times_raw + float(stream.spec.time_offset_s)
    vals = np.asarray(stream.values, dtype=np.float64)
    if eff_t.size < 2:
        raise ExternalDataError("External stream requires at least 2 samples for PETH.")

    # Ensure ascending order for np.interp
    order = np.argsort(eff_t, kind="mergesort")
    eff_t = eff_t[order]
    vals = vals[order]
    t_min, t_max = float(eff_t[0]), float(eff_t[-1])

    n_bins = max(2, int(round((pre_v + post_v) / step_v)) + 1)
    bin_centers = np.linspace(-pre_v, post_v, n_bins, dtype=np.float64)

    if baseline_window is not None:
        b0, b1 = float(baseline_window[0]), float(baseline_window[1])
    elif pre_v > 0.0:
        b0, b1 = -pre_v, 0.0
    else:
        b0, b1 = float(bin_centers[0]), float(bin_centers[min(2, n_bins - 1)])
    base_mask = (bin_centers >= min(b0, b1)) & (bin_centers <= max(b0, b1))
    if not np.any(base_mask):
        base_mask[0] = True

    global_std = float(np.nanstd(vals))
    if not math.isfinite(global_std) or global_std <= 1e-12:
        global_std = 1.0

    anchors = np.array(
        [float(iv.start if align_norm == "onset" else iv.end) for iv in matched],
        dtype=np.float64,
    )
    durations = np.array(
        [max(0.0, float(iv.end) - float(iv.start)) for iv in matched],
        dtype=np.float64,
    )

    def _extract_matrix(signal_vals: np.ndarray) -> np.ndarray:
        mat = np.full((anchors.size, n_bins), np.nan, dtype=np.float64)
        for idx, anchor in enumerate(anchors.tolist()):
            q_t = anchor + bin_centers
            in_range = (q_t >= t_min) & (q_t <= t_max)
            if not np.any(in_range):
                continue
            sampled = np.interp(q_t[in_range], eff_t, signal_vals)
            row = np.full(n_bins, np.nan, dtype=np.float64)
            row[in_range] = sampled
            if zscore:
                b_vals = row[base_mask]
                b_finite = b_vals[np.isfinite(b_vals)]
                if b_finite.size >= 1:
                    mu = float(np.mean(b_finite))
                    sd = float(np.std(b_finite, ddof=1)) if b_finite.size >= 2 else 0.0
                    if not math.isfinite(sd) or sd <= 1e-9:
                        sd = global_std
                    row = (row - mu) / sd
            mat[idx] = row
        return mat

    trial_mat = _extract_matrix(vals)
    valid_rows = np.any(np.isfinite(trial_mat), axis=1)
    if not np.any(valid_rows):
        raise ExternalDataError(
            "None of the matched behavior events overlap the external stream time range."
        )
    trial_mat = trial_mat[valid_rows]
    anchors = anchors[valid_rows]
    durations = durations[valid_rows]
    n_trials = int(trial_mat.shape[0])

    # Sort trials by bout duration ascending for readable heatmap visualization
    sort_idx = np.argsort(durations, kind="mergesort")
    trial_mat = trial_mat[sort_idx]
    anchors = anchors[sort_idx]
    durations = durations[sort_idx]

    finite_mask = np.isfinite(trial_mat)
    counts = np.sum(finite_mask, axis=0)
    safe_vals = np.where(finite_mask, trial_mat, 0.0)
    mean_trace = np.where(
        counts > 0, np.sum(safe_vals, axis=0) / np.maximum(counts, 1), np.nan
    )
    centered = np.where(
        finite_mask, trial_mat - np.where(counts > 0, mean_trace, 0.0)[None, :], 0.0
    )
    std_trace = np.where(
        counts >= 2,
        np.sqrt(np.sum(centered * centered, axis=0) / np.maximum(counts - 1, 1)),
        0.0,
    )
    sem_trace = np.where(counts >= 2, std_trace / np.sqrt(np.maximum(counts, 1)), 0.0)

    # Circular-shift permutation null envelope (preserves signal autocorrelation)
    n_perm = max(0, int(n_permutations))
    perm_low: Optional[np.ndarray] = None
    perm_high: Optional[np.ndarray] = None
    perm_p_values: Optional[np.ndarray] = None
    perm_q_values_bh: Optional[np.ndarray] = None
    sig_bins = np.zeros(n_bins, dtype=bool)
    sig_bins_fdr: Optional[np.ndarray] = None
    if n_perm >= 10 and vals.size >= 4:
        from annolid.behavior.stats import benjamini_hochberg

        rng = np.random.default_rng(int(seed))
        null_means = np.full((n_perm, n_bins), np.nan, dtype=np.float64)
        min_shift = max(1, vals.size // 20)
        max_shift = max(min_shift + 1, vals.size - min_shift)
        for pi in range(n_perm):
            shift = int(rng.integers(min_shift, max_shift))
            rolled = np.roll(vals, shift)
            p_mat = _extract_matrix(rolled)
            p_fin = np.isfinite(p_mat)
            p_cnt = np.sum(p_fin, axis=0)
            p_sum = np.sum(np.where(p_fin, p_mat, 0.0), axis=0)
            null_means[pi] = np.where(p_cnt > 0, p_sum / np.maximum(p_cnt, 1), np.nan)
        perm_low = np.full(n_bins, np.nan, dtype=np.float64)
        perm_high = np.full(n_bins, np.nan, dtype=np.float64)
        perm_p_values = np.full(n_bins, np.nan, dtype=np.float64)
        perm_q_values_bh = np.full(n_bins, np.nan, dtype=np.float64)
        valid_cols = np.any(np.isfinite(null_means), axis=0)
        if np.any(valid_cols):
            perm_low[valid_cols] = np.nanpercentile(
                null_means[:, valid_cols], 2.5, axis=0
            )
            perm_high[valid_cols] = np.nanpercentile(
                null_means[:, valid_cols], 97.5, axis=0
            )
            tested_indices: List[int] = []
            raw_p_list: List[float] = []
            for bi in range(n_bins):
                if not valid_cols[bi] or not math.isfinite(float(mean_trace[bi])):
                    continue
                col_null = null_means[:, bi]
                col_null = col_null[np.isfinite(col_null)]
                if col_null.size == 0:
                    continue
                null_center = float(np.mean(col_null))
                obs_dev = abs(float(mean_trace[bi]) - null_center)
                exceed = int(np.sum(np.abs(col_null - null_center) >= obs_dev - 1e-12))
                p_emp = float(exceed + 1) / float(col_null.size + 1)
                perm_p_values[bi] = p_emp
                tested_indices.append(bi)
                raw_p_list.append(p_emp)
            if tested_indices:
                q_vals = benjamini_hochberg(raw_p_list)
                for bi, qv in zip(tested_indices, q_vals):
                    perm_q_values_bh[bi] = float(qv)
        sig_bins = (
            np.isfinite(mean_trace)
            & np.isfinite(perm_low)
            & np.isfinite(perm_high)
            & ((mean_trace > perm_high) | (mean_trace < perm_low))
        )
        sig_bins_fdr = np.isfinite(perm_q_values_bh) & (perm_q_values_bh < 0.05)

    post_mask = (bin_centers >= 0.0) & np.isfinite(mean_trace)
    if np.any(post_mask):
        post_t = bin_centers[post_mask]
        post_y = mean_trace[post_mask]
        post_auc = (
            float(np.trapezoid(post_y, post_t))
            if hasattr(np, "trapezoid")
            else float(np.trapz(post_y, post_t))
        )
        peak_i = int(np.argmax(np.abs(post_y)))
        peak_val = float(post_y[peak_i])
        peak_lat = float(post_t[peak_i])
    else:
        post_auc = 0.0
        peak_val = 0.0
        peak_lat = 0.0

    return PeriEventHistogramResult(
        stream_label=stream.label,
        behavior=str(eff_beh),
        subject=subject,
        align_to=align_norm,
        n_trials=n_trials,
        zscore_baseline=bool(zscore),
        baseline_window_s=(b0, b1) if zscore else None,
        bin_centers_s=bin_centers,
        mean_trace=mean_trace,
        sem_trace=sem_trace,
        trial_matrix=trial_mat,
        trial_anchor_times_s=anchors,
        trial_durations_s=durations,
        perm_ci_low=perm_low,
        perm_ci_high=perm_high,
        significant_bins=sig_bins,
        post_auc=post_auc,
        peak_value=peak_val,
        peak_latency_s=peak_lat,
        n_permutations=n_perm,
        perm_p_values=perm_p_values,
        perm_q_values_bh=perm_q_values_bh,
        significant_bins_fdr=sig_bins_fdr,
    )


def _diverging_heat_color(norm_val: float) -> str:
    """Map normalized value in [-1, 1] to a clean blue -> white -> red hex color."""
    v = max(-1.0, min(1.0, float(norm_val)))
    if v >= 0.0:
        r = int(round(255 - 35 * v))
        g = int(round(255 - 217 * v))
        b = int(round(255 - 217 * v))
    else:
        u = -v
        r = int(round(255 - 218 * u))
        g = int(round(255 - 156 * u))
        b = int(round(255 - 20 * u))
    return f"#{r:02x}{g:02x}{b:02x}"


def render_peth_svg(
    result: PeriEventHistogramResult,
    *,
    title: Optional[str] = None,
    width: int = 920,
    height: int = 440,
) -> str:
    """Render a deterministic dual-panel SVG (trial heatmap + mean ± SEM & permutation band)."""
    t = result.bin_centers_s
    y = result.mean_trace
    sem = result.sem_trace
    t0, t1 = float(t[0]), float(t[-1])
    span = max(1e-6, t1 - t0)

    left_pad = 64.0
    right_pad = 24.0
    top_pad = 44.0
    gap = 28.0
    bottom_pad = 38.0
    plot_w = max(120.0, float(width) - left_pad - right_pad)
    avail_h = max(160.0, float(height) - top_pad - gap - bottom_pad)
    heat_h = avail_h * 0.44
    trace_top = top_pad + heat_h + gap
    trace_h = avail_h - heat_h

    def _x_of(tv: float) -> float:
        return left_pad + ((tv - t0) / span) * plot_w

    finite_y = y[np.isfinite(y)]
    y_candidates = [finite_y]
    if finite_y.size > 0:
        y_candidates.append((y + sem)[np.isfinite(y + sem)])
        y_candidates.append((y - sem)[np.isfinite(y - sem)])
    if result.perm_ci_low is not None:
        y_candidates.append(result.perm_ci_low[np.isfinite(result.perm_ci_low)])
    if result.perm_ci_high is not None:
        y_candidates.append(result.perm_ci_high[np.isfinite(result.perm_ci_high)])
    non_empty = [arr for arr in y_candidates if arr.size > 0]
    if non_empty:
        all_y = np.concatenate(non_empty)
        y_min = float(np.min(all_y))
        y_max = float(np.max(all_y))
    else:
        y_min, y_max = -1.0, 1.0
    if abs(y_max - y_min) <= 1e-9:
        y_min -= 1.0
        y_max += 1.0
    pad_y = 0.08 * (y_max - y_min)
    y_min -= pad_y
    y_max += pad_y

    def _y_of(yv: float) -> float:
        return trace_top + (1.0 - (yv - y_min) / (y_max - y_min)) * trace_h

    hdr = (
        title
        or f"PETH: {result.stream_label} aligned to {result.behavior} ({result.align_to}, n={result.n_trials})"
    )
    unit_lbl = "z-score" if result.zscore_baseline else "value"

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left_pad:.1f}" y="24" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="600" fill="#0f172a">{_xml_escape(hdr)}</text>',
        f'<text x="{left_pad + plot_w:.1f}" y="24" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#475569">Post AUC: {result.post_auc:.2f} · Peak: {result.peak_value:.2f} @ {result.peak_latency_s:.2f}s</text>',
        f'<rect x="{left_pad:.1f}" y="{top_pad:.1f}" width="{plot_w:.1f}" height="{heat_h:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]

    # Top panel: trial-by-trial heatmap (downsample columns if >150 bins for crisp SVG size)
    mat = result.trial_matrix
    n_rows, n_cols = mat.shape
    finite_mat = mat[np.isfinite(mat)]
    v_abs = float(np.percentile(np.abs(finite_mat), 98)) if finite_mat.size > 0 else 1.0
    v_abs = max(v_abs, 1e-6)
    col_step = max(1, n_cols // 140)
    row_h = heat_h / max(1, n_rows)
    col_indices = list(range(0, n_cols, col_step))
    cell_w = plot_w / max(1, len(col_indices))
    for r_idx in range(n_rows):
        ry = top_pad + r_idx * row_h
        for c_pos, c_idx in enumerate(col_indices):
            val = mat[r_idx, c_idx]
            if not math.isfinite(float(val)):
                continue
            col_hex = _diverging_heat_color(float(val) / v_abs)
            rx = left_pad + c_pos * cell_w
            svg.append(
                f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{cell_w + 0.5:.1f}" height="{row_h + 0.4:.1f}" fill="{col_hex}"/>'
            )
        # Overlay bout duration tick marker on heatmap row (onset -> +dur, offset -> -dur)
        if r_idx < result.trial_durations_s.size:
            dur_r = float(result.trial_durations_s[r_idx])
            mark_t = dur_r if result.align_to == "onset" else -dur_r
            if t0 <= mark_t <= t1 and dur_r > 0.0:
                mx = _x_of(mark_t)
                svg.append(
                    f'<line x1="{mx:.1f}" y1="{ry:.1f}" x2="{mx:.1f}" y2="{ry + row_h:.1f}" '
                    f'stroke="#0f172a" stroke-width="1.4" opacity="0.85"/>'
                )

    svg.append(
        f'<text x="{left_pad - 6:.1f}" y="{top_pad + heat_h * 0.5:.1f}" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">Trials ({n_rows})</text>'
    )

    # Bottom panel: mean ± SEM and permutation null band
    svg.append(
        f'<rect x="{left_pad:.1f}" y="{trace_top:.1f}" width="{plot_w:.1f}" height="{trace_h:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>'
    )
    if y_min <= 0.0 <= y_max:
        z_y = _y_of(0.0)
        svg.append(
            f'<line x1="{left_pad:.1f}" y1="{z_y:.1f}" x2="{left_pad + plot_w:.1f}" y2="{z_y:.1f}" stroke="#cbd5e1" stroke-width="1"/>'
        )

    if result.perm_ci_low is not None and result.perm_ci_high is not None:
        p_valid = np.isfinite(result.perm_ci_low) & np.isfinite(result.perm_ci_high)
        if np.sum(p_valid) >= 2:
            ts_p = t[p_valid]
            hi_p = result.perm_ci_high[p_valid]
            lo_p = result.perm_ci_low[p_valid]
            poly_pts = " ".join(
                [
                    f"{_x_of(float(tx)):.1f},{_y_of(float(vy)):.1f}"
                    for tx, vy in zip(ts_p, hi_p)
                ]
                + [
                    f"{_x_of(float(tx)):.1f},{_y_of(float(vy)):.1f}"
                    for tx, vy in zip(ts_p[::-1], lo_p[::-1])
                ]
            )
            svg.append(
                f'<polygon points="{poly_pts}" fill="#94a3b8" fill-opacity="0.22"/>'
            )

    valid_m = np.isfinite(y)
    if np.sum(valid_m) >= 2:
        ts_m = t[valid_m]
        ys_m = y[valid_m]
        sems_m = np.where(np.isfinite(sem[valid_m]), sem[valid_m], 0.0)
        ribbon_pts = " ".join(
            [
                f"{_x_of(float(tx)):.1f},{_y_of(float(vy + sv)):.1f}"
                for tx, vy, sv in zip(ts_m, ys_m, sems_m)
            ]
            + [
                f"{_x_of(float(tx)):.1f},{_y_of(float(vy - sv)):.1f}"
                for tx, vy, sv in zip(ts_m[::-1], ys_m[::-1], sems_m[::-1])
            ]
        )
        svg.append(
            f'<polygon points="{ribbon_pts}" fill="#2563eb" fill-opacity="0.24"/>'
        )
        line_pts = " ".join(
            f"{_x_of(float(tx)):.1f},{_y_of(float(vy)):.1f}"
            for tx, vy in zip(ts_m, ys_m)
        )
        svg.append(
            f'<polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="{line_pts}"/>'
        )

    # Highlight statistically significant time bins above the trace
    if np.any(result.significant_bins):
        bin_w = plot_w / max(1, t.size)
        for idx in np.flatnonzero(result.significant_bins).tolist():
            sx = _x_of(float(t[idx])) - bin_w * 0.5
            svg.append(
                f'<rect x="{max(left_pad, sx):.1f}" y="{trace_top + 2.0:.1f}" width="{max(2.0, bin_w):.1f}" height="4.0" fill="#dc2626"/>'
            )

    # Event alignment line at t = 0
    if t0 <= 0.0 <= t1:
        x0 = _x_of(0.0)
        svg.append(
            f'<line x1="{x0:.1f}" y1="{top_pad:.1f}" x2="{x0:.1f}" y2="{top_pad + heat_h:.1f}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="4,3"/>'
        )
        svg.append(
            f'<line x1="{x0:.1f}" y1="{trace_top:.1f}" x2="{x0:.1f}" y2="{trace_top + trace_h:.1f}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="4,3"/>'
        )

    # Axis ticks
    for frac in (0.0, 0.5, 1.0):
        vy = trace_top + (1.0 - frac) * trace_h
        v_lbl = y_min + frac * (y_max - y_min)
        svg.append(
            f'<text x="{left_pad - 6:.1f}" y="{vy + 3.5:.1f}" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{v_lbl:.2f}</text>'
        )
    svg.append(
        f'<text x="14" y="{trace_top + trace_h * 0.5:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{_xml_escape(unit_lbl)}</text>'
    )
    for ti in range(6):
        frac = ti / 5.0
        tx = left_pad + frac * plot_w
        t_lbl = t0 + frac * span
        svg.append(
            f'<text x="{tx:.1f}" y="{trace_top + trace_h + 16:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">{t_lbl:+.1f}s</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


def write_peth_svg(
    result: PeriEventHistogramResult,
    output_path: Path | str,
    **kwargs: Any,
) -> Path:
    dst = Path(output_path)
    atomic_write_text(dst, render_peth_svg(result, **kwargs), encoding="utf-8")
    return dst


def write_peth_csv(
    result: PeriEventHistogramResult,
    output_path: Path | str,
) -> Path:
    """Export PETH time bins, mean, SEM, permutation CI bounds, and significance flags to CSV."""
    import io as _io

    buf = _io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "time_from_event_s",
            "mean",
            "sem",
            "perm_ci_low",
            "perm_ci_high",
            "significant",
        ]
    )
    for idx in range(result.bin_centers_s.size):
        t_v = float(result.bin_centers_s[idx])
        m_v = float(result.mean_trace[idx])
        s_v = float(result.sem_trace[idx])
        lo_v = (
            float(result.perm_ci_low[idx])
            if result.perm_ci_low is not None
            else math.nan
        )
        hi_v = (
            float(result.perm_ci_high[idx])
            if result.perm_ci_high is not None
            else math.nan
        )
        writer.writerow(
            [
                f"{t_v:.4f}",
                f"{m_v:.6f}" if math.isfinite(m_v) else "",
                f"{s_v:.6f}" if math.isfinite(s_v) else "",
                f"{lo_v:.6f}" if math.isfinite(lo_v) else "",
                f"{hi_v:.6f}" if math.isfinite(hi_v) else "",
                int(bool(result.significant_bins[idx])),
            ]
        )
    dst = Path(output_path)
    atomic_write_text(dst, buf.getvalue(), encoding="utf-8")
    return dst
