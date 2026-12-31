"""Pure-stdlib numeric coercion and UTC ISO-8601 timestamp helpers.

Dependency invariant:
    Uses only the Python standard library so core, CLI, Colab, Sim2Real,
    service, postprocessing, and GUI modules can share consistent parsing and
    timestamp helpers without pulling in ``numpy``, ``cv2``, or ML extras.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, TypeVar, overload

__all__ = [
    "safe_float",
    "safe_int",
    "utc_now_iso",
]

_T = TypeVar("_T")


@overload
def safe_float(
    value: Any,
    default: None = None,
    *,
    finite_only: bool = True,
    reject_bool: bool = True,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None: ...


@overload
def safe_float(
    value: Any,
    default: _T,
    *,
    finite_only: bool = True,
    reject_bool: bool = True,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | _T: ...


def safe_float(
    value: Any,
    default: _T = None,  # type: ignore[assignment]
    *,
    finite_only: bool = True,
    reject_bool: bool = True,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | _T:
    """Coerce ``value`` to a ``float``, returning ``default`` on invalid inputs.

    By default rejects ``None``, booleans, blank/``"N/A"`` strings, and
    non-finite values (``NaN`` / ``±Inf``). When ``min_value`` or ``max_value``
    is provided, successfully parsed values are clamped to that inclusive bound.
    """
    if value is None or (reject_bool and isinstance(value, bool)):
        return default
    if isinstance(value, str):
        text = value.strip()
        if not text or text.upper() == "N/A":
            return default
        candidate: Any = text
    else:
        candidate = value
    try:
        parsed = float(candidate)
    except (TypeError, ValueError, OverflowError):
        return default
    if finite_only and not math.isfinite(parsed):
        return default
    if min_value is not None:
        parsed = max(float(min_value), parsed)
    if max_value is not None:
        parsed = min(float(max_value), parsed)
    return parsed


@overload
def safe_int(
    value: Any,
    default: None = None,
    *,
    allow_float_str: bool = False,
    reject_bool: bool = True,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int | None: ...


@overload
def safe_int(
    value: Any,
    default: _T,
    *,
    allow_float_str: bool = False,
    reject_bool: bool = True,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int | _T: ...


def safe_int(
    value: Any,
    default: _T = None,  # type: ignore[assignment]
    *,
    allow_float_str: bool = False,
    reject_bool: bool = True,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int | _T:
    """Coerce ``value`` to an ``int``, returning ``default`` on invalid inputs.

    By default rejects ``None``, booleans, blank/``"N/A"`` strings, and
    non-finite floats. Set ``allow_float_str=True`` when numeric strings such
    as ``"12.0"`` should be truncated via ``int(float(value))``.
    """
    if value is None or (reject_bool and isinstance(value, bool)):
        return default
    if isinstance(value, float):
        if not math.isfinite(value):
            return default
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text or text.upper() == "N/A":
            return default
        try:
            parsed = int(text)
        except ValueError:
            if not allow_float_str:
                return default
            as_float = safe_float(text, None, finite_only=True, reject_bool=reject_bool)
            if as_float is None:
                return default
            parsed = int(as_float)
    else:
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError):
            if not allow_float_str:
                return default
            as_float = safe_float(
                value, None, finite_only=True, reject_bool=reject_bool
            )
            if as_float is None:
                return default
            parsed = int(as_float)
    if min_value is not None:
        parsed = max(int(min_value), parsed)
    if max_value is not None:
        parsed = min(int(max_value), parsed)
    return parsed


def utc_now_iso(*, timespec: str = "auto") -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec=timespec)
