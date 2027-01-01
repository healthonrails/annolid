from __future__ import annotations

import difflib
import json
import math
import re
from abc import ABC, abstractmethod
from typing import Any, ClassVar

_INT_STR_RE = re.compile(r"^[+-]?\d+$")


class FunctionTool(ABC):
    """Nanobot-style function tool contract."""

    _TYPE_MAP: ClassVar[dict[str, Any]] = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    def aliases(self) -> tuple[str, ...]:
        """Optional legacy/compatibility aliases resolved by FunctionToolRegistry."""
        return ()

    @property
    def read_only(self) -> bool:
        """Whether this tool is side-effect-free and safe for parallel execution."""
        return False

    @property
    def destructive(self) -> bool:
        """Whether this tool performs destructive or irreversible actions requiring approval."""
        return False

    @property
    @abstractmethod
    def description(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    async def execute(self, **kwargs: Any) -> str:
        raise NotImplementedError

    def coerce_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Losslessly normalize common LLM argument quirks guided by the tool schema."""
        if not isinstance(params, dict):
            return params
        schema = self.parameters or {}
        if schema.get("type", "object") != "object":
            return dict(params)
        coerced = self._coerce_value(params, {**schema, "type": "object"})
        return coerced if isinstance(coerced, dict) else dict(params)

    @classmethod
    def _allows_null(cls, schema: dict[str, Any]) -> bool:
        t = schema.get("type")
        if t == "null":
            return True
        if isinstance(t, list) and "null" in t:
            return True
        for combiner in ("oneOf", "anyOf"):
            variants = schema.get(combiner)
            if isinstance(variants, list) and any(
                isinstance(v, dict) and cls._allows_null(v) for v in variants
            ):
                return True
        return False

    def _coerce_value(self, val: Any, schema: dict[str, Any]) -> Any:
        if not isinstance(schema, dict):
            return val
        for combiner in ("oneOf", "anyOf"):
            variants = schema.get(combiner)
            if isinstance(variants, list) and variants:
                # If already valid for any branch, leave untouched.
                for branch in variants:
                    if isinstance(branch, dict) and not self._validate(val, branch, ""):
                        return val
                for branch in variants:
                    if not isinstance(branch, dict):
                        continue
                    candidate = self._coerce_value(val, branch)
                    if not self._validate(candidate, branch, ""):
                        return candidate
                return val

        t = schema.get("type")
        target_types: list[str]
        if isinstance(t, list):
            target_types = [str(item) for item in t if isinstance(item, str)]
        elif isinstance(t, str):
            target_types = [t]
        else:
            target_types = []

        if val is None:
            return None

        if "boolean" in target_types and isinstance(val, str):
            low = val.strip().lower()
            if low in {"true", "yes", "1"}:
                return True
            if low in {"false", "no", "0"}:
                return False

        if "integer" in target_types and not isinstance(val, bool):
            if isinstance(val, str):
                s = val.strip()
                if _INT_STR_RE.match(s):
                    return int(s)
            elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
                return int(val)

        if "number" in target_types and not isinstance(val, bool):
            if isinstance(val, str):
                s = val.strip()
                if s:
                    try:
                        parsed_num = float(s)
                        if math.isfinite(parsed_num):
                            return parsed_num
                    except ValueError:
                        pass

        if "array" in target_types and isinstance(val, str):
            s = val.strip()
            if s.startswith("[") and s.endswith("]"):
                try:
                    parsed_list = json.loads(s)
                    if isinstance(parsed_list, list):
                        val = parsed_list
                except (ValueError, TypeError):
                    pass

        if "object" in target_types and isinstance(val, str):
            s = val.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed_obj = json.loads(s)
                    if isinstance(parsed_obj, dict):
                        val = parsed_obj
                except (ValueError, TypeError):
                    pass

        if "object" in target_types and isinstance(val, dict):
            props = schema.get("properties", {})
            if not isinstance(props, dict):
                props = {}
            required = set(schema.get("required", []) or ())
            out: dict[str, Any] = {}
            for key, item_val in val.items():
                prop_schema = props.get(key)
                if isinstance(prop_schema, dict):
                    # Drop explicit null on optional non-nullable parameters (frequent LLM habit).
                    if (
                        item_val is None
                        and key not in required
                        and not self._allows_null(prop_schema)
                    ):
                        continue
                    out[key] = self._coerce_value(item_val, prop_schema)
                else:
                    out[key] = item_val
            return out

        if "array" in target_types and isinstance(val, list):
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                return [self._coerce_value(item, item_schema) for item in val]
            return list(val)

        return val

    def validate_params(self, params: dict[str, Any]) -> list[str]:
        if not isinstance(params, dict):
            return [f"parameters must be an object, got {type(params).__name__}"]
        schema = self.parameters or {}
        if schema.get("type", "object") != "object":
            raise ValueError(f"Schema must be object type, got {schema.get('type')!r}")
        return self._validate(params, {**schema, "type": "object"}, "")

    def format_schema_hint(self, invalid_keys: list[str] | None = None) -> str:
        """Build a concise parameter hint to help models self-correct invalid tool calls."""
        schema = self.parameters or {}
        props = schema.get("properties", {})
        if not isinstance(props, dict) or not props:
            return ""
        required = list(schema.get("required", []) or ())
        prop_names = list(props.keys())
        hints: list[str] = []
        if invalid_keys:
            suggestions: list[str] = []
            for bad in invalid_keys[:3]:
                matches = difflib.get_close_matches(
                    str(bad), prop_names, n=2, cutoff=0.5
                )
                if matches:
                    suggestions.append(f"{bad!r} -> {matches[0]!r}")
            if suggestions:
                hints.append("Did you mean: " + ", ".join(suggestions))
        if required:
            hints.append("required=[" + ", ".join(required[:8]) + "]")
        optional = [k for k in prop_names if k not in required]
        if optional:
            suffix = ", ..." if len(optional) > 10 else ""
            hints.append("optional=[" + ", ".join(optional[:10]) + suffix + "]")
        return " (" + "; ".join(hints) + ")" if hints else ""

    def _validate(self, val: Any, schema: dict[str, Any], path: str) -> list[str]:
        label = path or "parameter"
        all_of = schema.get("allOf")
        if isinstance(all_of, list) and all_of:
            combined_errors: list[str] = []
            for branch in all_of:
                if isinstance(branch, dict):
                    combined_errors.extend(self._validate(val, branch, path))
            if combined_errors:
                return combined_errors
        for combiner in ("oneOf", "anyOf"):
            variants = schema.get(combiner)
            if isinstance(variants, list) and variants:
                branch_results = [
                    self._validate(val, branch, path)
                    for branch in variants
                    if isinstance(branch, dict)
                ]
                matching = sum(1 for errs in branch_results if not errs)
                if combiner == "anyOf" and matching == 0:
                    return [f"{label} did not match any allowed schema variant"]
                if combiner == "oneOf" and matching == 0:
                    return [f"{label} did not match any allowed schema variant"]
        if "const" in schema and val != schema["const"]:
            return [f"{label} must equal {schema['const']!r}"]

        t = schema.get("type")
        if isinstance(t, list):
            allowed_types = [str(item) for item in t if isinstance(item, str)]
            if val is None:
                if "null" in allowed_types:
                    return []
                return [f"{label} should be one of {allowed_types}"]
            matched_type: str | None = None
            for candidate in allowed_types:
                if candidate == "null":
                    continue
                if candidate in ("integer", "number") and isinstance(val, bool):
                    continue
                expected = self._TYPE_MAP.get(candidate)
                if expected is not None and isinstance(val, expected):
                    matched_type = candidate
                    break
            if matched_type is None:
                return [f"{label} should be one of {allowed_types}"]
            t = matched_type
        if t == "null":
            return [] if val is None else [f"{label} should be null"]
        if t in ("integer", "number") and isinstance(val, bool):
            return [f"{label} should be {t}"]
        if (
            isinstance(t, str)
            and t in self._TYPE_MAP
            and not isinstance(val, self._TYPE_MAP[t])
        ):
            return [f"{label} should be {t}"]

        errors: list[str] = []
        if "enum" in schema and val not in schema["enum"]:
            errors.append(f"{label} must be one of {schema['enum']}")
        if t in ("integer", "number"):
            if isinstance(val, float) and not math.isfinite(val):
                errors.append(f"{label} must be a finite number")
            else:
                if "minimum" in schema and val < schema["minimum"]:
                    errors.append(f"{label} must be >= {schema['minimum']}")
                if "exclusiveMinimum" in schema and val <= schema["exclusiveMinimum"]:
                    errors.append(f"{label} must be > {schema['exclusiveMinimum']}")
                if "maximum" in schema and val > schema["maximum"]:
                    errors.append(f"{label} must be <= {schema['maximum']}")
                if "exclusiveMaximum" in schema and val >= schema["exclusiveMaximum"]:
                    errors.append(f"{label} must be < {schema['exclusiveMaximum']}")
        if t == "string":
            if "minLength" in schema and len(val) < schema["minLength"]:
                errors.append(f"{label} must be at least {schema['minLength']} chars")
            if "maxLength" in schema and len(val) > schema["maxLength"]:
                errors.append(f"{label} must be at most {schema['maxLength']} chars")
            pattern = schema.get("pattern")
            if isinstance(pattern, str) and pattern:
                try:
                    if re.search(pattern, val) is None:
                        errors.append(f"{label} must match pattern {pattern!r}")
                except re.error:
                    pass
        if t == "object":
            props = schema.get("properties", {})
            if not isinstance(props, dict):
                props = {}
            pattern_props = schema.get("patternProperties")
            if not isinstance(pattern_props, dict):
                pattern_props = {}
            additional_props = schema.get("additionalProperties", True)
            for key in schema.get("required", []):
                if key not in val:
                    errors.append(
                        f"missing required {path + '.' + key if path else key}"
                    )
            for key, value in val.items():
                child_path = path + "." + key if path else key
                if key in props:
                    errors.extend(self._validate(value, props[key], child_path))
                    continue
                matched_pattern = False
                for prop_pattern, prop_schema in pattern_props.items():
                    if not isinstance(prop_pattern, str) or not isinstance(
                        prop_schema, dict
                    ):
                        continue
                    try:
                        if re.search(prop_pattern, str(key)) is not None:
                            matched_pattern = True
                            errors.extend(
                                self._validate(value, prop_schema, child_path)
                            )
                    except re.error:
                        continue
                if matched_pattern:
                    continue
                if additional_props is False:
                    errors.append(f"unexpected parameter {child_path}")
                elif isinstance(additional_props, dict):
                    errors.extend(self._validate(value, additional_props, child_path))
        if t == "array":
            if "minItems" in schema and len(val) < schema["minItems"]:
                errors.append(
                    f"{label} must contain at least {schema['minItems']} items"
                )
            if "maxItems" in schema and len(val) > schema["maxItems"]:
                errors.append(
                    f"{label} must contain at most {schema['maxItems']} items"
                )
            if schema.get("uniqueItems") is True:
                seen_items: set[str] = set()
                for item in val:
                    try:
                        fingerprint = json.dumps(item, sort_keys=True, default=repr)
                    except Exception:
                        fingerprint = repr(item)
                    if fingerprint in seen_items:
                        errors.append(f"{label} items must be unique")
                        break
                    seen_items.add(fingerprint)
            if "items" in schema and isinstance(schema["items"], dict):
                for i, item in enumerate(val):
                    idx_path = f"{path}[{i}]" if path else f"[{i}]"
                    errors.extend(self._validate(item, schema["items"], idx_path))
        return errors

    def to_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
