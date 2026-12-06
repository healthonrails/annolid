"""Pure-Python zone occupancy policy helpers for Zone Studio (no pandas dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class PolicyModeSpec:
    key: str
    description: str
    requires_zones: bool = True


POLICY_MODE_SPECS: tuple[PolicyModeSpec, ...] = (
    PolicyModeSpec(
        key="force_one",
        description="Set the first listed zone to 1 and clear all other zones in the same group.",
    ),
    PolicyModeSpec(
        key="preserve_if_inside",
        description="Keep raw membership for listed zones when inside; clear all other zones in the group.",
    ),
    PolicyModeSpec(
        key="allow_only",
        description="Allow listed zones to keep raw membership and force every other zone in the group to 0.",
    ),
    PolicyModeSpec(
        key="prefer",
        description="When multiple zones in the group are active, keep only the first active listed zone.",
    ),
    PolicyModeSpec(
        key="force_all",
        description="Force every listed zone to 1 for matching frames (leaves other zones unchanged).",
    ),
    PolicyModeSpec(
        key="deny",
        description="Force every listed zone to 0 for matching frames (leaves other zones unchanged).",
    ),
)

POLICY_MODE_MAP: dict[str, PolicyModeSpec] = {
    spec.key: spec for spec in POLICY_MODE_SPECS
}


def policy_mode_description(mode: str) -> str:
    spec = POLICY_MODE_MAP.get(str(mode or "").strip().lower())
    if spec is None:
        return "Choose how this rule modifies zone membership columns during export."
    return spec.description


def _parse_optional_frame(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def flatten_policy_payload(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten nested or flat policy JSON into normalized per-rule dicts for the UI table."""
    rows: list[dict[str, Any]] = []
    blocks = payload.get("instance_policies", payload.get("rules", []))
    if isinstance(blocks, Mapping):
        blocks = [blocks]
    for block in list(blocks or []):
        if not isinstance(block, Mapping):
            continue
        nested = block.get("rules")
        rules = list(nested or [block])
        for rule in rules:
            if not isinstance(rule, Mapping):
                continue
            merged = dict(block)
            merged.update(rule)
            instance_name = str(
                merged.get("instance_name") or merged.get("instance") or ""
            ).strip()
            if not instance_name:
                continue
            zones = merged.get("zones", merged.get("allowed_zones", None))
            if zones is None and merged.get("zone") is not None:
                zones = [merged.get("zone")]
            if isinstance(zones, str):
                zones = [part.strip() for part in zones.split(",") if part.strip()]
            cleaned: dict[str, Any] = {
                "instance_name": instance_name,
                "name": str(merged.get("name") or "").strip(),
                "zone_group": str(
                    merged.get("zone_group") or merged.get("group") or ""
                ).strip(),
                "mode": str(merged.get("mode") or "").strip(),
                "zones": [
                    str(zone).strip() for zone in list(zones or []) if str(zone).strip()
                ],
            }
            for key, alt_key in (
                ("start_frame", "frame_start"),
                ("end_frame", "frame_end"),
            ):
                raw_val = merged.get(key)
                if raw_val is None:
                    raw_val = merged.get(alt_key)
                parsed = _parse_optional_frame(raw_val)
                if parsed is not None:
                    cleaned[key] = parsed
            rows.append(cleaned)
    return rows


def build_policy_payload(rules: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Serialize flat UI policy rule dicts back to canonical version-1 policy JSON."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw_rule in rules:
        rule = dict(raw_rule)
        instance_name = str(rule.pop("instance_name", "") or "").strip()
        if not instance_name:
            continue
        grouped.setdefault(instance_name, []).append(rule)
    return {
        "version": 1,
        "instance_policies": [
            {"instance_name": instance_name, "rules": inst_rules}
            for instance_name, inst_rules in grouped.items()
        ],
    }


def validate_policy_rule_inputs(
    *,
    instance_name: str,
    mode: str,
    zones: Sequence[str],
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> tuple[str, str] | None:
    """Validate rule builder inputs; returns (title, message) on error or None if valid."""
    if not str(instance_name or "").strip():
        return ("Missing instance", "Enter the tracked instance name.")
    mode_norm = str(mode or "").strip().lower()
    if not mode_norm:
        return ("Missing mode", "Choose a rule mode.")
    spec = POLICY_MODE_MAP.get(mode_norm)
    requires_zones = spec.requires_zones if spec is not None else True
    cleaned_zones = [str(z).strip() for z in zones if str(z).strip()]
    if requires_zones and not cleaned_zones:
        return ("Missing zone", "Enter at least one zone label for this rule mode.")
    if (
        start_frame is not None
        and end_frame is not None
        and start_frame >= 0
        and end_frame >= 0
        and start_frame > end_frame
    ):
        return (
            "Invalid frame range",
            "Start frame must be less than or equal to end frame.",
        )
    return None


def format_policy_rule_frames(rule: Mapping[str, Any]) -> str:
    frames: list[str] = []
    if "start_frame" in rule and rule["start_frame"] is not None:
        frames.append(f"start={rule['start_frame']}")
    if "end_frame" in rule and rule["end_frame"] is not None:
        frames.append(f"end={rule['end_frame']}")
    return ", ".join(frames) if frames else "Any"


__all__ = [
    "PolicyModeSpec",
    "POLICY_MODE_SPECS",
    "POLICY_MODE_MAP",
    "policy_mode_description",
    "flatten_policy_payload",
    "build_policy_payload",
    "validate_policy_rule_inputs",
    "format_policy_rule_frames",
]
