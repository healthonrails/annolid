"""Learn-by-Watching routine capture, parameterization, and SKILL.md compilation.

Inspired by SOTA autonomous bot routines (e.g. Grok Bot "Learn by Watching"):
records ordered, secret-scrubbed tool trajectories during an interactive
demonstration, generalizes concrete paths/parameters into template slots,
persists inspectable JSON routines under `<workspace>/routines/`, compiles a
safe-YAML `SKILL.md` under `<workspace>/skills/routine-<slug>/`, and supports
deterministic dry-run previews and replay prompts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from annolid.core.agent.security_redaction import redact_with_vault_secrets
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.coerce import utc_now_iso

__all__ = [
    "RoutineCompiler",
    "RoutineRecorder",
    "RoutineSpec",
    "RoutineStep",
    "RoutineStore",
    "slugify_routine_name",
]

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
_PARAM_SLOT_KEYS = (
    "video_path",
    "input_path",
    "output_dir",
    "output_path",
    "dataset_folder",
    "model_path",
    "pdf_path",
    "bib_path",
    "path",
    "query",
)


def slugify_routine_name(name: str) -> str:
    raw = str(name or "").strip().lower()
    slug = _SLUG_RE.sub("-", raw).strip("-")
    return slug[:64] or "routine"


def _scrub_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_with_vault_secrets(value)
    if isinstance(value, Mapping):
        return {str(k): _scrub_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return [_scrub_value(item) for item in value]
    return value


@dataclass
class RoutineStep:
    tool: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    elapsed_ms: float = 0.0
    result_preview: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RoutineStep":
        return cls(
            tool=str(data.get("tool") or "").strip(),
            arguments=dict(data.get("arguments") or {}),
            success=bool(data.get("success", True)),
            elapsed_ms=float(data.get("elapsed_ms") or 0.0),
            result_preview=str(data.get("result_preview") or "")[:240],
        )


@dataclass
class RoutineSpec:
    slug: str
    name: str
    description: str = ""
    parameters: Dict[str, str] = field(default_factory=dict)
    steps: List[RoutineStep] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    source_prompt: str = ""
    verified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slug": self.slug,
            "name": self.name,
            "description": self.description,
            "parameters": dict(self.parameters),
            "steps": [asdict(step) for step in self.steps],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source_prompt": self.source_prompt,
            "verified": bool(self.verified),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RoutineSpec":
        steps_raw = data.get("steps") or []
        steps = [
            RoutineStep.from_dict(item)
            for item in steps_raw
            if isinstance(item, Mapping) and str(item.get("tool") or "").strip()
        ]
        name = str(data.get("name") or data.get("slug") or "routine").strip()
        slug = slugify_routine_name(str(data.get("slug") or name))
        return cls(
            slug=slug,
            name=name,
            description=str(data.get("description") or "").strip(),
            parameters={
                str(k): str(v)
                for k, v in dict(data.get("parameters") or {}).items()
                if str(k).strip()
            },
            steps=steps,
            created_at=str(data.get("created_at") or utc_now_iso()),
            updated_at=str(data.get("updated_at") or utc_now_iso()),
            source_prompt=str(data.get("source_prompt") or "").strip(),
            verified=bool(data.get("verified", False)),
        )


class RoutineRecorder:
    """In-memory trajectory recorder attached to AgentLoop / GUI turns."""

    def __init__(self, *, name: str, source_prompt: str = "") -> None:
        self.name = str(name or "").strip() or "routine"
        self.slug = slugify_routine_name(self.name)
        self.source_prompt = redact_with_vault_secrets(str(source_prompt or "").strip())
        self.started_at = utc_now_iso()
        self.steps: List[RoutineStep] = []

    def record_step(
        self,
        *,
        tool_name: str,
        arguments: Mapping[str, Any],
        result: str = "",
        elapsed_ms: float = 0.0,
        success: bool = True,
    ) -> None:
        tool = str(tool_name or "").strip()
        if not tool:
            return
        scrubbed_args = _scrub_value(dict(arguments or {}))
        preview = redact_with_vault_secrets(str(result or "").strip())[:240]
        self.steps.append(
            RoutineStep(
                tool=tool,
                arguments=scrubbed_args if isinstance(scrubbed_args, dict) else {},
                success=bool(success),
                elapsed_ms=round(float(elapsed_ms or 0.0), 1),
                result_preview=preview,
            )
        )


class RoutineCompiler:
    """Generalizes recorded steps into parameterized routines and safe SKILL.md playbooks."""

    @staticmethod
    def compile_from_recorder(
        recorder: RoutineRecorder,
        *,
        description: str = "",
        only_successful: bool = True,
    ) -> RoutineSpec:
        raw_steps = [
            step for step in recorder.steps if (step.success or not only_successful)
        ]
        parameters: Dict[str, str] = {}
        value_to_slot: Dict[str, str] = {}
        generalized_steps: List[RoutineStep] = []

        for step in raw_steps:
            new_args: Dict[str, Any] = {}
            for key, val in step.arguments.items():
                if isinstance(val, str) and val.strip():
                    slot = RoutineCompiler._maybe_assign_slot(
                        key=key,
                        value=val.strip(),
                        parameters=parameters,
                        value_to_slot=value_to_slot,
                    )
                    new_args[key] = f"{{{{{slot}}}}}" if slot else val
                else:
                    new_args[key] = val
            generalized_steps.append(
                RoutineStep(
                    tool=step.tool,
                    arguments=new_args,
                    success=step.success,
                    elapsed_ms=step.elapsed_ms,
                    result_preview=step.result_preview,
                )
            )

        desc = redact_with_vault_secrets(description.strip()) if description else ""
        if not desc:
            tools_summary = ", ".join(
                dict.fromkeys(step.tool for step in generalized_steps[:6])
            )
            desc = (
                f"Learned Annolid routine '{recorder.name}' ({len(generalized_steps)} steps"
                + (f": {tools_summary}" if tools_summary else "")
                + ")."
            )
        now = utc_now_iso()
        return RoutineSpec(
            slug=recorder.slug,
            name=recorder.name,
            description=desc,
            parameters=parameters,
            steps=generalized_steps,
            created_at=recorder.started_at,
            updated_at=now,
            source_prompt=recorder.source_prompt,
            verified=bool(generalized_steps)
            and all(step.success for step in generalized_steps),
        )

    @staticmethod
    def _maybe_assign_slot(
        *,
        key: str,
        value: str,
        parameters: Dict[str, str],
        value_to_slot: Dict[str, str],
    ) -> str:
        if value in value_to_slot:
            return value_to_slot[value]
        key_low = str(key or "").strip().lower()
        looks_like_video = value.lower().endswith(_VIDEO_EXTS)
        looks_like_path = "/" in value or "\\" in value or looks_like_video
        if key_low not in _PARAM_SLOT_KEYS and not looks_like_path:
            return ""
        base_slot = "video_path" if looks_like_video else (key_low or "param")
        base_slot = re.sub(r"[^a-z0-9_]", "_", base_slot).strip("_") or "param"
        slot = base_slot
        idx = 2
        while slot in parameters and parameters[slot] != value:
            slot = f"{base_slot}_{idx}"
            idx += 1
        parameters[slot] = value
        value_to_slot[value] = slot
        return slot

    @staticmethod
    def render_skill_markdown(spec: RoutineSpec) -> str:
        """Compile a RoutineSpec into a safe-YAML Annolid SKILL.md playbook."""
        safe_desc = json.dumps(
            redact_with_vault_secrets(spec.description or f"Routine {spec.name}"),
            ensure_ascii=False,
        )
        tags = sorted(
            {
                "routine",
                "learned-workflow",
                *(step.tool for step in spec.steps[:6]),
            }
        )
        lines: List[str] = [
            "---",
            f"description: {safe_desc}",
            "metadata:",
            "  annolid:",
            "    user_invocable: true",
            f"    tags: {json.dumps(tags, ensure_ascii=False)}",
            "---",
            "",
            f"# Routine: {spec.name}",
            "",
            spec.description or f"Repeatable workflow `{spec.slug}`.",
            "",
        ]
        if spec.parameters:
            lines.append("## Parameters")
            lines.append("")
            for k, default_val in spec.parameters.items():
                lines.append(f"- `{k}` (default: `{default_val}`)")
            lines.append("")
        lines.append("## Steps")
        lines.append("")
        for idx, step in enumerate(spec.steps, 1):
            args_json = json.dumps(step.arguments, ensure_ascii=False, sort_keys=True)
            lines.append(f"{idx}. Call `{step.tool}` with `{args_json}`.")
        lines.append("")
        lines.append("## Verification")
        lines.append("")
        lines.append(
            "- Confirm every step returns without errors and verify output artifacts before reporting completion."
        )
        return "\n".join(lines).strip() + "\n"

    @staticmethod
    def resolve_steps(
        spec: RoutineSpec,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
        resolved_params = dict(spec.parameters)
        for k, v in dict(overrides or {}).items():
            key = str(k or "").strip()
            if key and v is not None:
                resolved_params[key] = str(v)

        def _substitute(val: Any) -> Any:
            if isinstance(val, str):
                out = val
                for pk, pv in resolved_params.items():
                    out = out.replace(f"{{{{{pk}}}}}", pv)
                return out
            if isinstance(val, Mapping):
                return {str(k): _substitute(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_substitute(item) for item in val]
            return val

        resolved_steps: List[Dict[str, Any]] = []
        for idx, step in enumerate(spec.steps, 1):
            resolved_steps.append(
                {
                    "index": idx,
                    "tool": step.tool,
                    "arguments": _substitute(step.arguments),
                }
            )
        return resolved_params, resolved_steps

    @staticmethod
    def render_replay_prompt(
        spec: RoutineSpec,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> str:
        params, steps = RoutineCompiler.resolve_steps(spec, overrides=overrides)
        lines = [
            f"Execute learned routine `{spec.name}` ({spec.slug}).",
            "Follow these exact parameterized steps in order, verify each step's result, and report concise outputs:",
        ]
        if params:
            lines.append(
                "Parameters: "
                + ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
            )
        for row in steps:
            lines.append(
                f"{row['index']}. `{row['tool']}` with arguments: "
                f"{json.dumps(row['arguments'], ensure_ascii=False, sort_keys=True)}"
            )
        return "\n".join(lines)


class RoutineStore:
    """Workspace-scoped persistence for JSON routines and compiled SKILL.md files."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.routines_dir = self.workspace / "routines"
        self.skills_dir = self.workspace / "skills"

    def routine_path(self, slug: str) -> Path:
        clean = slugify_routine_name(slug)
        return self.routines_dir / f"{clean}.json"

    def skill_path(self, slug: str) -> Path:
        clean = slugify_routine_name(slug)
        return self.skills_dir / f"routine-{clean}" / "SKILL.md"

    def save(self, spec: RoutineSpec, *, compile_skill: bool = True) -> Dict[str, str]:
        self.routines_dir.mkdir(parents=True, exist_ok=True)
        r_path = self.routine_path(spec.slug)
        atomic_write_json(r_path, spec.to_dict(), indent=2)
        out = {"routine_path": str(r_path), "slug": spec.slug}
        if compile_skill:
            s_path = self.skill_path(spec.slug)
            s_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(s_path, RoutineCompiler.render_skill_markdown(spec))
            out["skill_path"] = str(s_path)
        return out

    def load(self, name_or_slug: str) -> Optional[RoutineSpec]:
        path = self.routine_path(name_or_slug)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        return RoutineSpec.from_dict(payload)

    def list_routines(self) -> List[RoutineSpec]:
        if not self.routines_dir.exists():
            return []
        specs: List[RoutineSpec] = []
        for path in sorted(self.routines_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    specs.append(RoutineSpec.from_dict(payload))
            except (OSError, json.JSONDecodeError):
                continue
        return specs

    def delete(self, name_or_slug: str) -> bool:
        clean = slugify_routine_name(name_or_slug)
        r_path = self.routine_path(clean)
        s_path = self.skill_path(clean)
        removed = False
        if r_path.exists():
            r_path.unlink()
            removed = True
        if s_path.exists():
            s_path.unlink()
            try:
                s_path.parent.rmdir()
            except OSError:
                pass
            removed = True
        return removed
