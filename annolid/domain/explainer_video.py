"""Framework-agnostic domain schema, safe math evaluator, presets, and pedagogical
linter for Annolid's 3Blue1Brown / Andrew Ng Concept Explainer Studio.

Zero Qt, Matplotlib, or NumPy imports — safe for lean CLI, agent tools, and
frozen desktop bundles.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

from annolid.domain.tutorial_video import sanitize_output_filename
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

SUPPORTED_EXPLAINER_PALETTES: tuple[str, ...] = (
    "3b1b_classic",
    "dark_lecture",
    "annolid_teal_board",
    "chalkboard_warm",
)

SUPPORTED_EXPLAINER_TEMPLATES: tuple[str, ...] = (
    "title_hook",
    "history_timeline",
    "discovery_story",
    "intuition_visual",
    "equation_notation",
    "equation_anatomy",
    "equation_derivation",
    "function_dynamics",
    "linear_transform",
    "pipeline_flow",
    "comparison_split",
    "summary_takeaways",
)

TEMPLATE_DESCRIPTIONS: dict[str, str] = {
    "title_hook": "Curiosity-first opening hook with hero question, glowing formula teaser, and era context.",
    "history_timeline": "Animated historical lineage timeline grounding who invented the concept and what problem drove it.",
    "discovery_story": "Archival discovery vignette pairing a scientist portrait medallion, Ken Burns picture plate, life story/quote, and its mathematical link.",
    "intuition_visual": "Concrete 1-concept intuition visual with live ValueTracker parameter dial, morphing bars, or number line.",
    "equation_notation": "Dedicated uncrowded equation stage paired with a color-coded LaTeX notation & symbol glossary spotlighted beat by beat.",
    "equation_anatomy": "Dissect one hard equation into color-coded LaTeX components, spotlighting ONE term per beat with brace & example.",
    "equation_derivation": "Step-by-step algebraic derivation with progressive Write reveal and transformation reason pills.",
    "function_dynamics": "3Blue1Brown NumberPlane with live ValueTracker-driven curve, shaded area, Riemann bars, or sliding tangent slope.",
    "linear_transform": "3Blue1Brown Essence of Linear Algebra 2x2 grid warping with animated basis vectors and determinant area.",
    "pipeline_flow": "Animated architecture/algorithm nodes with glowing signal packets travelling along serial or parallel edges.",
    "comparison_split": "Focused two-column visual contrast (e.g. Naive vs. Safe, Argmax vs. Softmax) revealed beat by beat.",
    "summary_takeaways": "Master equation recap with 3–4 crisp golden rules and takeaway checklist.",
}

# ---------------------------------------------------------------------------
# Safe AST math expression evaluator (never uses raw eval/exec)
# ---------------------------------------------------------------------------


def _safe_sigmoid(v: float) -> float:
    if v >= 0.0:
        z = math.exp(-min(v, 500.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(v, -500.0))
    return z / (1.0 + z)


def _safe_relu(v: float) -> float:
    return v if v > 0.0 else 0.0


def _safe_softplus(v: float) -> float:
    if v > 40.0:
        return v
    if v < -40.0:
        return math.exp(v)
    return math.log1p(math.exp(v))


def _safe_gaussian(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    s = max(abs(float(sigma)), 1e-4)
    z = (float(x) - float(mu)) / s
    return math.exp(-0.5 * z * z) / (s * math.sqrt(2.0 * math.pi))


_SAFE_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "atan": math.atan,
    "exp": lambda v: math.exp(max(-500.0, min(500.0, float(v)))),
    "log": lambda v: math.log(float(v)) if float(v) > 0.0 else float("nan"),
    "log2": lambda v: math.log2(float(v)) if float(v) > 0.0 else float("nan"),
    "log10": lambda v: math.log10(float(v)) if float(v) > 0.0 else float("nan"),
    "sqrt": lambda v: math.sqrt(float(v)) if float(v) >= 0.0 else float("nan"),
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
    "sigmoid": _safe_sigmoid,
    "relu": _safe_relu,
    "softplus": _safe_softplus,
    "gaussian": _safe_gaussian,
}

_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_ALLOWED_VAR_NAMES = frozenset({"x", "p", "t", "T", "a", "b", "k", "mu", "sigma"})
_MAX_AST_NODES = 128


def _validate_math_ast(tree: ast.AST) -> None:
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > _MAX_AST_NODES:
            raise ValueError("Math expression is too complex.")
        if isinstance(
            node,
            (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.Mod,
                ast.USub,
                ast.UAdd,
                ast.Load,
            ),
        ):
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise ValueError(
                    f"Unsupported constant in math expression: {node.value!r}"
                )
            continue
        if isinstance(node, ast.Name):
            if (
                node.id not in _ALLOWED_VAR_NAMES
                and node.id not in _SAFE_MATH_CONSTS
                and node.id not in _SAFE_MATH_FUNCS
            ):
                raise ValueError(f"Unknown identifier in math expression: {node.id!r}")
            continue
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _SAFE_MATH_FUNCS
            ):
                raise ValueError("Only whitelisted math functions are allowed.")
            if node.keywords:
                raise ValueError(
                    "Keyword arguments are not supported in math expressions."
                )
            continue
        raise ValueError(f"Disallowed syntax in math expression: {type(node).__name__}")


def _eval_math_node(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body, env)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in _SAFE_MATH_CONSTS:
            return float(_SAFE_MATH_CONSTS[node.id])
        raise ValueError(f"Unbound math variable: {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        val = _eval_math_node(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.UAdd):
            return +val
        raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_math_node(node.left, env)
        right = _eval_math_node(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right if abs(right) > 1e-12 else float("nan")
        if isinstance(node.op, ast.Mod):
            return left % right if abs(right) > 1e-12 else float("nan")
        if isinstance(node.op, ast.Pow):
            if abs(right) > 25.0:
                return float("nan")
            try:
                res_pow = left**right
                if isinstance(res_pow, complex):
                    return float("nan")
                return float(res_pow)
            except (OverflowError, ValueError, TypeError):
                return float("nan")
        raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        fn = _SAFE_MATH_FUNCS[node.func.id]
        args = [_eval_math_node(arg, env) for arg in node.args]
        return float(fn(*args))
    raise ValueError(f"Unsupported math node: {type(node).__name__}")


def compile_safe_math_expr(expr: str) -> Callable[[float, float], float]:
    """Compile a safe math expression ``f(x, p)`` using Python's ``ast`` module.

    Supports variable ``x`` plus animated ``ValueTracker`` parameter ``p``
    (aliased also as ``T``, ``t``, ``a``). Rejects arbitrary code execution.
    """
    raw = str(expr or "").strip()
    if not raw or len(raw) > 240:
        raise ValueError("Math expression must be 1–240 characters.")
    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math syntax in {raw!r}: {exc.msg}") from exc
    _validate_math_ast(tree)

    def _fn(x: float, p: float = 1.0) -> float:
        env = {
            "x": float(x),
            "p": float(p),
            "T": float(p),
            "t": float(p),
            "a": float(p),
            "b": 0.0,
            "k": float(p),
            "mu": float(p),
            "sigma": max(abs(float(p)), 1e-3),
        }
        try:
            res = _eval_math_node(tree, env)
            return float(res) if math.isfinite(res) else float("nan")
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return float("nan")

    return _fn


# ---------------------------------------------------------------------------
# Declarative Storyboard Spec Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class StoryboardBeatSpec:
    """Single spoken beat + choreography cues inside an explainer scene."""

    id: str
    caption: str
    tts: str | None = None
    pause_after_s: float = 0.30
    focus: str | None = None
    param_target: float | None = None
    param_frac_start: float = 0.08
    param_frac_end: float = 0.88
    camera_zoom: float = 1.0
    camera_focus: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "caption": self.caption,
            "pause_after_s": float(self.pause_after_s),
        }
        if self.tts is not None:
            out["tts"] = self.tts
        if self.focus is not None:
            out["focus"] = self.focus
        if self.param_target is not None:
            out["param_target"] = float(self.param_target)
            out["param_frac_start"] = float(self.param_frac_start)
            out["param_frac_end"] = float(self.param_frac_end)
        if abs(float(self.camera_zoom) - 1.0) > 1e-3:
            out["camera_zoom"] = float(self.camera_zoom)
        if self.camera_focus is not None:
            out["camera_focus"] = self.camera_focus
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoryboardBeatSpec:
        return cls(
            id=str(data["id"]),
            caption=str(data["caption"]),
            tts=str(data["tts"]) if data.get("tts") is not None else None,
            pause_after_s=float(data.get("pause_after_s", 0.30)),
            focus=str(data["focus"]) if data.get("focus") is not None else None,
            param_target=(
                float(data["param_target"])
                if data.get("param_target") is not None
                else None
            ),
            param_frac_start=float(data.get("param_frac_start", 0.08)),
            param_frac_end=float(data.get("param_frac_end", 0.88)),
            camera_zoom=float(data.get("camera_zoom", 1.0)),
            camera_focus=(
                str(data["camera_focus"])
                if data.get("camera_focus") is not None
                else None
            ),
        )


@dataclass
class HistoricalFigure:
    """Historical scientist/inventor woven across multiple chapters of an explainer."""

    id: str
    name: str
    years: str = ""
    location: str = ""
    role: str = ""
    portrait_path: str = ""
    life_hook: str = ""
    color: str = "#F7D060"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "years": self.years,
            "location": self.location,
            "role": self.role,
            "portrait_path": self.portrait_path,
            "life_hook": self.life_hook,
            "color": self.color,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HistoricalFigure:
        return cls(
            id=str(data.get("id") or _slugify(str(data.get("name") or "figure"))),
            name=str(data.get("name") or ""),
            years=str(data.get("years") or ""),
            location=str(data.get("location") or ""),
            role=str(data.get("role") or ""),
            portrait_path=str(data.get("portrait_path") or ""),
            life_hook=str(data.get("life_hook") or ""),
            color=str(data.get("color") or "#F7D060"),
        )


@dataclass
class StoryAside:
    """Woven human/discovery story cameo embedded directly inside any scene."""

    figure_id: str = ""
    name: str = ""
    years: str = ""
    location: str = ""
    anecdote: str = ""
    quote: str = ""
    portrait_path: str = ""
    picture_path: str = ""
    picture_caption: str = ""
    picture_credit: str = ""
    accent: str = ""
    beat_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in (
            "figure_id",
            "name",
            "years",
            "location",
            "anecdote",
            "quote",
            "portrait_path",
            "picture_path",
            "picture_caption",
            "picture_credit",
            "accent",
        ):
            val = str(getattr(self, k) or "").strip()
            if val:
                out[k] = val
        if self.beat_id is not None:
            out["beat_id"] = str(self.beat_id)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoryAside:
        return cls(
            figure_id=str(data.get("figure_id") or ""),
            name=str(data.get("name") or ""),
            years=str(data.get("years") or ""),
            location=str(data.get("location") or ""),
            anecdote=str(data.get("anecdote") or ""),
            quote=str(data.get("quote") or ""),
            portrait_path=str(data.get("portrait_path") or ""),
            picture_path=str(data.get("picture_path") or ""),
            picture_caption=str(data.get("picture_caption") or ""),
            picture_credit=str(data.get("picture_credit") or ""),
            accent=str(data.get("accent") or ""),
            beat_id=(str(data["beat_id"]) if data.get("beat_id") is not None else None),
        )


@dataclass
class StoryboardSceneSpec:
    """One pedagogical step (1 concept per scene) with animated template payload."""

    id: str
    template: str
    chapter_title: str
    short_tab: str
    eyebrow: str = ""
    accent: str = "cyan"
    concept_goal: str = ""
    lead_in_s: float = 0.45
    tail_pad_s: float = 0.75
    beats: list[StoryboardBeatSpec] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    story_aside: StoryAside | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id,
            "template": self.template,
            "chapter_title": self.chapter_title,
            "short_tab": self.short_tab,
            "eyebrow": self.eyebrow,
            "accent": self.accent,
            "concept_goal": self.concept_goal,
            "lead_in_s": float(self.lead_in_s),
            "tail_pad_s": float(self.tail_pad_s),
            "beats": [b.to_dict() for b in self.beats],
            "payload": dict(self.payload),
        }
        if self.story_aside is not None:
            aside_dict = self.story_aside.to_dict()
            if aside_dict:
                out["story_aside"] = aside_dict
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoryboardSceneSpec:
        raw_aside = data.get("story_aside")
        aside = (
            StoryAside.from_dict(raw_aside)
            if isinstance(raw_aside, Mapping) and raw_aside
            else None
        )
        return cls(
            id=str(data["id"]),
            template=str(data.get("template") or "intuition_visual"),
            chapter_title=str(data["chapter_title"]),
            short_tab=str(data.get("short_tab") or data["id"]),
            eyebrow=str(data.get("eyebrow") or ""),
            accent=str(data.get("accent") or "cyan"),
            concept_goal=str(data.get("concept_goal") or ""),
            lead_in_s=float(data.get("lead_in_s", 0.45)),
            tail_pad_s=float(data.get("tail_pad_s", 0.75)),
            beats=[StoryboardBeatSpec.from_dict(b) for b in (data.get("beats") or ())],
            payload=dict(data.get("payload") or {}),
            story_aside=aside,
        )


@dataclass
class ExplainerStoryboardSpec:
    """Top-level declarative 3Blue1Brown + Andrew Ng concept explainer storyboard."""

    title: str
    subtitle: str = ""
    brand_label: str = "CONCEPT · STEP BY STEP"
    output_filename: str = "concept_explained.mp4"
    palette: str = "3b1b_classic"
    fps: int = 30
    crf: int = 18
    xfade_s: float = 0.40
    description_summary: str = ""
    key_takeaways: list[str] = field(default_factory=list)
    x_hashtags: list[str] = field(default_factory=list)
    extra_pronunciations: dict[str, str] = field(default_factory=dict)
    characters: list[HistoricalFigure] = field(default_factory=list)
    scenes: list[StoryboardSceneSpec] = field(default_factory=list)
    schema_version: str = "2.1"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "title": self.title,
            "subtitle": self.subtitle,
            "brand_label": self.brand_label,
            "output_filename": sanitize_output_filename(self.output_filename),
            "palette": self.palette,
            "fps": int(self.fps),
            "crf": int(self.crf),
            "xfade_s": float(self.xfade_s),
            "description_summary": self.description_summary,
            "key_takeaways": list(self.key_takeaways),
            "x_hashtags": list(self.x_hashtags),
            "extra_pronunciations": dict(self.extra_pronunciations),
            "scenes": [s.to_dict() for s in self.scenes],
        }
        if self.characters:
            out["characters"] = [c.to_dict() for c in self.characters]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExplainerStoryboardSpec:
        return cls(
            title=str(data.get("title") or "Untitled Concept Explainer"),
            subtitle=str(data.get("subtitle") or ""),
            brand_label=str(data.get("brand_label") or "CONCEPT · STEP BY STEP"),
            output_filename=sanitize_output_filename(
                str(data.get("output_filename") or "concept_explained.mp4")
            ),
            palette=str(data.get("palette") or "3b1b_classic"),
            fps=int(data.get("fps", 30)),
            crf=int(data.get("crf", 18)),
            xfade_s=float(data.get("xfade_s", 0.40)),
            description_summary=str(data.get("description_summary") or ""),
            key_takeaways=[str(x) for x in (data.get("key_takeaways") or ())],
            x_hashtags=[str(x) for x in (data.get("x_hashtags") or ())],
            extra_pronunciations={
                str(k): str(v)
                for k, v in (data.get("extra_pronunciations") or {}).items()
            },
            characters=[
                HistoricalFigure.from_dict(c)
                for c in (data.get("characters") or ())
                if isinstance(c, Mapping)
            ],
            scenes=[
                StoryboardSceneSpec.from_dict(s) for s in (data.get("scenes") or ())
            ],
            schema_version=str(data.get("schema_version") or "2.1"),
        )


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return slug or "concept_explainer"


def load_explainer_storyboard(path: str | Path) -> ExplainerStoryboardSpec:
    """Load an explainer storyboard from ``.json`` or ``.yaml``/``.yml``."""
    p = Path(path).expanduser().resolve()
    raw_text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(raw_text) or {}
    else:
        data = json.loads(raw_text)
    if not isinstance(data, Mapping):
        raise ValueError(f"Storyboard file must contain a JSON/YAML object: {p}")
    return ExplainerStoryboardSpec.from_dict(data)


def save_explainer_storyboard(
    spec: ExplainerStoryboardSpec,
    path: str | Path,
) -> Path:
    """Atomically write an explainer storyboard to ``.json`` or ``.yaml``."""
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = spec.to_dict()
    if p.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        atomic_write_text(p, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    else:
        atomic_write_json(p, data, indent=2)
    return p


# ---------------------------------------------------------------------------
# Schema Validator & 3B1B / Andrew Ng Pedagogical Quality Linter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExplainerAuditReport:
    """Schema validation + 3Blue1Brown / Andrew Ng pedagogical quality audit."""

    ok: bool
    errors: list[str]
    warnings: list[str]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "stats": dict(self.stats),
        }


def _resolve_storyboard_asset_path(raw: str, base_dir: Path | None) -> Path:
    p = Path(str(raw).strip()).expanduser()
    if p.is_absolute() or base_dir is None:
        return p.resolve()
    return (base_dir / p).resolve()


def collect_explainer_referenced_paths(
    spec: ExplainerStoryboardSpec,
    *,
    base_dir: Path | None = None,
) -> list[tuple[str, Path]]:
    """Collect all indirect local media paths referenced inside an explainer storyboard.

    Used by agent tools and ``annolid-run`` to enforce ``allowed_dir`` /
    ``allowed_read_roots`` before loading or rendering any portrait or archival plate.
    """
    refs: list[tuple[str, Path]] = []
    for c_idx, char in enumerate(spec.characters):
        raw = str(char.portrait_path or "").strip()
        if raw:
            refs.append(
                (
                    f"characters[{c_idx}].portrait_path",
                    _resolve_storyboard_asset_path(raw, base_dir),
                )
            )
    for s_idx, sc in enumerate(spec.scenes):
        if sc.story_aside is not None:
            for key in ("portrait_path", "picture_path"):
                raw = str(getattr(sc.story_aside, key, "") or "").strip()
                if raw:
                    refs.append(
                        (
                            f"scenes[{s_idx}].story_aside.{key}",
                            _resolve_storyboard_asset_path(raw, base_dir),
                        )
                    )
        pl = sc.payload or {}
        if isinstance(pl, Mapping):
            for key in ("portrait_path", "picture_path"):
                raw = str(pl.get(key) or "").strip()
                if raw:
                    refs.append(
                        (
                            f"scenes[{s_idx}].payload.{key}",
                            _resolve_storyboard_asset_path(raw, base_dir),
                        )
                    )
            raw_ms = pl.get("milestones")
            if isinstance(raw_ms, Sequence) and not isinstance(raw_ms, (str, bytes)):
                for m_idx, ms in enumerate(raw_ms):
                    if not isinstance(ms, Mapping):
                        continue
                    raw = str(ms.get("portrait_path") or "").strip()
                    if raw:
                        refs.append(
                            (
                                f"scenes[{s_idx}].payload.milestones[{m_idx}].portrait_path",
                                _resolve_storyboard_asset_path(raw, base_dir),
                            )
                        )
    return refs


def _has_unsafe_id_chars(identifier: str) -> bool:
    txt = str(identifier or "").strip()
    if not txt or txt in (".", ".."):
        return True
    return "/" in txt or "\\" in txt or ".." in txt


_INLINE_MATH_SPAN_RE = re.compile(r"(?<!\\)\${1,2}.*?(?<!\\)\${1,2}")
_RAW_MATRIX_LITERAL_RE = re.compile(r"\[\s*\[[^\[\]]+,[^\[\]]+\]")
_RAW_ASCII_POWER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z]|lambda|theta|sigma|alpha|beta|gamma|omega)\^(?:\{[^}]+\}|-?[A-Za-z0-9]+)"
)
_RAW_MATH_SUB_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:p|z|x|y|w|v|u|A|B|W|X|Y|theta|sigma|mu|lambda|alpha|beta|epsilon)_[ijkmn0-9]\b"
)


def _has_raw_unrendered_math(text: str) -> str | None:
    """Return a short match if plain prose contains raw matrices/powers/subscripts outside ``$...$``."""
    stripped = _INLINE_MATH_SPAN_RE.sub(" ", str(text or ""))
    for pat in (_RAW_MATRIX_LITERAL_RE, _RAW_ASCII_POWER_RE, _RAW_MATH_SUB_RE):
        m = pat.search(stripped)
        if m:
            return m.group(0)
    return None


def collect_explainer_latex_expressions(
    spec: ExplainerStoryboardSpec,
) -> list[tuple[str, str]]:
    """Collect all display LaTeX expressions referenced across a storyboard for STIX auditing."""
    exprs: list[tuple[str, str]] = []
    for sc in spec.scenes:
        pl = sc.payload or {}
        if not isinstance(pl, Mapping):
            continue
        for key in (
            "hero_tex",
            "formula_tex",
            "tex",
            "master_tex",
            "left_tex",
            "right_tex",
            "matrix_label",
        ):
            val = str(pl.get(key) or "").strip()
            if val:
                exprs.append((f"{sc.id}.{key}", val))
        for idx, tm in enumerate(pl.get("terms") or ()):
            if isinstance(tm, Mapping) and str(tm.get("tex") or "").strip():
                exprs.append((f"{sc.id}.terms[{idx}].tex", str(tm["tex"]).strip()))
        for idx, st in enumerate(pl.get("steps") or ()):
            if isinstance(st, Mapping) and str(st.get("tex") or "").strip():
                exprs.append((f"{sc.id}.steps[{idx}].tex", str(st["tex"]).strip()))
        for idx, nt in enumerate(pl.get("notation") or ()):
            if isinstance(nt, Mapping):
                sym = str(nt.get("symbol_tex") or nt.get("symbol") or "").strip()
                if sym:
                    exprs.append((f"{sc.id}.notation[{idx}].symbol_tex", sym))
        for idx, ms in enumerate(pl.get("milestones") or ()):
            if isinstance(ms, Mapping) and str(ms.get("formula_tex") or "").strip():
                exprs.append(
                    (
                        f"{sc.id}.milestones[{idx}].formula_tex",
                        str(ms["formula_tex"]).strip(),
                    )
                )
    return exprs


def validate_explainer_storyboard(
    spec: ExplainerStoryboardSpec,
) -> ExplainerAuditReport:
    """Validate storyboard structure, safe math syntax, frame density, and notation clarity."""
    errors: list[str] = []
    warnings: list[str] = []

    if not str(spec.title or "").strip():
        errors.append("Storyboard title must not be empty.")
    if spec.palette not in SUPPORTED_EXPLAINER_PALETTES:
        errors.append(
            f"Unsupported palette {spec.palette!r}. Choose from: {', '.join(SUPPORTED_EXPLAINER_PALETTES)}."
        )
    if spec.fps < 10 or spec.fps > 120:
        errors.append(f"FPS must be between 10 and 120 (got {spec.fps}).")
    if not spec.scenes:
        errors.append("Storyboard must define at least one scene.")

    seen_scene_ids: set[str] = set()
    character_ids: set[str] = {c.id for c in spec.characters if c.id}
    total_beats = 0
    total_words = 0
    has_history = False
    has_equation_breakdown = False
    has_notation_guide = False
    has_display_equations = False
    has_dynamics = False
    crowded_scenes_count = 0
    raw_math_hits = 0
    story_scenes_count = 0

    dry_opener_re = re.compile(
        r"^\s*(?:hello\s+everyone|hi\s+everyone|welcome\s+back|in\s+this\s+video\s+we\s+(?:will|are\s+going\s+to)|today\s+we\s+(?:will|are\s+going\s+to))",
        re.IGNORECASE,
    )

    for s_idx, sc in enumerate(spec.scenes):
        if not sc.id or sc.id in seen_scene_ids:
            errors.append(f"Invalid or duplicate scene id: {sc.id!r}.")
        elif _has_unsafe_id_chars(sc.id):
            errors.append(
                f"Scene id {sc.id!r} must be a single path-safe identifier (no '/', '\\\\', or '..')."
            )
        seen_scene_ids.add(sc.id)
        if sc.template not in SUPPORTED_EXPLAINER_TEMPLATES:
            errors.append(f"Scene '{sc.id}' uses unsupported template {sc.template!r}.")
        if not sc.beats:
            errors.append(f"Scene '{sc.id}' must contain at least one beat.")
        if not sc.concept_goal.strip():
            warnings.append(
                f"Scene '{sc.id}' has no concept_goal — state the single idea this step teaches."
            )
        if len(sc.beats) > 6:
            warnings.append(
                f"Scene '{sc.id}' has {len(sc.beats)} beats — consider splitting into two 1-concept scenes."
            )

        if sc.template in ("history_timeline", "discovery_story"):
            has_history = True
            story_scenes_count += 1
        elif sc.story_aside is not None and (
            sc.story_aside.anecdote
            or sc.story_aside.quote
            or sc.story_aside.figure_id
            or sc.story_aside.name
        ):
            story_scenes_count += 1
            if (
                sc.story_aside.figure_id
                and character_ids
                and sc.story_aside.figure_id not in character_ids
            ):
                warnings.append(
                    f"Scene '{sc.id}' story_aside references unknown character figure_id {sc.story_aside.figure_id!r}."
                )
        if sc.template in (
            "equation_anatomy",
            "equation_derivation",
            "equation_notation",
        ):
            has_equation_breakdown = True
        if sc.template in ("equation_anatomy", "equation_notation"):
            has_notation_guide = True
        if sc.template in (
            "function_dynamics",
            "linear_transform",
            "intuition_visual",
            "pipeline_flow",
        ):
            has_dynamics = True

        seen_beats: set[str] = set()
        focused_ids: set[str] = set()
        scene_words = 0
        for b_idx, b in enumerate(sc.beats):
            total_beats += 1
            if not b.id or b.id in seen_beats:
                errors.append(
                    f"Scene '{sc.id}' has invalid/duplicate beat id {b.id!r}."
                )
            elif _has_unsafe_id_chars(b.id):
                errors.append(
                    f"Scene '{sc.id}' beat id {b.id!r} must be a single path-safe identifier (no '/', '\\\\', or '..')."
                )
            seen_beats.add(b.id)
            cap = str(b.caption or "").strip()
            words = len(cap.split())
            total_words += words
            scene_words += words
            if words == 0:
                errors.append(f"Scene '{sc.id}' beat '{b.id}' has an empty caption.")
            elif words > 55:
                warnings.append(
                    f"Scene '{sc.id}' beat '{b.id}' has {words} words (>55); split into shorter spoken steps for crisp pacing."
                )
            if s_idx == 0 and b_idx == 0 and dry_opener_re.search(cap):
                warnings.append(
                    f"Scene '{sc.id}' beat '{b.id}' uses a generic lecture opener — hook viewers directly with a human mystery, paradox, or vivid discovery moment."
                )
            if b.focus:
                focused_ids.add(b.focus)

        if scene_words > 175:
            crowded_scenes_count += 1
            warnings.append(
                f"Scene '{sc.id}' has {scene_words} spoken words (>175) — split into two spacious slides instead of cramming too much onto one frame."
            )

        # Template-specific payload validation & anti-clutter frame density audit
        pl = sc.payload or {}
        if any(
            str(pl.get(k) or "").strip()
            for k in (
                "hero_tex",
                "formula_tex",
                "tex",
                "master_tex",
                "left_tex",
                "right_tex",
            )
        ) or bool(pl.get("steps") or pl.get("terms")):
            has_display_equations = True
        raw_notation = list(pl.get("notation") or ())
        if raw_notation:
            has_notation_guide = True
            if len(raw_notation) > 6:
                crowded_scenes_count += 1
                warnings.append(
                    f"Scene '{sc.id}' lists {len(raw_notation)} notation symbols (>6) — split into two calm slides so every symbol stays large and readable."
                )

        if sc.template == "equation_notation":
            eq_tex = str(pl.get("formula_tex") or pl.get("tex") or "").strip()
            if not eq_tex:
                errors.append(
                    f"Scene '{sc.id}' (equation_notation) requires payload.formula_tex."
                )
            if not raw_notation:
                errors.append(
                    f"Scene '{sc.id}' (equation_notation) requires non-empty payload.notation."
                )
            for n_idx, item in enumerate(raw_notation):
                if not isinstance(item, Mapping):
                    errors.append(
                        f"Scene '{sc.id}' notation[{n_idx}] must be an object."
                    )
                    continue
                sym = str(item.get("symbol_tex") or item.get("symbol") or "").strip()
                nm = str(item.get("name") or "").strip()
                meaning = str(item.get("meaning") or "").strip()
                if not sym or not (nm or meaning):
                    errors.append(
                        f"Scene '{sc.id}' notation[{n_idx}] must define 'symbol_tex' and 'name'/'meaning'."
                    )
        elif sc.template == "equation_anatomy":
            terms = list(pl.get("terms") or ())
            if not terms:
                errors.append(
                    f"Scene '{sc.id}' (equation_anatomy) requires non-empty payload.terms."
                )
            elif len(terms) > 5:
                crowded_scenes_count += 1
                warnings.append(
                    f"Scene '{sc.id}' (equation_anatomy) packs {len(terms)} terms (>5) onto one frame — split into a notation slide plus focused anatomy slide."
                )
            for term in terms:
                tid = str(term.get("id") or "")
                if not tid or not str(term.get("tex") or "").strip():
                    errors.append(
                        f"Scene '{sc.id}' equation term must have both 'id' and 'tex'."
                    )
                elif tid not in focused_ids:
                    warnings.append(
                        f"Scene '{sc.id}' equation term '{tid}' is never spotlighted by any beat focus."
                    )
        elif sc.template == "equation_derivation":
            steps = list(pl.get("steps") or ())
            if not steps:
                errors.append(
                    f"Scene '{sc.id}' (equation_derivation) requires non-empty payload.steps."
                )
            elif len(steps) > 4:
                crowded_scenes_count += 1
                warnings.append(
                    f"Scene '{sc.id}' (equation_derivation) has {len(steps)} steps (>4) — split long derivations across two slides for generous breathing room."
                )
        elif sc.template == "history_timeline":
            ms = list(pl.get("milestones") or ())
            if not ms:
                errors.append(
                    f"Scene '{sc.id}' (history_timeline) requires non-empty payload.milestones."
                )
            elif len(ms) > 5:
                crowded_scenes_count += 1
                warnings.append(
                    f"Scene '{sc.id}' (history_timeline) packs {len(ms)} milestones (>5) on one rail — split across two chapters."
                )
        elif sc.template == "discovery_story":
            has_story_body = bool(
                str(pl.get("anecdote") or "").strip()
                or str(pl.get("quote") or "").strip()
                or list(pl.get("story_points") or ())
            )
            if not has_story_body:
                errors.append(
                    f"Scene '{sc.id}' (discovery_story) requires payload.anecdote, payload.quote, or payload.story_points."
                )
        elif sc.template == "function_dynamics":
            expr = str(pl.get("expr") or "").strip()
            if not expr:
                errors.append(
                    f"Scene '{sc.id}' (function_dynamics) requires payload.expr."
                )
            else:
                try:
                    compile_safe_math_expr(expr)
                except ValueError as exc:
                    errors.append(f"Scene '{sc.id}' invalid payload.expr: {exc}")
            sec = str(pl.get("secondary_expr") or "").strip()
            if sec:
                try:
                    compile_safe_math_expr(sec)
                except ValueError as exc:
                    errors.append(
                        f"Scene '{sc.id}' invalid payload.secondary_expr: {exc}"
                    )
        elif sc.template == "linear_transform":
            mat = pl.get("matrix")
            if (
                not isinstance(mat, Sequence)
                or len(mat) != 2
                or any(not isinstance(row, Sequence) or len(row) != 2 for row in mat)
            ):
                errors.append(
                    f"Scene '{sc.id}' (linear_transform) requires a 2x2 payload.matrix."
                )
        elif sc.template == "pipeline_flow":
            nodes = list(pl.get("nodes") or ())
            if not nodes:
                errors.append(
                    f"Scene '{sc.id}' (pipeline_flow) requires non-empty payload.nodes."
                )
            elif len(nodes) > 5:
                crowded_scenes_count += 1
                warnings.append(
                    f"Scene '{sc.id}' (pipeline_flow) has {len(nodes)} nodes (>5) — split into two slides so labels never crowd."
                )
        elif sc.template == "comparison_split":
            lpts = list(pl.get("left_points") or ())
            rpts = list(pl.get("right_points") or ())
            if len(lpts) > 4 or len(rpts) > 4:
                crowded_scenes_count += 1
                warnings.append(
                    f"Scene '{sc.id}' (comparison_split) has >4 bullets in a column — keep <=3–4 concise points per side or add a follow-up slide."
                )
        elif sc.template == "summary_takeaways":
            rules = list(pl.get("golden_rules") or ())
            if len(rules) > 4:
                crowded_scenes_count += 1
                warnings.append(
                    f"Scene '{sc.id}' (summary_takeaways) has {len(rules)} rules (>4) — keep 3–4 crisp rules per slide."
                )

        # Detect raw non-LaTeX matrices, subscripts, or powers in viewer-facing card copy
        copy_fields: list[tuple[str, str]] = []
        for k in (
            "question",
            "subtitle",
            "insight_note",
            "takeaway",
            "math_note",
            "synthesis_note",
        ):
            if str(pl.get(k) or "").strip():
                copy_fields.append((k, str(pl[k])))
        for idx, tm in enumerate(pl.get("terms") or ()):
            if isinstance(tm, Mapping):
                for tk in ("intuition", "example"):
                    if str(tm.get(tk) or "").strip():
                        copy_fields.append((f"terms[{idx}].{tk}", str(tm[tk])))
        for idx, st in enumerate(pl.get("steps") or ()):
            if isinstance(st, Mapping) and str(st.get("highlight_note") or "").strip():
                copy_fields.append(
                    (f"steps[{idx}].highlight_note", str(st["highlight_note"]))
                )
        for idx, rl in enumerate(pl.get("golden_rules") or ()):
            if isinstance(rl, Mapping) and str(rl.get("detail") or "").strip():
                copy_fields.append((f"golden_rules[{idx}].detail", str(rl["detail"])))
        for fname, fval in copy_fields:
            raw_hit = _has_raw_unrendered_math(fval)
            if raw_hit:
                raw_math_hits += 1
                warnings.append(
                    f"Scene '{sc.id}' field '{fname}' contains unrendered math {raw_hit!r} — wrap equations, matrices, and symbols in $...$ LaTeX."
                )
                break

    if has_display_equations and not has_notation_guide:
        warnings.append(
            "Storyboard shows display math equations without explaining their notations — add an 'equation_notation' slide, 'equation_anatomy' breakdown, or 'payload.notation' symbol glossary."
        )
    if len(spec.scenes) >= 3 and not has_history:
        warnings.append(
            "Consider adding a 'history_timeline' or 'discovery_story' step to ground who invented this idea and why."
        )
    if len(spec.scenes) >= 4 and story_scenes_count < 2:
        warnings.append(
            "Storytelling tip: weave human discovery context ('story_aside' cameos or 'discovery_story' beats) across multiple scenes instead of isolating history in one box."
        )
    if len(spec.scenes) >= 3 and not has_dynamics:
        warnings.append(
            "Consider adding a live visual dynamics step ('function_dynamics', 'linear_transform', or 'intuition_visual') so the concept moves visually."
        )

    est_duration_s = round(total_words / 2.6 + len(spec.scenes) * 1.4, 1)
    stats = {
        "scenes": len(spec.scenes),
        "beats": total_beats,
        "words": total_words,
        "estimated_duration_s": est_duration_s,
        "has_history": has_history,
        "has_equation_breakdown": has_equation_breakdown,
        "has_notation_guide": has_notation_guide,
        "has_dynamics": has_dynamics,
        "crowded_scenes_count": crowded_scenes_count,
        "raw_math_warnings": raw_math_hits,
        "story_scenes_count": story_scenes_count,
        "has_woven_story": story_scenes_count >= 2,
    }
    return ExplainerAuditReport(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Built-in 3Blue1Brown + Andrew Ng Showcase Presets
# ---------------------------------------------------------------------------


def list_explainer_presets() -> list[dict[str, str]]:
    """Return metadata for built-in 3Blue1Brown + Andrew Ng explainer presets."""
    return [
        {
            "id": "softmax_3b1b",
            "title": "Softmax & Temperature (3B1B + Andrew Ng)",
            "description": "6-scene masterclass: curiosity hook, Boltzmann-to-FlashAttention history, color-coded equation anatomy, live ValueTracker temperature dial, safe max-shift derivation, and rules.",
        },
        {
            "id": "linear_transform",
            "title": "Matrices as Moving Space (Linear Algebra)",
            "description": "5-scene 3Blue1Brown Essence-of-Linear-Algebra lesson with live 2x2 warped coordinate grid, basis vectors, determinant area, and eigenvector anatomy.",
        },
        {
            "id": "gradient_descent",
            "title": "Gradient Descent & Slopes (Live Tangent Dynamics)",
            "description": "5-scene Andrew Ng + 3B1B lesson with Cauchy-to-Adam history, update-rule term anatomy, and a live ValueTracker ball + tangent line rolling down a loss curve.",
        },
        {
            "id": "concept_starter",
            "title": "Blank Concept Template (1 Concept Per Step)",
            "description": "Clean 5-scene pedagogical arc (Hook -> History -> Equation Anatomy -> Live Dynamics -> Summary) ready for any topic.",
        },
    ]


def _build_linear_transform_preset(
    *, topic: str | None, pal: str
) -> ExplainerStoryboardSpec:
    title = topic or "Matrices as Moving Space: Linear Transformations & Eigenvectors"
    return ExplainerStoryboardSpec(
        title=title,
        subtitle="Seeing matrix multiplication as warping space, not a grid of numbers",
        brand_label="LINEAR ALGEBRA",
        output_filename=f"{_slugify(title)}.mp4",
        palette=pal,
        description_summary=(
            "A geometric visual walkthrough of matrices as linear "
            "transformations of space, determinant area scaling, and eigenvectors."
        ),
        key_takeaways=[
            "A matrix records exactly where the unit basis vectors i-hat and j-hat land.",
            "The determinant measures the signed area scaling factor of the warped grid.",
            "Eigenvectors stay on their own span and are simply stretched by lambda.",
        ],
        x_hashtags=[
            "#LinearAlgebra",
            "#MathExplainer",
            "#MachineLearning",
            "#Annolid",
        ],
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title="What Does Multiplying by a Matrix Really Mean?",
                short_tab="Hook",
                eyebrow="STEP 1 · THE GEOMETRIC QUESTION",
                accent="cyan",
                concept_goal="Reframe a matrix from a static table of numbers into a smooth motion of space.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Most of us first meet matrix multiplication as a tedious recipe of rows times columns.",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "What if instead, every matrix is a choreographed motion that stretches, shears, and rotates the entire coordinate plane?",
                    ),
                ],
                payload={
                    "question": "What happens to EVERY point in space when you multiply by a matrix A?",
                    "hero_tex": r"A\,\vec{v} \;=\; x\,\hat{\imath}' \;+\; y\,\hat{\jmath}'",
                    "subtitle": "Track just TWO basis vectors, and the entire plane follows automatically.",
                    "era_note": "From Arthur Cayley's 1858 algebraic memo to every Transformer weight layer today.",
                },
            ),
            StoryboardSceneSpec(
                id="02_history",
                template="history_timeline",
                chapter_title="A Brief History of Linear Transformations",
                short_tab="History",
                eyebrow="STEP 2 · HISTORICAL ORIGIN",
                accent="amber",
                concept_goal="Connect modern matrix layers back to geometric space thinkers.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "In 1844, Hermann Grassmann envisioned linear algebra purely geometrically, as transformations acting directly on space.",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "In 1858, Arthur Cayley formalized matrices as single algebraic objects that compose transformations by multiplication.",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Today, every neural network layer stacks linear grid warps with nonlinear bends to separate complex data.",
                        focus="2",
                    ),
                ],
                payload={
                    "milestones": [
                        {
                            "year": "1844",
                            "person": "Hermann Grassmann",
                            "title": "Geometry First",
                            "detail": "Introduced vector spaces and linear maps as geometric actions on n-dimensional space — long before matrix notation existed.",
                            "color": "#58C4DD",
                            "era_tag": "EXTENSION THEORY",
                        },
                        {
                            "year": "1858",
                            "person": "Arthur Cayley",
                            "title": "Matrix Algebra",
                            "detail": "Packaged linear transformations into compact rectangular arrays so composing two warps became a single matrix product AB.",
                            "color": "#F7D060",
                            "era_tag": "MEMOIR ON MATRICES",
                        },
                        {
                            "year": "2012–Now",
                            "person": "Deep Learning",
                            "title": "Learned Warps",
                            "detail": "Every dense layer, attention projection, and LoRA adapter learns a linear warp that makes data linearly separable.",
                            "color": "#83C167",
                            "era_tag": "NEURAL REPRESENTATIONS",
                        },
                    ]
                },
            ),
            StoryboardSceneSpec(
                id="03_grid_warp",
                template="linear_transform",
                chapter_title="Watch Space Warp: Columns Are Where Basis Vectors Land",
                short_tab="Grid Warp",
                eyebrow="STEP 3 · LIVE GEOMETRIC DYNAMICS",
                accent="green",
                concept_goal="See grid lines stay parallel & evenly spaced while i-hat and j-hat dictate the warp.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Start with the standard coordinate plane: green i-hat points right to one zero, and coral j-hat points up to zero one.",
                        param_target=0.0,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Now smoothly apply the matrix two one, zero one point five. Notice how every grid line stays straight, parallel, and evenly spaced!",
                        param_target=1.0,
                        param_frac_start=0.05,
                        param_frac_end=0.82,
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "The yellow unit square stretches into a parallelogram of area three — that exact number three is the determinant of A!",
                        param_target=1.0,
                        focus="det",
                    ),
                ],
                payload={
                    "matrix": [[2.0, 1.0], [0.0, 1.5]],
                    "matrix_label": r"A = \begin{bmatrix} 2.0 & 1.0 \\ 0.0 & 1.5 \end{bmatrix}",
                    "test_vector": [1.0, 1.0],
                    "x_range": [-4.0, 5.0, 1.0],
                    "y_range": [-3.0, 4.0, 1.0],
                    "insight_note": "Column 1 = landing spot of i-hat (2, 0). Column 2 = landing spot of j-hat (1, 1.5). Area scales by det(A) = 3.0!",
                },
            ),
            StoryboardSceneSpec(
                id="04_eigen_anatomy",
                template="equation_anatomy",
                chapter_title="Anatomy of the Eigenvector Equation",
                short_tab="Av = λv",
                eyebrow="STEP 4 · EQUATION BREAKDOWN",
                accent="violet",
                concept_goal="Break A v = lambda v into four intuitive physical roles, one symbol per beat.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "During a grid warp, almost every vector gets knocked off its original line — except special invariant axes captured by A v equals lambda v.",
                        focus=None,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "A is the full geometric transformation warping all of space at once.",
                        focus="mat_a",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "v is a special non-zero eigenvector whose direction refuses to rotate off its own line.",
                        focus="vec_v",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "And lambda is a single scalar stretch factor telling us how much that axis grows, shrinks, or flips!",
                        focus="lam",
                    ),
                ],
                payload={
                    "equation_name": "THE EIGENVALUE EQUATION",
                    "terms": [
                        {
                            "id": "mat_a",
                            "tex": r"A",
                            "label": "Linear Warp",
                            "intuition": "The transformation matrix moving every point in space simultaneously.",
                            "color": "#58C4DD",
                            "example": r"Our $2\times 2$ shear-stretch matrix $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 0 & 1.5 \end{bmatrix}$.",
                        },
                        {
                            "id": "vec_v",
                            "tex": r"\vec{v}",
                            "label": "Invariant Direction",
                            "intuition": "A special axis that never gets knocked off its own span during the warp.",
                            "color": "#83C167",
                            "example": r"$\vec{v} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$ stays purely horizontal along the $x$-axis!",
                        },
                        {
                            "id": "lam",
                            "tex": r"\lambda",
                            "label": "Stretch Factor",
                            "intuition": "A plain scalar number — replacing a full matrix multiply with simple scaling.",
                            "color": "#F7D060",
                            "example": r"$\lambda = 2.0$ doubles the length of $\begin{bmatrix} 1 \\ 0 \end{bmatrix}$ cleanly.",
                            "operator_before": "=",
                        },
                        {
                            "id": "vec_v_rhs",
                            "tex": r"\vec{v}",
                            "label": "Same Direction",
                            "intuition": r"The output lands right back on the exact line spanned by $\vec{v}$.",
                            "color": "#9A72AC",
                            "example": r"$A\begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 2 \\ 0 \end{bmatrix} = 2\begin{bmatrix} 1 \\ 0 \end{bmatrix}$.",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="05_summary",
                template="summary_takeaways",
                chapter_title="Geometric Intuition You Can Keep Forever",
                short_tab="Summary",
                eyebrow="STEP 5 · MASTER TAKEAWAY",
                accent="teal",
                concept_goal="Consolidate the three geometric anchors of linear transformations.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Whenever you see a matrix equation, picture moving space first and arithmetic second: columns track basis vectors, determinant tracks area, and eigenvectors reveal the hidden axes.",
                    )
                ],
                payload={
                    "master_tex": r"A\,\vec{v} = \lambda\,\vec{v}, \qquad \mathrm{Area}' = |\det(A)| \cdot \mathrm{Area}",
                    "golden_rules": [
                        {
                            "title": "Read Columns as Destinations",
                            "detail": "Column 1 is where i-hat lands; column 2 is where j-hat lands.",
                            "color": "#83C167",
                        },
                        {
                            "title": "Determinant = Area Multiplier",
                            "detail": "det(A) = 0 means space got squished onto a lower-dimensional line or point.",
                            "color": "#F7D060",
                        },
                        {
                            "title": "Eigenvectors Simplify Dynamics",
                            "detail": r"Along an eigenvector, applying $A^n$ reduces to simple scalar multiplication $\lambda^n$.",
                            "color": "#58C4DD",
                        },
                    ],
                },
            ),
        ],
    )


def _build_gradient_descent_preset(
    *, topic: str | None, pal: str
) -> ExplainerStoryboardSpec:
    title = topic or "Gradient Descent Explained: Slopes, Step Sizes & Intuition"
    return ExplainerStoryboardSpec(
        title=title,
        subtitle="One equation, one rolling ball, and the engine behind every trained neural network",
        brand_label="OPTIMIZATION · STEP BY STEP",
        output_filename=f"{_slugify(title)}.mp4",
        palette=pal,
        description_summary=(
            "Step-by-step visual explanation of Gradient "
            "Descent: historical roots from Cauchy to Adam, equation anatomy, and "
            "live tangent-line dynamics."
        ),
        key_takeaways=[
            "The derivative tells you which direction points uphill; subtract it to step downhill.",
            "Learning rate eta scales every step: too tiny stalls, too huge overshoots.",
            "Modern optimizers like Adam adapt the step size per parameter automatically.",
        ],
        x_hashtags=["#GradientDescent", "#DeepLearning", "#Calculus", "#Annolid"],
        characters=[
            HistoricalFigure(
                id="cauchy",
                name="Augustin-Louis Cauchy",
                years="1789–1857",
                location="Paris, France",
                role="Mathematician & Astronomer",
                life_hook="Invented steepest descent in 1847 while calculating stubborn asteroid orbits by hand.",
                color="#58C4DD",
            ),
        ],
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title="How Does a Network Find the Bottom of a Foggy Valley?",
                short_tab="Hook",
                eyebrow="STEP 1 · INTUITION FIRST",
                accent="cyan",
                concept_goal="Frame training as feeling the local slope downhill in the fog.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Imagine standing on a foggy mountain valley with millions of hills, trying to reach the lowest point without a map.",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "All you can feel is the slope beneath your boots — and that single local measurement powers almost all of modern AI.",
                    ),
                ],
                payload={
                    "question": "With millions of weights and no global map, which step lowers the loss?",
                    "hero_tex": r"\theta_{t+1} \;=\; \theta_t \;-\; \eta\,\nabla_{\theta}\mathcal{L}(\theta_t)",
                    "subtitle": "Feel the local slope, take a measured step opposite to it, and repeat.",
                    "era_note": "Invented by Augustin-Louis Cauchy in 1847 to compute planetary orbits!",
                },
            ),
            StoryboardSceneSpec(
                id="02_history",
                template="history_timeline",
                chapter_title="From Planetary Orbits (1847) to Adam",
                short_tab="History",
                eyebrow="STEP 2 · HISTORICAL LINEAGE",
                accent="amber",
                concept_goal="See how astronomers, statisticians, and neural net pioneers refined one simple rule.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "In 1847, Augustin-Louis Cauchy invented steepest descent while calculating astronomical orbits by hand.",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "In 1951, Herbert Robbins and Sutton Monro proved you only need a noisy mini-batch estimate — birthing Stochastic Gradient Descent.",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "In 1986, Backpropagation made computing exact gradients fast across deep layers, and in 2014 Adam added adaptive momentum.",
                        focus="2",
                    ),
                ],
                payload={
                    "milestones": [
                        {
                            "year": "1847",
                            "person": "Augustin-Louis Cauchy",
                            "title": "Steepest Descent",
                            "detail": "Proposed stepping opposite the gradient to solve tough nonlinear astronomy equations iteratively.",
                            "color": "#58C4DD",
                            "era_tag": "ASTRONOMY",
                        },
                        {
                            "year": "1951",
                            "person": "Robbins & Monro",
                            "title": "Stochastic Approximation",
                            "detail": "Proved noisy samples still converge to the optimum — letting models train on massive datasets via mini-batches.",
                            "color": "#F7D060",
                            "era_tag": "SGD",
                        },
                        {
                            "year": "1986 → 2014",
                            "person": "Backprop & Adam",
                            "title": "Deep Learning Scale",
                            "detail": "Reverse-mode autodiff computes millions of partial derivatives in one pass; Adam adapts each weight's learning rate.",
                            "color": "#83C167",
                            "era_tag": "MODERN AI",
                        },
                    ]
                },
            ),
            StoryboardSceneSpec(
                id="03_anatomy",
                template="equation_anatomy",
                chapter_title="Dissecting the Gradient Descent Update Rule",
                short_tab="Equation",
                eyebrow="STEP 3 · EQUATION ANATOMY",
                accent="green",
                concept_goal="Understand each of the 4 symbols in the update rule independently.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Let's break the famous gradient descent equation into four crystal-clear pieces.",
                        focus=None,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "First, theta sub t is our current guess for the model weights.",
                        focus="theta_now",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Next, the gradient nabla L measures the local slope: positive means uphill to the right, negative means downhill to the right.",
                        focus="grad",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "Finally, we multiply by the learning rate eta and SUBTRACT, guaranteeing we always step downhill!",
                        focus="lr",
                    ),
                ],
                payload={
                    "equation_name": "GRADIENT DESCENT UPDATE RULE",
                    "terms": [
                        {
                            "id": "theta_next",
                            "tex": r"\theta_{t+1}",
                            "label": "Next Weights",
                            "intuition": "Updated parameters after one downhill step.",
                            "color": "#5CD0B3",
                            "example": "Moves from 2.50 -> 2.15 toward the valley floor.",
                        },
                        {
                            "id": "theta_now",
                            "tex": r"\theta_t",
                            "label": "Current Guess",
                            "intuition": "Where your model sits on the loss landscape right now.",
                            "color": "#58C4DD",
                            "example": "Start at theta = 2.50 where loss is high.",
                            "operator_before": "=",
                        },
                        {
                            "id": "lr",
                            "tex": r"\eta",
                            "label": "Learning Rate",
                            "intuition": "Step-size dial: too tiny crawls forever; too huge bounces out of the valley!",
                            "color": "#F7D060",
                            "example": "eta = 0.10 takes a smooth controlled stride.",
                            "operator_before": "-",
                        },
                        {
                            "id": "grad",
                            "tex": r"\nabla_{\theta}\mathcal{L}(\theta_t)",
                            "label": "Local Slope",
                            "intuition": "Vector pointing steepest UPHILL — subtracting it sends us strictly DOWNHILL.",
                            "color": "#FC6255",
                            "example": "Positive slope +3.5 -> subtract -> step LEFT!",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="04_live_tangent",
                template="function_dynamics",
                chapter_title="Watch the Tangent Slope Guide the Ball Downhill",
                short_tab="Live Slope",
                eyebrow="STEP 4 · LIVE CALCULUS DYNAMICS",
                accent="amber",
                concept_goal="Watch the tangent line flatten smoothly to zero as x reaches the minimum.",
                story_aside=StoryAside(
                    figure_id="cauchy",
                    anecdote="Cauchy needed to solve 6-variable celestial equations with pen & paper — stepping opposite the slope worked without inverting huge matrices!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Here is a smooth loss valley L of x. Start high on the right at x equals two point six, where the green tangent slope is steep and positive.",
                        param_target=2.6,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Because the slope is positive, subtracting eta times slope pushes x smoothly leftward down the wall!",
                        param_target=0.8,
                        param_frac_start=0.05,
                        param_frac_end=0.85,
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Right at the bottom near zero, the tangent line goes completely horizontal — slope equals zero, and the ball rests at the minimum!",
                        param_target=-0.18,
                        param_frac_start=0.08,
                        param_frac_end=0.85,
                    ),
                ],
                payload={
                    "expr": "0.35 * x**2 + 0.28 * sin(1.6 * x) + 0.45",
                    "x_range": [-3.5, 3.5, 1.0],
                    "y_range": [-0.5, 4.0, 1.0],
                    "x_label": "θ",
                    "y_label": "L(θ)",
                    "param_name": "θ",
                    "param_label": "Current Parameter θ",
                    "param_initial": 2.6,
                    "param_min": -3.0,
                    "param_max": 3.0,
                    "param_fmt": "{:+.2f}",
                    "param_mode": "tangent_x",
                    "fill_under": True,
                    "show_tangent": True,
                    "formula_tex": r"\mathcal{L}(\theta) = 0.35\theta^2 + 0.28\sin(1.6\theta) + 0.45",
                    "insight_note": "Steep tangent => large step! Flat tangent at the valley floor => gradient vanishes and updates settle smoothly.",
                },
            ),
            StoryboardSceneSpec(
                id="05_summary",
                template="summary_takeaways",
                chapter_title="Gradient Descent Master Checklist",
                short_tab="Summary",
                eyebrow="STEP 5 · PRACTICAL RULES",
                accent="teal",
                concept_goal="Retain the three practical rules for diagnosing training curves.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Remember three things when training any model: watch your learning rate schedule, normalize inputs so valleys are round instead of narrow canyons, and inspect loss curves early.",
                    )
                ],
                payload={
                    "master_tex": r"\theta_{t+1} = \theta_t - \eta \nabla_{\theta}\mathcal{L}(\theta_t)",
                    "golden_rules": [
                        {
                            "title": "Tune Learning Rate First",
                            "detail": "Diverging loss means eta is too high; flat sluggish loss means eta is too low.",
                            "color": "#F7D060",
                        },
                        {
                            "title": "Use Mini-Batches (SGD / AdamW)",
                            "detail": "Fast noisy updates escape shallow traps and scale to millions of examples.",
                            "color": "#58C4DD",
                        },
                        {
                            "title": "Warmup + Cosine Decay",
                            "detail": "Start gently while gradients stabilize, then anneal smoothly into the valley floor.",
                            "color": "#83C167",
                        },
                    ],
                },
            ),
        ],
    )


def _build_concept_starter_preset(
    *, topic: str | None, pal: str
) -> ExplainerStoryboardSpec:
    title = topic or "Your Concept Explained Step by Step"
    return ExplainerStoryboardSpec(
        title=title,
        subtitle="Intuition, history, equation anatomy, and live visual dynamics",
        brand_label=f"{(topic or 'CONCEPT').upper()[:18]} · STEP BY STEP",
        output_filename=f"{_slugify(title)}.mp4",
        palette=pal,
        description_summary=f"A step-by-step visual explainer on {title}.",
        key_takeaways=[
            "Start from the real problem and historical motivation.",
            "Break the core equation into named, color-coded pieces.",
            "Watch parameters move continuously to build deep geometric intuition.",
        ],
        x_hashtags=["#MachineLearning", "#Math", "#Annolid"],
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title=f"Why Does {topic or 'This Idea'} Exist?",
                short_tab="Hook",
                eyebrow="STEP 1 · CURIOSITY HOOK",
                accent="cyan",
                concept_goal="Pose the single crisp question this concept solves.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        f"Before writing any equation for {topic or 'this idea'}, let's ask the real question that forced people to invent it.",
                    ),
                ],
                payload={
                    "question": f"What real problem does {topic or 'this concept'} solve?",
                    "hero_tex": r"f(x; \theta) = \frac{1}{1 + e^{-\theta x}}",
                    "subtitle": "One concept per step: intuition first, history second, symbols third.",
                    "era_note": "Replace with your key historical spark or motivating puzzle.",
                },
            ),
            StoryboardSceneSpec(
                id="02_history",
                template="history_timeline",
                chapter_title="Historical Roots & Evolution",
                short_tab="History",
                eyebrow="STEP 2 · ORIGIN STORY",
                accent="amber",
                concept_goal="Ground the idea in the people and breakthroughs that shaped it.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "First came the original breakthrough that framed the problem cleanly.",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Then modern computing scaled the same core idea to real-world systems.",
                        focus="1",
                    ),
                ],
                payload={
                    "milestones": [
                        {
                            "year": "Origin",
                            "person": "Pioneer",
                            "title": "First Discovery",
                            "detail": "Describe the concrete historical problem that sparked the original formulation.",
                            "color": "#58C4DD",
                            "era_tag": "FOUNDATION",
                        },
                        {
                            "year": "Modern Era",
                            "person": "Modern Systems",
                            "title": "Scaled Application",
                            "detail": "Explain how the same core principle powers today's science and AI pipelines.",
                            "color": "#83C167",
                            "era_tag": "TODAY",
                        },
                    ]
                },
            ),
            StoryboardSceneSpec(
                id="03_equation",
                template="equation_anatomy",
                chapter_title="Breaking the Equation into Components",
                short_tab="Anatomy",
                eyebrow="STEP 3 · EQUATION ANATOMY",
                accent="green",
                concept_goal="Explain each term of the main equation one at a time.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Here is the complete formula — let's unpack each colored piece one by one.",
                        focus=None,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "First, the input signal x enters the model.",
                        focus="term_a",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Second, the scale parameter theta controls steepness and sensitivity.",
                        focus="term_b",
                    ),
                ],
                payload={
                    "equation_name": "CORE EQUATION ANATOMY",
                    "terms": [
                        {
                            "id": "term_a",
                            "tex": r"y",
                            "label": "Output",
                            "intuition": "The bounded response produced by the transformation.",
                            "color": "#83C167",
                            "example": "Always lies cleanly between 0 and 1.",
                        },
                        {
                            "id": "term_b",
                            "tex": r"\frac{1}{1 + e^{-\theta x}}",
                            "label": "Smooth Gate",
                            "intuition": "Maps any real score x smoothly into a probability controlled by theta.",
                            "color": "#58C4DD",
                            "example": "At x = 0, output is exactly 0.5.",
                            "operator_before": "=",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="04_dynamics",
                template="function_dynamics",
                chapter_title="Live Parameter Dynamics",
                short_tab="Dynamics",
                eyebrow="STEP 4 · WATCH IT MOVE",
                accent="violet",
                concept_goal="See how turning the key parameter reshapes the curve continuously.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "At moderate slope one, the curve transitions smoothly across zero.",
                        param_target=1.0,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Increase the slope parameter to four, and the curve sharpens into a step!",
                        param_target=4.0,
                    ),
                ],
                payload={
                    "expr": "sigmoid(p * x)",
                    "x_range": [-5.0, 5.0, 1.0],
                    "y_range": [-0.2, 1.2, 0.2],
                    "x_label": "x",
                    "y_label": "σ(θx)",
                    "param_name": "θ",
                    "param_label": "Steepness Parameter θ",
                    "param_initial": 1.0,
                    "param_min": 0.3,
                    "param_max": 5.0,
                    "param_fmt": "{:.2f}",
                    "param_mode": "curve_param",
                    "fill_under": True,
                    "formula_tex": r"\sigma(\theta x) = \frac{1}{1 + e^{-\theta x}}",
                    "insight_note": "One parameter dial turns a gentle probability transition into a crisp binary decision boundary.",
                },
            ),
            StoryboardSceneSpec(
                id="05_summary",
                template="summary_takeaways",
                chapter_title="Master Summary & Key Takeaways",
                short_tab="Summary",
                eyebrow="STEP 5 · RECAP",
                accent="teal",
                concept_goal="Summarize the one visual intuition to carry forward.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Keep the geometric picture in mind, and the algebra becomes effortless to recall and apply.",
                    )
                ],
                payload={
                    "master_tex": r"\sigma(\theta x) = \frac{1}{1 + e^{-\theta x}}",
                    "golden_rules": [
                        {
                            "title": "Start With Intuition",
                            "detail": "Always ask what problem the formula solves before memorizing symbols.",
                            "color": "#58C4DD",
                        },
                        {
                            "title": "Test Extreme Limits",
                            "detail": "Check what happens when parameters go to 0 or infinity.",
                            "color": "#F7D060",
                        },
                        {
                            "title": "Plug In Simple Numbers",
                            "detail": "Concrete checks catch sign and scaling mistakes immediately.",
                            "color": "#83C167",
                        },
                    ],
                },
            ),
        ],
    )


def _build_softmax_3b1b_preset(
    *, topic: str | None, pal: str
) -> ExplainerStoryboardSpec:
    # Default flagship preset: "softmax_3b1b"
    title = topic or "Softmax & Temperature: From Boltzmann's Physics to Modern AI"
    return ExplainerStoryboardSpec(
        title=title,
        subtitle="One concept per step: history, color-coded equation anatomy, live temperature dynamics & safe numerics",
        brand_label="SOFTMAX",
        output_filename=f"{_slugify(title)}.mp4",
        palette=pal,
        description_summary=(
            "A step-by-step visual concept explainer on Softmax: "
            "its 1868 Boltzmann physics origin, color-coded equation anatomy, live "
            "animated temperature dial, and step-by-step Safe Softmax derivation."
        ),
        key_takeaways=[
            "Softmax descends from Ludwig Boltzmann's 1868 statistical physics distribution.",
            "Exponentiating makes every score positive; dividing by the partition sum enforces sum = 1.",
            "Temperature T is a smooth dial from hard argmax (T -> 0) to uniform randomness (T -> inf).",
            "Subtracting max(z) cancels identically and prevents FP16/FP32 overflow.",
        ],
        x_hashtags=["#Softmax", "#DeepLearning", "#MathExplainer", "#Annolid"],
        extra_pronunciations={"Boltzmann": "Bolts-man", "Bridle": "Bry-dul"},
        characters=[
            HistoricalFigure(
                id="boltzmann",
                name="Ludwig Boltzmann",
                years="1844–1906",
                location="Vienna, Austria",
                role="Statistical Physicist",
                life_hook="Fought skeptical peers to prove invisible atoms obey statistical energy laws — giving AI its Temperature T.",
                color="#58C4DD",
            ),
            HistoricalFigure(
                id="bridle",
                name="John S. Bridle",
                years="1989 NATO Workshop",
                location="Malvern, UK",
                role="Speech & Neural Network Pioneer",
                life_hook="Coined 'Softmax' so neural speech recognizers could output smooth probabilities instead of hard winner-take-all.",
                color="#F7D060",
            ),
        ],
        scenes=[
            StoryboardSceneSpec(
                id="01_hook",
                template="title_hook",
                chapter_title="Why Raw Neural Scores Need Softmax",
                short_tab="Hook",
                eyebrow="STEP 1 · THE PUZZLE",
                accent="cyan",
                concept_goal="Feel why raw unconstrained logits cannot be read directly as probabilities.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "At the very tip of an image classifier or a large language model, the network outputs raw scores like two, one, and minus three.",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Those numbers can be negative, huge, or sum to zero — so how do we turn them smoothly into clean probabilities that always add up to one hundred percent?",
                    ),
                ],
                payload={
                    "question": "How do you turn ANY vector of raw scores z = [2.0, 1.0, 0.0] into clean, differentiable probabilities?",
                    "hero_tex": r"p_i \;=\; \frac{e^{z_i / T}}{\sum_{j=1}^{K} e^{z_j / T}}",
                    "subtitle": "Let's unpack the history, every single piece of this equation, and watch Temperature move it live.",
                    "era_note": "A 150-year bridge from 19th-century thermodynamics to Transformer attention.",
                },
            ),
            StoryboardSceneSpec(
                id="02_history",
                template="history_timeline",
                chapter_title="150 Years of Softmax: Boltzmann to FlashAttention",
                short_tab="History",
                eyebrow="STEP 2 · HISTORICAL LINEAGE",
                accent="amber",
                concept_goal="Trace why the exact same formula appeared in physics, neuroscience, and LLMs.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Long before computers, Ludwig Boltzmann wrote this exact exponential ratio in 1868 to describe the energy probabilities of gas molecules — which is why we still call T Temperature!",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Over a century later in 1989, John Bridle brought the formula into neural networks and coined the name Softmax — a smooth, differentiable version of argmax.",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "In 2017, Transformers placed Softmax at the heart of self-attention, and in 2022 FlashAttention computed it in a single streaming SRAM pass!",
                        focus="2",
                    ),
                ],
                payload={
                    "milestones": [
                        {
                            "year": "1868",
                            "person": "Ludwig Boltzmann",
                            "title": "Boltzmann Distribution",
                            "detail": "Derived p_i proportional to exp(-E_i / kT) for gas particles in thermal equilibrium — the literal origin of the Temperature parameter T!",
                            "color": "#58C4DD",
                            "era_tag": "STATISTICAL PHYSICS",
                        },
                        {
                            "year": "1989",
                            "person": "John S. Bridle",
                            "title": "Coined 'Softmax'",
                            "detail": "Introduced probabilistic multi-class neural outputs so classifiers could train end-to-end with cross-entropy loss and smooth gradients.",
                            "color": "#F7D060",
                            "era_tag": "NEURAL NETWORKS",
                        },
                        {
                            "year": "2017–2022",
                            "person": "Attention & FlashAttention",
                            "title": "AI's Routing Engine",
                            "detail": "Softmax turns token dot-products into attention weights; Online Safe Softmax fuses it into fast GPU SRAM tiles.",
                            "color": "#83C167",
                            "era_tag": "MODERN LLMS",
                        },
                    ]
                },
            ),
            StoryboardSceneSpec(
                id="03_equation_anatomy",
                template="equation_anatomy",
                chapter_title="Breaking Down the Softmax Equation Piece by Piece",
                short_tab="Anatomy",
                eyebrow="STEP 3 · EQUATION ANATOMY",
                accent="green",
                concept_goal="Isolate and understand each of the 4 symbols in Softmax one beat at a time.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Never memorize an equation as one monolith — let's pull Softmax apart into four color-coded pieces.",
                        focus=None,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "First, the numerator e to the z_i guarantees every score becomes strictly positive while amplifying the winner exponentially.",
                        focus="exp_num",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Second, the denominator sums every class exponential — physicists call it the partition function — normalizing the vector so all probabilities add up to exactly one.",
                        focus="denom",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "Third, dividing logits by Temperature T lets us smoothly tune confidence from razor-sharp argmax to flat uniform exploration!",
                        focus="temp_t",
                    ),
                ],
                payload={
                    "equation_name": "COLOR-CODED SOFTMAX ANATOMY",
                    "terms": [
                        {
                            "id": "prob_out",
                            "tex": r"p_i",
                            "label": "Class Probability",
                            "intuition": "Clean probability strictly inside (0, 1) — every class gets a fair share summing to 1.",
                            "color": "#5CD0B3",
                            "example": "For z = [2, 1, 0], Cat gets 66.5%, Dog 24.5%, Fox 9.0%.",
                        },
                        {
                            "id": "exp_num",
                            "tex": r"e^{z_i}",
                            "label": "Positive Amplifier",
                            "intuition": r"Maps any real logit $(-\infty, +\infty)$ into strictly positive territory ($> 0$) and boosts larger scores faster.",
                            "color": "#83C167",
                            "example": r"$e^2 = 7.39$, $e^1 = 2.72$, $e^0 = 1.00$ — zero negatives!",
                            "operator_before": "=",
                        },
                        {
                            "id": "denom",
                            "tex": r"/\;\sum_{j=1}^{K} e^{z_j}",
                            "label": "Partition Sum",
                            "intuition": r"Total weight budget across all $K$ competing classes — dividing enforces $\sum_i p_i = 1$.",
                            "color": "#58C4DD",
                            "example": r"$7.39 + 2.72 + 1.00 = 11.11 \Rightarrow 7.39 / 11.11 = 66.5\%$!",
                        },
                        {
                            "id": "temp_t",
                            "tex": r"(z_i \leftarrow z_i / T)",
                            "label": "Temperature Dial",
                            "intuition": "Boltzmann's thermostat: low T freezes onto the top choice; high T melts probabilities toward uniform.",
                            "color": "#F7D060",
                            "example": "T = 0.25 pushes Cat from 66.5% up to 98.2%!",
                            "operator_before": r"\quad",
                        },
                    ],
                },
            ),
            StoryboardSceneSpec(
                id="04_live_temperature",
                template="intuition_visual",
                chapter_title="Watch Temperature T Reshape Probabilities Live",
                short_tab="Live Dial",
                eyebrow="STEP 4 · LIVE VALUETRACKER DYNAMICS",
                accent="amber",
                concept_goal="Experience continuous temperature scaling on fixed logits z = [2.0, 1.0, 0.0].",
                story_aside=StoryAside(
                    figure_id="boltzmann",
                    anecdote="Why is it called 'Temperature'? Boltzmann showed hot gas molecules explore high energies freely while cold gas freezes into the lowest state!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Keep the exact same logits two, one, and zero, and watch our live Temperature dial starting at standard T equals one point zero.",
                        param_target=1.0,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Cool Temperature smoothly down toward zero point two five — Cat surges past ninety-eight percent as Softmax approaches hard argmax!",
                        param_target=0.25,
                        param_frac_start=0.05,
                        param_frac_end=0.82,
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Now heat Temperature all the way up to four point five — the bars melt smoothly toward uniform thirty-three percent each for creative sampling!",
                        param_target=4.5,
                        param_frac_start=0.06,
                        param_frac_end=0.85,
                    ),
                ],
                payload={
                    "mode": "softmax_bars",
                    "prompt": "Fixed raw logits z = [2.0, 1.0, 0.0] — only Temperature T moves!",
                    "param_label": "Temperature T",
                    "param_initial": 1.0,
                    "param_min": 0.2,
                    "param_max": 5.0,
                    "param_fmt": "T = {:.2f}",
                    "logits": [
                        {"label": "Cat (z=2.0)", "value": 2.0, "color": "#83C167"},
                        {"label": "Dog (z=1.0)", "value": 1.0, "color": "#58C4DD"},
                        {"label": "Fox (z=0.0)", "value": 0.0, "color": "#F7D060"},
                    ],
                    "insight_note": "Low T -> confident, deterministic argmax. High T -> high-entropy exploration & distillation dark knowledge.",
                },
            ),
            StoryboardSceneSpec(
                id="05_safe_derivation",
                template="equation_derivation",
                chapter_title="Safe Softmax: Why Subtracting max(z) Never Changes the Answer",
                short_tab="Safe Math",
                eyebrow="STEP 5 · STEP-BY-STEP DERIVATION",
                accent="red",
                concept_goal="Derive the numerical max-shift trick in three clean algebraic steps.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "In 16-bit float, exp of just twelve already overflows to infinity! Let's fix it using pure algebra.",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Multiply top and bottom by e to the minus m, where m is the maximum logit — multiplying by one changes nothing!",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Combine exponents: every shifted logit z_i minus m is now less than or equal to zero, so overflow becomes mathematically impossible!",
                        focus="2",
                    ),
                ],
                payload={
                    "steps": [
                        {
                            "title": "Naive Textbook Formula",
                            "tex": r"p_i \;=\; \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}",
                            "accent": "#FC6255",
                            "highlight_note": "Danger: z = [1002, 1001, 1000] -> exp(z) = [inf, inf, inf] -> NaN!",
                        },
                        {
                            "title": "Multiply Top & Bottom by e^{-m}",
                            "reason": "Let m = max(z); factor e^{-m} / e^{-m} = 1",
                            "tex": r"p_i \;=\; \frac{e^{-m}\, e^{z_i}}{e^{-m} \sum_{j=1}^{K} e^{z_j}}",
                            "accent": "#F7D060",
                            "highlight_note": "Shift invariance: adding any constant to every logit cancels identically.",
                        },
                        {
                            "title": "Safe Softmax Identity",
                            "reason": "Combine powers: e^{-m} e^{z_i} = e^{z_i - m}",
                            "tex": r"p_i \;=\; \frac{e^{z_i - m}}{\sum_{j=1}^{K} e^{z_j - m}} \qquad (z_i - m \leq 0)",
                            "accent": "#83C167",
                            "highlight_note": "Every exponential lies in (0, 1] and denominator >= 1.0 -> ZERO overflow, ZERO NaN!",
                        },
                    ]
                },
            ),
            StoryboardSceneSpec(
                id="06_summary",
                template="summary_takeaways",
                chapter_title="Softmax Master Reference & 3 Golden Rules",
                short_tab="Summary",
                eyebrow="STEP 6 · TAKEAWAY",
                accent="teal",
                concept_goal="Leave the viewer with one unified mental model and three bug-free coding habits.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "From Boltzmann's 1868 thermodynamics to FlashAttention, Softmax is one simple idea: exponentiate, shift by the max for safety, and normalize by the sum. Thanks for watching!",
                    )
                ],
                payload={
                    "master_tex": r"p_i(T) \;=\; \frac{e^{(z_i - m)/T}}{\sum_{j=1}^{K} e^{(z_j - m)/T}}, \qquad \frac{\partial \mathcal{L}}{\partial z_i} = p_i - y_i",
                    "golden_rules": [
                        {
                            "title": "Always Subtract max(z)",
                            "detail": "Prevents FP16/FP32 overflow and 0/0 underflow with zero mathematical change.",
                            "color": "#83C167",
                        },
                        {
                            "title": "Feed Raw Logits to CrossEntropyLoss",
                            "detail": "Never pass pre-softmaxed probabilities; let PyTorch fuse LogSumExp cleanly.",
                            "color": "#58C4DD",
                        },
                        {
                            "title": "Mask Invalid Tokens With -inf",
                            "detail": r"$e^{-\infty} = 0.0$ drops padded positions cleanly; masking with $0$ leaves $e^0 = 1.0$!",
                            "color": "#F7D060",
                        },
                    ],
                },
            ),
        ],
    )


def build_explainer_preset(
    preset: str = "softmax_3b1b",
    *,
    topic: str | None = None,
    palette: str = "3b1b_classic",
) -> ExplainerStoryboardSpec:
    """Build a complete, ready-to-preview 3Blue1Brown + Andrew Ng explainer storyboard."""
    key = str(preset or "softmax_3b1b").strip().lower()
    pal = palette if palette in SUPPORTED_EXPLAINER_PALETTES else "3b1b_classic"
    builders = {
        "linear_transform": _build_linear_transform_preset,
        "gradient_descent": _build_gradient_descent_preset,
        "concept_starter": _build_concept_starter_preset,
    }
    builder = builders.get(key, _build_softmax_3b1b_preset)
    return builder(topic=topic, pal=pal)


def generate_explainer_script(
    storyboard_filename: str = "storyboard.json",
    *,
    title: str = "Concept Explained Step by Step",
) -> str:
    """Generate a clean, concise runnable Python driver script for an explainer project."""
    safe_title = (
        str(title or "Concept Explained Step by Step")
        .replace("\\", "\\\\")
        .replace('"""', "'''")
        .replace("\r", " ")
        .replace("\n", " ")
    )
    return f'''#!/usr/bin/env python3
"""3Blue1Brown / Andrew Ng style animated concept explainer driver for:
{safe_title}

Workflow:
  1. Fast visual QA + per-beat contact sheets (1s, 100% sandboxed):
       QT_QPA_PLATFORM=offscreen .venv/bin/python build_video.py --qa-only --qa-per-beat --silent
  2. Synthesize narration with Annolid's active Voice Studio settings:
       QT_QPA_PLATFORM=offscreen .venv/bin/python build_video.py --synthesize-only
  3. Final 1080p render (reuses cached beats; editing 1 beat only re-synthesizes that beat):
       QT_QPA_PLATFORM=offscreen .venv/bin/python build_video.py --reuse-voiceover
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from annolid.domain.explainer_video import (
    load_explainer_storyboard,
    validate_explainer_storyboard,
)
from annolid.services.explainer_storyboard import (
    render_explainer_storyboard,
    synthesize_storyboard_narration,
)

OUT_DIR = Path(__file__).resolve().parent
SPEC_PATH = OUT_DIR / {storyboard_filename!r}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 3B1B / Andrew Ng concept explainer video.")
    parser.add_argument("--spec", default=str(SPEC_PATH), help="Path to storyboard JSON/YAML.")
    parser.add_argument("--qa-only", action="store_true", help="Write QA stills & thumbnail only (no MP4).")
    parser.add_argument("--qa-per-beat", action="store_true", help="Also write per-beat stills & contact sheets.")
    parser.add_argument("--synthesize-only", action="store_true", help="Synthesize beat narration & timeline only.")
    parser.add_argument("--reuse-voiceover", action="store_true", help="Reuse cached beat WAVs / timeline.")
    parser.add_argument("--silent", action="store_true", help="Use deterministic silent timing.")
    parser.add_argument("--profile", default=None, help="Optional Annolid voice profile override.")
    parser.add_argument("--fps", type=int, default=None, help="Override FPS.")
    args = parser.parse_args()

    spec_file = Path(args.spec).expanduser().resolve()
    spec = load_explainer_storyboard(spec_file)
    audit = validate_explainer_storyboard(spec)
    if not audit.ok:
        raise SystemExit("Storyboard validation failed:\\n" + "\\n".join(audit.errors))
    for warn in audit.warnings:
        print(f"[pedagogy tip] {{warn}}")

    if args.synthesize_only:
        res = synthesize_storyboard_narration(
            spec,
            OUT_DIR,
            reuse_existing=bool(args.reuse_voiceover),
            silent=bool(args.silent),
            profile=args.profile,
        )
        print(json.dumps({{"timeline": str(res.timeline_path), "duration_s": round(res.total_duration_s, 2)}}, indent=2))
        return 0

    result = render_explainer_storyboard(
        spec_file,
        OUT_DIR,
        qa_only=bool(args.qa_only),
        qa_per_beat=bool(args.qa_per_beat),
        reuse_voiceover=bool(args.reuse_voiceover),
        silent=bool(args.silent),
        profile=args.profile,
        fps=args.fps,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


__all__ = [
    "ExplainerAuditReport",
    "ExplainerStoryboardSpec",
    "HistoricalFigure",
    "SUPPORTED_EXPLAINER_PALETTES",
    "SUPPORTED_EXPLAINER_TEMPLATES",
    "StoryAside",
    "StoryboardBeatSpec",
    "StoryboardSceneSpec",
    "TEMPLATE_DESCRIPTIONS",
    "build_explainer_preset",
    "collect_explainer_latex_expressions",
    "collect_explainer_referenced_paths",
    "compile_safe_math_expr",
    "generate_explainer_script",
    "list_explainer_presets",
    "load_explainer_storyboard",
    "save_explainer_storyboard",
    "validate_explainer_storyboard",
]
