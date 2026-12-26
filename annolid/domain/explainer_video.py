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
    "act_interlude",
    "prediction_challenge",
    "history_timeline",
    "discovery_story",
    "case_study",
    "intuition_visual",
    "equation_notation",
    "equation_anatomy",
    "equation_derivation",
    "function_dynamics",
    "linear_transform",
    "scene_3d",
    "pipeline_flow",
    "comparison_split",
    "summary_takeaways",
)

SUPPORTED_RIBBON_STYLES: tuple[str, ...] = (
    "auto",
    "tabs",
    "chapters",
    "acts",
    "minimal",
)

SUPPORTED_SCENE_TRANSITIONS: tuple[str, ...] = (
    "crossfade",
    "dip_to_black",
    "slide_left",
)

SUPPORTED_STORY_KINDS: tuple[str, ...] = (
    "origin",
    "eureka",
    "failure",
    "triumph",
    "near_miss",
    "rivalry",
    "paradox",
)

TEMPLATE_DESCRIPTIONS: dict[str, str] = {
    "title_hook": "Curiosity-first opening hook with hero question, glowing formula teaser, and era context.",
    "act_interlude": "Full-stage cinematic documentary Act break card with headline, curiosity hook, optional formula teaser, and upcoming chapter roadmap.",
    "prediction_challenge": "Interactive viewer intuition challenge posing 2–4 choices, crossing out the common trap, and revealing the surprising verified mathematical payoff.",
    "history_timeline": "Optional multi-era visual recap rail (prefer weaving history naturally across concept scenes via story_aside, discovery_story, or case_study).",
    "discovery_story": "Archival discovery vignette pairing a scientist portrait medallion, Ken Burns picture plate, life story/quote, and its mathematical link.",
    "case_study": "Real-world scientific or engineering triumph, failure, near-miss, or rivalry story revealing the stakes, hidden math cause, and lesson beat by beat.",
    "intuition_visual": "Concrete 1-concept intuition visual with live ValueTracker parameter dial, morphing bars, or number line.",
    "equation_notation": "Dedicated uncrowded equation stage paired with a color-coded LaTeX notation & symbol glossary spotlighted beat by beat.",
    "equation_anatomy": "Dissect one hard equation into color-coded LaTeX components, spotlighting ONE term per beat with brace & example.",
    "equation_derivation": "Step-by-step algebraic derivation with progressive Write reveal and transformation reason pills.",
    "function_dynamics": "3Blue1Brown NumberPlane with live ValueTracker-driven curve, shaded area, Riemann bars, or sliding tangent slope.",
    "linear_transform": "3Blue1Brown Essence of Linear Algebra 2x2 grid warping with animated basis vectors and determinant area.",
    "scene_3d": "Interactive 3D Manim-style camera stage for surfaces z=f(x,y), parametric curves/surfaces, 3D vector fields, 3x3 matrix warps, solids, or Three.js WebGL clips.",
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

_ALLOWED_VAR_NAMES = frozenset(
    {
        "x",
        "y",
        "z",
        "u",
        "v",
        "r",
        "theta",
        "phi",
        "p",
        "t",
        "T",
        "a",
        "b",
        "k",
        "mu",
        "sigma",
    }
)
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


def compile_safe_math_expr_nd(expr: str) -> Callable[..., float]:
    """Compile a safe multi-variable math expression for 3D surfaces, curves, and fields.

    Supports ``x, y, z, u, v, t, r, theta, phi`` plus animated ``ValueTracker``
    parameter ``p`` (aliased as ``T, a, k, mu, sigma``). Automatically computes
    polar ``r = hypot(x, y)`` and ``theta = atan2(y, x)`` unless explicitly passed.
    Rejects arbitrary code execution via strict AST node whitelisting.
    """
    raw = str(expr or "").strip()
    if not raw or len(raw) > 280:
        raise ValueError("Math expression must be 1–280 characters.")
    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math syntax in {raw!r}: {exc.msg}") from exc
    _validate_math_ast(tree)

    def _fn(
        *,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        u: float = 0.0,
        v: float = 0.0,
        t: float | None = None,
        p: float = 1.0,
        r: float | None = None,
        theta: float | None = None,
        phi: float = 0.0,
    ) -> float:
        xf, yf, zf = float(x), float(y), float(z)
        pf = float(p)
        env = {
            "x": xf,
            "y": yf,
            "z": zf,
            "u": float(u),
            "v": float(v),
            "r": float(r) if r is not None else math.hypot(xf, yf),
            "theta": float(theta) if theta is not None else math.atan2(yf, xf),
            "phi": float(phi),
            "p": pf,
            "T": pf,
            "t": pf if t is None else float(t),
            "a": pf,
            "b": 0.0,
            "k": pf,
            "mu": pf,
            "sigma": max(abs(pf), 1e-3),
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
    """Woven human/discovery or real-world outcome cameo embedded inside any scene."""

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
    story_kind: str = ""
    badge: str = ""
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
            "story_kind",
            "badge",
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
            story_kind=str(data.get("story_kind") or ""),
            badge=str(data.get("badge") or ""),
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
    act: str = ""
    transition: str = "crossfade"
    lead_in_s: float = 0.45
    tail_pad_s: float = 0.75
    beats: list[StoryboardBeatSpec] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    story_aside: StoryAside | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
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
        if str(self.act or "").strip():
            out["act"] = str(self.act).strip()
        if str(self.transition or "crossfade").strip().lower() != "crossfade":
            out["transition"] = str(self.transition).strip().lower()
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
            act=str(data.get("act") or ""),
            transition=str(data.get("transition") or "crossfade").strip().lower(),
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
    ribbon_style: str = "auto"
    ambient_motion: bool = True
    include_intro: bool = True
    include_outro: bool = True
    bookend_music: bool = True
    background_music: str = ""
    fps: int = 30
    crf: int = 18
    xfade_s: float = 0.40
    description_summary: str = ""
    key_takeaways: list[str] = field(default_factory=list)
    x_hashtags: list[str] = field(default_factory=list)
    extra_pronunciations: dict[str, str] = field(default_factory=dict)
    characters: list[HistoricalFigure] = field(default_factory=list)
    scenes: list[StoryboardSceneSpec] = field(default_factory=list)
    schema_version: str = "2.2"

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
        if str(self.ribbon_style or "auto").strip().lower() != "auto":
            out["ribbon_style"] = str(self.ribbon_style).strip().lower()
        if not bool(self.ambient_motion):
            out["ambient_motion"] = False
        if not bool(self.include_intro):
            out["include_intro"] = False
        if not bool(self.include_outro):
            out["include_outro"] = False
        if not bool(self.bookend_music):
            out["bookend_music"] = False
        if str(self.background_music or "").strip():
            out["background_music"] = str(self.background_music).strip()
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
            ribbon_style=str(data.get("ribbon_style") or "auto").strip().lower(),
            ambient_motion=bool(data.get("ambient_motion", True)),
            include_intro=bool(data.get("include_intro", True)),
            include_outro=bool(data.get("include_outro", True)),
            bookend_music=bool(data.get("bookend_music", True)),
            background_music=str(data.get("background_music") or "").strip(),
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
            schema_version=str(data.get("schema_version") or "2.2"),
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
    raw_bgm = str(spec.background_music or "").strip()
    if raw_bgm and raw_bgm.lower() not in {"documentary", "sizzle", "none", "off"}:
        refs.append(
            ("background_music", _resolve_storyboard_asset_path(raw_bgm, base_dir))
        )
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
            for key in ("portrait_path", "picture_path", "threejs_clip_path"):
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


def _iter_payload_seq(value: Any) -> Sequence[Any]:
    """Return ``value`` as a sequence when it is a list/tuple, otherwise ``()``."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    return ()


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
            "cause_tex",
            "tex",
            "master_tex",
            "left_tex",
            "right_tex",
            "matrix_label",
        ):
            val = str(pl.get(key) or "").strip()
            if val:
                exprs.append((f"{sc.id}.{key}", val))
        for idx, tm in enumerate(_iter_payload_seq(pl.get("terms"))):
            if isinstance(tm, Mapping) and str(tm.get("tex") or "").strip():
                exprs.append((f"{sc.id}.terms[{idx}].tex", str(tm["tex"]).strip()))
        for idx, st in enumerate(_iter_payload_seq(pl.get("steps"))):
            if isinstance(st, Mapping) and str(st.get("tex") or "").strip():
                exprs.append((f"{sc.id}.steps[{idx}].tex", str(st["tex"]).strip()))
        for idx, nt in enumerate(_iter_payload_seq(pl.get("notation"))):
            if isinstance(nt, Mapping):
                sym = str(nt.get("symbol_tex") or nt.get("symbol") or "").strip()
                if sym:
                    exprs.append((f"{sc.id}.notation[{idx}].symbol_tex", sym))
        for idx, ms in enumerate(_iter_payload_seq(pl.get("milestones"))):
            if isinstance(ms, Mapping) and str(ms.get("formula_tex") or "").strip():
                exprs.append(
                    (
                        f"{sc.id}.milestones[{idx}].formula_tex",
                        str(ms["formula_tex"]).strip(),
                    )
                )
        for idx, lbl in enumerate(_iter_payload_seq(pl.get("labels_3d"))):
            if isinstance(lbl, Mapping) and str(lbl.get("tex") or "").strip():
                exprs.append((f"{sc.id}.labels_3d[{idx}].tex", str(lbl["tex"]).strip()))
    return exprs


def _validate_scene_3d_payload(
    sc_id: str,
    pl: Mapping[str, Any],
    errors: list[str],
) -> None:
    """Validate ``scene_3d`` template payload fields and safe 3D math syntax."""
    mode = str(pl.get("mode") or "surface").strip().lower()
    valid_3d_modes = {
        "surface",
        "parametric_surface",
        "parametric_curve",
        "vector_field_3d",
        "linear_transform_3d",
        "solid",
        "threejs_clip",
    }
    if mode not in valid_3d_modes:
        errors.append(
            f"Scene '{sc_id}' (scene_3d) has unsupported mode {mode!r}; choose from {', '.join(sorted(valid_3d_modes))}."
        )
        return
    if mode == "surface":
        expr = str(pl.get("expr") or "").strip()
        if not expr:
            errors.append(f"Scene '{sc_id}' (scene_3d surface) requires payload.expr.")
        else:
            try:
                compile_safe_math_expr_nd(expr)
            except ValueError as exc:
                errors.append(f"Scene '{sc_id}' invalid payload.expr: {exc}")
        m_expr = str(pl.get("morph_expr") or "").strip()
        if m_expr:
            try:
                compile_safe_math_expr_nd(m_expr)
            except ValueError as exc:
                errors.append(f"Scene '{sc_id}' invalid payload.morph_expr: {exc}")
    elif mode in ("parametric_surface", "parametric_curve"):
        for axis_k in ("x_expr", "y_expr", "z_expr"):
            expr = str(pl.get(axis_k) or "").strip()
            if not expr:
                errors.append(
                    f"Scene '{sc_id}' (scene_3d {mode}) requires payload.{axis_k}."
                )
            else:
                try:
                    compile_safe_math_expr_nd(expr)
                except ValueError as exc:
                    errors.append(f"Scene '{sc_id}' invalid payload.{axis_k}: {exc}")
    elif mode == "vector_field_3d":
        for axis_k in ("fx_expr", "fy_expr", "fz_expr"):
            expr = str(pl.get(axis_k) or "").strip()
            if not expr:
                errors.append(
                    f"Scene '{sc_id}' (scene_3d vector_field_3d) requires payload.{axis_k}."
                )
            else:
                try:
                    compile_safe_math_expr_nd(expr)
                except ValueError as exc:
                    errors.append(f"Scene '{sc_id}' invalid payload.{axis_k}: {exc}")
    elif mode == "linear_transform_3d":
        mat = pl.get("matrix")
        if (
            not isinstance(mat, Sequence)
            or len(mat) != 3
            or any(not isinstance(row, Sequence) or len(row) != 3 for row in mat)
        ):
            errors.append(
                f"Scene '{sc_id}' (scene_3d linear_transform_3d) requires a 3x3 payload.matrix."
            )
    elif mode == "solid":
        solid_kind = str(pl.get("solid") or "torus").strip().lower()
        if solid_kind not in {"sphere", "torus", "cylinder", "cone", "cube"}:
            errors.append(
                f"Scene '{sc_id}' (scene_3d solid) unsupported payload.solid {solid_kind!r}."
            )
    elif mode == "threejs_clip":
        if not str(pl.get("threejs_clip_path") or "").strip():
            errors.append(
                f"Scene '{sc_id}' (scene_3d threejs_clip) requires payload.threejs_clip_path."
            )


def _check_scene_raw_math_copy(
    sc: StoryboardSceneSpec,
    pl: Mapping[str, Any],
    warnings: list[str],
) -> int:
    """Warn if plain prose card fields contain unrendered raw matrices or math scripts."""
    copy_fields: list[tuple[str, str]] = []
    for k in (
        "question",
        "subtitle",
        "hook_question",
        "explanation",
        "insight_note",
        "takeaway",
        "math_note",
        "synthesis_note",
        "what_happened",
        "stakes",
        "math_cause",
        "resolution",
    ):
        if str(pl.get(k) or "").strip():
            copy_fields.append((k, str(pl[k])))
    if sc.story_aside is not None:
        for ak in ("anecdote", "quote"):
            aval = str(getattr(sc.story_aside, ak, "") or "").strip()
            if aval:
                copy_fields.append((f"story_aside.{ak}", aval))
    for idx, opt in enumerate(_iter_payload_seq(pl.get("options"))):
        if str(opt or "").strip():
            copy_fields.append((f"options[{idx}]", str(opt)))
    for idx, tm in enumerate(_iter_payload_seq(pl.get("terms"))):
        if isinstance(tm, Mapping):
            for tk in ("intuition", "example"):
                if str(tm.get(tk) or "").strip():
                    copy_fields.append((f"terms[{idx}].{tk}", str(tm[tk])))
    for idx, st in enumerate(_iter_payload_seq(pl.get("steps"))):
        if isinstance(st, Mapping) and str(st.get("highlight_note") or "").strip():
            copy_fields.append(
                (f"steps[{idx}].highlight_note", str(st["highlight_note"]))
            )
    for idx, rl in enumerate(_iter_payload_seq(pl.get("golden_rules"))):
        if isinstance(rl, Mapping) and str(rl.get("detail") or "").strip():
            copy_fields.append((f"golden_rules[{idx}].detail", str(rl["detail"])))
    for fname, fval in copy_fields:
        raw_hit = _has_raw_unrendered_math(fval)
        if raw_hit:
            warnings.append(
                f"Scene '{sc.id}' field '{fname}' contains unrendered math {raw_hit!r} — wrap equations, matrices, and symbols in $...$ LaTeX."
            )
            return 1
    return 0


def _validate_scene_template_payload(
    sc: StoryboardSceneSpec,
    pl: Mapping[str, Any],
    raw_notation: Sequence[Any],
    focused_ids: set[str],
    errors: list[str],
    warnings: list[str],
) -> int:
    """Validate template-specific payloads and return incremented crowded-scene count."""
    crowded = 0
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
                errors.append(f"Scene '{sc.id}' notation[{n_idx}] must be an object.")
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
            crowded += 1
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
            crowded += 1
            warnings.append(
                f"Scene '{sc.id}' (equation_derivation) has {len(steps)} steps (>4) — split long derivations across two slides for generous breathing room."
            )
    elif sc.template == "act_interlude":
        if not str(pl.get("title") or sc.chapter_title or "").strip():
            errors.append(f"Scene '{sc.id}' (act_interlude) requires a title.")
    elif sc.template == "prediction_challenge":
        if not str(pl.get("question") or "").strip():
            errors.append(
                f"Scene '{sc.id}' (prediction_challenge) requires payload.question."
            )
        opts = [
            str(o).strip()
            for o in _iter_payload_seq(pl.get("options"))
            if str(o or "").strip()
        ]
        if len(opts) < 2:
            errors.append(
                f"Scene '{sc.id}' (prediction_challenge) requires at least 2 payload.options."
            )
        elif len(opts) > 4:
            crowded += 1
            warnings.append(
                f"Scene '{sc.id}' (prediction_challenge) has {len(opts)} options (>4) — keep 2–4 crisp options for fast visual scanning."
            )
    elif sc.template == "history_timeline":
        ms = list(pl.get("milestones") or ())
        if not ms:
            errors.append(
                f"Scene '{sc.id}' (history_timeline) requires non-empty payload.milestones."
            )
        elif len(ms) > 5:
            crowded += 1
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
    elif sc.template == "case_study":
        has_incident = bool(
            str(pl.get("what_happened") or "").strip()
            or str(pl.get("stakes") or "").strip()
            or str(pl.get("anecdote") or "").strip()
        )
        if not has_incident:
            errors.append(
                f"Scene '{sc.id}' (case_study) requires payload.what_happened or payload.stakes."
            )
        ckind = str(pl.get("story_kind") or "").strip().lower()
        if ckind and ckind not in SUPPORTED_STORY_KINDS:
            warnings.append(
                f"Scene '{sc.id}' (case_study) uses unknown story_kind {ckind!r}; choose from {', '.join(SUPPORTED_STORY_KINDS)}."
            )
    elif sc.template == "function_dynamics":
        expr = str(pl.get("expr") or "").strip()
        if not expr:
            errors.append(f"Scene '{sc.id}' (function_dynamics) requires payload.expr.")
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
                errors.append(f"Scene '{sc.id}' invalid payload.secondary_expr: {exc}")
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
    elif sc.template == "scene_3d":
        _validate_scene_3d_payload(sc.id, pl, errors)
    elif sc.template == "pipeline_flow":
        nodes = list(pl.get("nodes") or ())
        if not nodes:
            errors.append(
                f"Scene '{sc.id}' (pipeline_flow) requires non-empty payload.nodes."
            )
        elif len(nodes) > 5:
            crowded += 1
            warnings.append(
                f"Scene '{sc.id}' (pipeline_flow) has {len(nodes)} nodes (>5) — split into two slides so labels never crowd."
            )
    elif sc.template == "comparison_split":
        lpts = list(pl.get("left_points") or ())
        rpts = list(pl.get("right_points") or ())
        if len(lpts) > 4 or len(rpts) > 4:
            crowded += 1
            warnings.append(
                f"Scene '{sc.id}' (comparison_split) has >4 bullets in a column — keep <=3–4 concise points per side or add a follow-up slide."
            )
    elif sc.template == "summary_takeaways":
        rules = list(pl.get("golden_rules") or ())
        if len(rules) > 4:
            crowded += 1
            warnings.append(
                f"Scene '{sc.id}' (summary_takeaways) has {len(rules)} rules (>4) — keep 3–4 crisp rules per slide."
            )
    return crowded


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
    if str(spec.ribbon_style or "auto").strip().lower() not in SUPPORTED_RIBBON_STYLES:
        errors.append(
            f"Unsupported ribbon_style {spec.ribbon_style!r}. Choose from: {', '.join(SUPPORTED_RIBBON_STYLES)}."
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
    has_case_study_or_stakes = False
    has_prediction_challenge = False
    crowded_scenes_count = 0
    raw_math_hits = 0
    story_scenes_count = 0
    woven_story_scenes_count = 0
    history_timeline_ids: list[str] = []
    story_kinds_used: set[str] = set()
    acts_seen: list[str] = []
    consecutive_static = 0
    max_consecutive_static = 0
    stakes_kinds = frozenset({"failure", "triumph", "near_miss", "rivalry", "paradox"})
    static_templates = frozenset(
        {
            "equation_notation",
            "equation_anatomy",
            "equation_derivation",
            "comparison_split",
            "summary_takeaways",
        }
    )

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
        if (
            str(sc.transition or "crossfade").strip().lower()
            not in SUPPORTED_SCENE_TRANSITIONS
        ):
            errors.append(
                f"Scene '{sc.id}' uses unsupported transition {sc.transition!r}; choose from {', '.join(SUPPORTED_SCENE_TRANSITIONS)}."
            )
        if str(sc.act or "").strip():
            act_clean = str(sc.act).strip()
            if act_clean not in acts_seen:
                acts_seen.append(act_clean)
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

        if sc.template in static_templates:
            consecutive_static += 1
            max_consecutive_static = max(max_consecutive_static, consecutive_static)
        else:
            consecutive_static = 0

        if sc.template == "prediction_challenge":
            has_prediction_challenge = True
            has_dynamics = True
        elif sc.template == "history_timeline":
            has_history = True
            story_scenes_count += 1
            history_timeline_ids.append(sc.id)
        elif sc.template == "discovery_story":
            has_history = True
            story_scenes_count += 1
            woven_story_scenes_count += 1
            dkind = (
                str((sc.payload or {}).get("story_kind") or "eureka").strip().lower()
            )
            if dkind:
                story_kinds_used.add(dkind)
                if dkind in stakes_kinds:
                    has_case_study_or_stakes = True
        elif sc.template == "case_study":
            has_history = True
            has_case_study_or_stakes = True
            story_scenes_count += 1
            woven_story_scenes_count += 1
            ckind = (
                str((sc.payload or {}).get("story_kind") or "failure").strip().lower()
            )
            if ckind:
                story_kinds_used.add(ckind)
        if sc.story_aside is not None and (
            sc.story_aside.anecdote
            or sc.story_aside.quote
            or sc.story_aside.figure_id
            or sc.story_aside.name
        ):
            has_history = True
            if sc.template not in ("history_timeline", "discovery_story", "case_study"):
                story_scenes_count += 1
                woven_story_scenes_count += 1
            akind = str(sc.story_aside.story_kind or "").strip().lower()
            if akind:
                if akind not in SUPPORTED_STORY_KINDS:
                    warnings.append(
                        f"Scene '{sc.id}' story_aside uses unknown story_kind {akind!r}; choose from {', '.join(SUPPORTED_STORY_KINDS)}."
                    )
                else:
                    story_kinds_used.add(akind)
                    if akind in stakes_kinds:
                        has_case_study_or_stakes = True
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
            "scene_3d",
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

        pl = sc.payload or {}
        if any(
            str(pl.get(k) or "").strip()
            for k in (
                "hero_tex",
                "formula_tex",
                "cause_tex",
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

        crowded_scenes_count += _validate_scene_template_payload(
            sc, pl, raw_notation, focused_ids, errors, warnings
        )
        raw_math_hits += _check_scene_raw_math_copy(sc, pl, warnings)

    if has_display_equations and not has_notation_guide:
        warnings.append(
            "Storyboard shows display math equations without explaining their notations — add an 'equation_notation' slide, 'equation_anatomy' breakdown, or 'payload.notation' symbol glossary."
        )
    isolated_history_dump = bool(history_timeline_ids) and woven_story_scenes_count < 2
    if isolated_history_dump:
        warnings.append(
            f"Scene '{history_timeline_ids[0]}' puts history into one isolated 'history_timeline' slide — weave historical moments naturally into the concept scenes they unlocked via 'story_aside', 'discovery_story', or 'case_study'."
        )
    if len(spec.scenes) >= 3 and not has_history:
        warnings.append(
            "Weave human discovery context naturally across scenes via 'story_aside' cameos, 'discovery_story', or 'case_study' (avoid dumping history into one isolated 'history_timeline' slide)."
        )
    if (
        len(spec.scenes) >= 4
        and woven_story_scenes_count < 2
        and not isolated_history_dump
    ):
        warnings.append(
            "Storytelling tip: weave human discovery moments naturally across multiple scenes ('story_aside' cameos, 'discovery_story', or 'case_study') instead of isolating history in one box."
        )
    if len(spec.scenes) >= 4 and not has_case_study_or_stakes:
        warnings.append(
            "Storytelling tip: add at least one real-world failure, near-miss, rivalry, or engineering triumph ('case_study' or story_aside with story_kind='failure'|'triumph'|'near_miss') to make the stakes vivid and memorable."
        )
    if len(spec.scenes) >= 3 and not has_dynamics:
        warnings.append(
            "Consider adding a live visual dynamics step ('function_dynamics', 'linear_transform', or 'intuition_visual') so the concept moves visually."
        )
    if max_consecutive_static >= 4:
        warnings.append(
            f"Visual rhythm tip: {max_consecutive_static} consecutive text/equation scenes detected — interleave a live simulation, 'scene_3d', 'prediction_challenge', 'case_study', or 'act_interlude' to sustain viewer momentum."
        )

    est_duration_s = round(total_words / 2.6 + len(spec.scenes) * 1.4, 1)
    stats = {
        "scenes": len(spec.scenes),
        "beats": total_beats,
        "words": total_words,
        "estimated_duration_s": est_duration_s,
        "acts_count": len(acts_seen),
        "acts": acts_seen,
        "has_history": has_history,
        "has_equation_breakdown": has_equation_breakdown,
        "has_notation_guide": has_notation_guide,
        "has_dynamics": has_dynamics,
        "has_prediction_challenge": has_prediction_challenge,
        "max_consecutive_static": max_consecutive_static,
        "crowded_scenes_count": crowded_scenes_count,
        "raw_math_warnings": raw_math_hits,
        "story_scenes_count": story_scenes_count,
        "woven_story_scenes_count": woven_story_scenes_count,
        "isolated_history_dump": isolated_history_dump,
        "has_case_study_or_stakes": has_case_study_or_stakes,
        "story_kinds_used": sorted(story_kinds_used),
        "has_woven_story": woven_story_scenes_count >= 2,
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
            "title": "Softmax & Temperature (Woven Story + Live Dial)",
            "description": "6-scene masterclass weaving Bridle (1989), Boltzmann (1868), real FP16 NaN overflow failures, and FlashAttention naturally across notation, equation anatomy, live ValueTracker temperature dial, and Safe Softmax derivation.",
        },
        {
            "id": "linear_transform",
            "title": "Matrices as Moving Space (With Apollo 11 Gimbal Lock)",
            "description": "5-scene geometric linear algebra arc weaving Grassmann (1844) and Cayley (1858) into live 2x2 grid warps, an Apollo 11 (1969) gimbal-lock near-miss case study, and eigenvector anatomy.",
        },
        {
            "id": "gradient_descent",
            "title": "Gradient Descent & Slopes (Cauchy to Exploding Gradients)",
            "description": "5-scene optimization lesson weaving Cauchy (1847) and Robbins & Monro (1951) across equation anatomy, a live rolling tangent curve, and a real-world exploding learning-rate failure & fix case study.",
        },
        {
            "id": "concept_starter",
            "title": "Blank Concept Template (Woven Story + Case Study)",
            "description": "Clean 5-scene arc (Hook -> Equation Anatomy -> Live Dynamics -> Real-World Failure/Triumph Case Study -> Summary) with woven origin cameos and zero isolated history dumps.",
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
        characters=[
            HistoricalFigure(
                id="grassmann",
                name="Hermann Grassmann",
                years="1844",
                location="Stettin, Prussia",
                role="Schoolteacher & Mathematician",
                life_hook="A high-school teacher whose 1844 vector-space masterpiece went almost unread for decades — until physicists rediscovered he had invented linear geometry.",
                color="#58C4DD",
            ),
            HistoricalFigure(
                id="cayley",
                name="Arthur Cayley",
                years="1858",
                location="London, UK",
                role="Lawyer & Mathematician",
                life_hook="Practiced law for 14 years while writing 250 math papers on the side — turning chained space warps into matrix multiplication.",
                color="#F7D060",
            ),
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
                story_aside=StoryAside(
                    figure_id="grassmann",
                    story_kind="origin",
                    anecdote="In 1844, high-school teacher Hermann Grassmann pictured vectors and warps geometrically long before matrix notation caught on.",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Most of us first meet matrix multiplication as a tedious recipe of rows times columns — completely hiding the geometric insight Hermann Grassmann saw in 1844.",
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
                    "era_note": "From Grassmann's 1844 geometric dream to every 3D engine and neural layer today.",
                },
            ),
            StoryboardSceneSpec(
                id="02_grid_warp",
                template="linear_transform",
                chapter_title="Watch Space Warp: Columns Are Where Basis Vectors Land",
                short_tab="Grid Warp",
                eyebrow="STEP 2 · LIVE GEOMETRIC DYNAMICS",
                accent="green",
                concept_goal="See grid lines stay parallel & evenly spaced while i-hat and j-hat dictate the warp.",
                story_aside=StoryAside(
                    figure_id="cayley",
                    story_kind="eureka",
                    anecdote="Practicing London lawyer Arthur Cayley packaged space warps into rectangular arrays in 1858 so chaining two motions became one product.",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Start with the standard coordinate plane: green i-hat points right to one zero, and coral j-hat points up to zero one.",
                        param_target=0.0,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Apply Arthur Cayley's compact matrix two one, zero one point five — every grid line stays straight, parallel, and evenly spaced!",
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
                    "insight_note": r"Column 1 = landing spot of $\hat{\imath}'$ $(2, 0)$. Column 2 = landing spot of $\hat{\jmath}'$ $(1, 1.5)$. Area scales by $\det(\mathbf{A}) = 3.0$!",
                },
            ),
            StoryboardSceneSpec(
                id="03_apollo_gimbal_case_study",
                template="case_study",
                chapter_title="Apollo 11's Near-Miss: When a Rotation Matrix Loses a Dimension",
                short_tab="Apollo 11",
                eyebrow="STEP 3 · REAL-WORLD NEAR MISS (JULY 1969)",
                accent="red",
                concept_goal="Feel why a singular determinant det = 0 is a real aerospace danger, not textbook trivia.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "In July 1969, while Neil Armstrong and Buzz Aldrin walked on the Moon, Houston suddenly warned Michael Collins in lunar orbit that Columbia was nearing gimbal lock!",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "When two rings on Apollo's three-axis inertial platform align parallel, the rotation Jacobian becomes singular — determinant hits zero and an entire axis of motion vanishes!",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Collins steered away and famously joked: send me a fourth gimbal for Christmas! Modern spacecraft and robots dodge this trap with full rotation matrices and unit quaternions.",
                        focus="2",
                    ),
                ],
                payload={
                    "story_kind": "near_miss",
                    "incident": "Apollo 11 Command Module Columbia — Gimbal Lock Warning",
                    "year": "July 1969",
                    "location": "Lunar Orbit · NASA / MIT Draper Lab",
                    "what_happened": "While orbiting alone above the Moon, Michael Collins received an urgent CapCom alert: Columbia's 3-gimbal inertial platform was drifting close to gimbal lock, which could tumble the spacecraft's navigation reference.",
                    "formula_tex": r"\det(\mathbf{J}_{\text{Euler}}) = \cos\theta \;\xrightarrow{\theta \to 90^\circ}\; 0 \quad (\text{Rank Drops } 3 \to 2!)",
                    "math_cause": r"At middle-gimbal pitch $\theta \to 90^\circ$, two rotation axes collapse onto the exact same line — making the mapping singular ($\det = 0$) and erasing one full degree of freedom.",
                    "resolution": "Collins maneuvered back safely and radioed his famous quip: 'How about sending me a fourth gimbal for Christmas?' Today, spacecraft and 3D engines use full $SO(3)$ matrices and quaternions to eliminate singularities.",
                    "quote": "How about sending me a fourth gimbal for Christmas?",
                    "quote_attribution": "Michael Collins, Apollo 11 Command Module Pilot (July 1969)",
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
                story_aside=StoryAside(
                    name="PageRank Triumph",
                    years="1998",
                    location="Stanford",
                    story_kind="triumph",
                    anecdote="Modeling the entire web as a giant transition matrix turned ranking billions of pages into finding one dominant eigenvector!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "During a grid warp, almost every vector gets knocked off its original line — except special invariant axes captured by A v equals lambda v.",
                        focus="vec_v",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "A is the full geometric transformation warping all of space at once, while v is an invariant direction that refuses to rotate off its own line.",
                        focus="mat_a",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "And lambda is a single scalar stretch factor telling us how much eigenvector v grows, shrinks, or flips — landing right back on its own span!",
                        focus="lam",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "Both the input vector v and its output on the right share the exact same line — the same trick Google used in 1998 to rank the web via PageRank!",
                        focus="vec_v_rhs",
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
                        "Whenever you see a matrix equation, picture moving space first and arithmetic second: columns track basis vectors, determinant guards against collapse, and eigenvectors reveal the hidden axes.",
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
                years="1847",
                location="Paris, France",
                role="Mathematician & Astronomer",
                life_hook="Invented steepest descent in 1847 to solve stubborn nonlinear celestial orbit equations without painful algebraic elimination.",
                color="#58C4DD",
            ),
            HistoricalFigure(
                id="robbins_monro",
                name="Robbins & Monro",
                years="1951",
                location="Chapel Hill, NC",
                role="Mathematical Statisticians",
                life_hook="Proved that noisy mini-batch estimates still converge to the optimum — making large-scale SGD possible.",
                color="#F7D060",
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
                story_aside=StoryAside(
                    figure_id="cauchy",
                    story_kind="origin",
                    anecdote="In 1847, Cauchy couldn't solve 6-variable celestial orbit equations analytically — so he slid downhill step by step using partial derivatives!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Imagine standing on a foggy mountain valley with millions of hills, trying to reach the lowest point without a map — the exact puzzle Augustin-Louis Cauchy faced computing asteroid orbits in 1847!",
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
                    "era_note": "Born in 1847 celestial mechanics, now training trillion-parameter neural networks.",
                },
            ),
            StoryboardSceneSpec(
                id="02_anatomy",
                template="equation_anatomy",
                chapter_title="Dissecting the Gradient Descent Update Rule",
                short_tab="Equation",
                eyebrow="STEP 2 · EQUATION ANATOMY",
                accent="green",
                concept_goal="Understand each of the 4 symbols in the update rule independently.",
                story_aside=StoryAside(
                    figure_id="robbins_monro",
                    story_kind="eureka",
                    anecdote="In 1951, Robbins & Monro proved you don't need the exact whole-dataset slope — noisy mini-batches still converge!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Let's pull Cauchy's famous update rule apart into four crystal-clear pieces — producing our next weights theta sub t plus one.",
                        focus="theta_next",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Start from theta sub t, your model's current guess on the loss landscape.",
                        focus="theta_now",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Measure the gradient nabla L — positive means uphill to the right, and as Robbins and Monro proved in 1951, even a noisy mini-batch slope works!",
                        focus="grad",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "Multiply by the learning rate eta and SUBTRACT, guaranteeing every step moves downhill!",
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
                id="03_live_tangent",
                template="function_dynamics",
                chapter_title="Watch the Tangent Slope Guide the Ball Downhill",
                short_tab="Live Slope",
                eyebrow="STEP 3 · LIVE CALCULUS DYNAMICS",
                accent="amber",
                concept_goal="Watch the tangent line flatten smoothly to zero as theta reaches the minimum.",
                story_aside=StoryAside(
                    figure_id="cauchy",
                    story_kind="origin",
                    anecdote="Cauchy bypassed huge matrix inversions by letting the local tangent slope steer each step automatically!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Here is a smooth loss valley L of theta. Start high on the right at two point six, where the green tangent slope is steep and positive.",
                        param_target=2.6,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Because the slope is positive, subtracting eta times slope pushes theta smoothly leftward down the wall!",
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
                id="04_lr_failure_case_study",
                template="case_study",
                chapter_title="Why Deep Networks Exploded — And How Adaptive Steps Saved Training",
                short_tab="Overshoot",
                eyebrow="STEP 4 · REAL FAILURE & ENGINEERING FIX",
                accent="red",
                concept_goal="Understand why oversized learning rates diverge geometrically and how modern optimizers tame them.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Every ML engineer has watched a promising overnight training run suddenly spike from smooth loss straight to infinity and NaN!",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "In a curved valley of sharpness L, any step size eta larger than two over L flips the error sign and amplifies it every single step — bouncing exponentially up the canyon walls!",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Pairing 1986 backpropagation with warmup schedules, gradient clipping, and adaptive per-weight step sizes like Adam and AdamW turned fragile divergence into reliable modern AI training!",
                        focus="2",
                    ),
                ],
                payload={
                    "story_kind": "failure",
                    "incident": "Divergent Loss & Exploding Gradients in Deep Training",
                    "year": "1986 → Modern AI",
                    "location": "Neural Network Optimization",
                    "what_happened": "When a learning rate exceeds the local curvature limit or steep unnormalized layers multiply derivatives together, a single aggressive update catapults weights up the opposite canyon wall until floating-point loss hits NaN.",
                    "formula_tex": r"\eta > \frac{2}{L} \;\Longrightarrow\; |1 - \eta L| > 1 \;\Longrightarrow\; \|\theta_t - \theta^\star\| \to \infty",
                    "math_cause": r"On a quadratic canyon $\frac{1}{2}L\theta^2$, each step multiplies error by $(1 - \eta L)$ — crossing $\eta = 2/L$ turns stable decay into runaway geometric explosion!",
                    "resolution": "Linear warmup, gradient clipping, normalization layers, and adaptive momentum optimizers (Adam / AdamW) keep every parameter's effective step safely inside the stability zone.",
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
                story_aside=StoryAside(
                    name="Origin Spark",
                    years="First Breakthrough",
                    story_kind="origin",
                    anecdote="Introduce the human puzzle or discoverer right here — never dump all history onto a separate Slide 2!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        f"Before writing any equation for {topic or 'this idea'}, let's ask the real question that forced people to invent it.",
                    ),
                ],
                payload={
                    "question": f"What real problem does {topic or 'this concept'} solve?",
                    "hero_tex": r"f(x; \theta) = \frac{1}{1 + e^{-\theta x}}",
                    "subtitle": "Weave human stories and real-world stakes naturally into every step.",
                    "era_note": "Replace with your motivating puzzle or turning-point discovery.",
                },
            ),
            StoryboardSceneSpec(
                id="02_equation",
                template="equation_anatomy",
                chapter_title="Breaking the Equation into Components",
                short_tab="Anatomy",
                eyebrow="STEP 2 · EQUATION ANATOMY",
                accent="green",
                concept_goal="Explain each term of the main equation one at a time.",
                story_aside=StoryAside(
                    name="Key Insight",
                    story_kind="eureka",
                    anecdote="Attach the exact historical breakthrough right next to the symbol or term it unlocked!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Here is the complete formula — let's unpack each colored piece one by one.",
                        focus=None,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "First, the output y stays bounded cleanly as input x enters.",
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
                id="03_dynamics",
                template="function_dynamics",
                chapter_title="Live Parameter Dynamics",
                short_tab="Dynamics",
                eyebrow="STEP 3 · WATCH IT MOVE",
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
                id="04_case_study",
                template="case_study",
                chapter_title="When the Math Matters: Real-World Triumph or Failure",
                short_tab="Case Study",
                eyebrow="STEP 4 · REAL-WORLD STAKES",
                accent="amber",
                concept_goal="Ground the math in a verified real-world failure, near-miss, or engineering triumph.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Replace this beat with a concrete real-world incident, surprise, or engineering challenge where this concept was put to the test.",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Reveal the hidden mathematical mechanism in crisp LaTeX so viewers immediately see WHY it failed or succeeded.",
                        focus="1",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Close with the fix or breakthrough that changed how scientists and engineers build systems today.",
                        focus="2",
                    ),
                ],
                payload={
                    "story_kind": "triumph",
                    "incident": "Verified Real-World Failure, Near-Miss, or Breakthrough",
                    "year": "Year",
                    "location": "Lab / Mission / Industry",
                    "what_happened": "Describe the concrete real-world stakes, people, and surprise moment that make the viewer lean in.",
                    "formula_tex": r"\sigma'(\theta x) = \theta\,\sigma(\theta x)\bigl(1 - \sigma(\theta x)\bigr)",
                    "math_cause": r"Show the exact mathematical limit or saturation behavior behind what happened (e.g., $\sigma'(\theta x) \to 0$ when $|\theta x| \gg 1$).",
                    "resolution": "Explain how engineers resolved the pitfall or turned the principle into a lasting triumph.",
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
                story_aside=StoryAside(
                    figure_id="bridle",
                    story_kind="origin",
                    anecdote="In 1989 at a NATO workshop in Malvern, John Bridle needed speech classifiers to output smooth probabilities instead of hard winner-take-all — and coined 'Softmax'!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "At the very tip of a classifier or language model, raw scores like two, one, and minus three can be negative, huge, or sum to zero — the exact snag John Bridle faced in 1989 building neural speech recognizers!",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "How do you turn those wild raw scores smoothly into clean probabilities that always add up to one hundred percent?",
                    ),
                ],
                payload={
                    "question": "How do you turn ANY vector of raw scores z = [2.0, 1.0, 0.0] into clean, differentiable probabilities?",
                    "hero_tex": r"p_i \;=\; \frac{e^{z_i / T}}{\sum_{j=1}^{K} e^{z_j / T}}",
                    "subtitle": "Let's define every symbol, trace Boltzmann's physics surprise, and watch Temperature move it live.",
                    "era_note": "A 150-year bridge from 19th-century thermodynamics to Transformer attention.",
                },
            ),
            StoryboardSceneSpec(
                id="02_notation",
                template="equation_notation",
                chapter_title="Every Symbol in Softmax — And Why T Means Temperature",
                short_tab="Notation",
                eyebrow="STEP 2 · NOTATION & PHYSICS ORIGIN",
                accent="amber",
                concept_goal="Define every symbol in Softmax and reveal its 1868 statistical-physics origin right where T enters.",
                story_aside=StoryAside(
                    figure_id="boltzmann",
                    story_kind="eureka",
                    anecdote="In 1868 Vienna, Ludwig Boltzmann wrote this exact exponential ratio for gas molecule energies — giving AI its Temperature symbol $T$!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Before dissecting the algebra, let's define every single symbol — and uncover a surprise straight from 1868 Vienna!",
                        focus=None,
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Raw logit score z sub i enters from the network, and output p sub i is the normalized probability assigned to class i.",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "And why is the sharpness dial called T for Temperature? Because Ludwig Boltzmann derived this exact ratio in 1868 for hot and cold gas molecules!",
                        focus="2",
                    ),
                ],
                payload={
                    "equation_name": "SOFTMAX & BOLTZMANN TEMPERATURE",
                    "formula_tex": r"p_i \;=\; \frac{e^{z_i / T}}{\sum_{j=1}^{K} e^{z_j / T}}",
                    "subtitle": r"Every symbol below connects directly to Boltzmann's 1868 distribution $p_i \propto e^{-E_i/(kT)}$.",
                    "notation": [
                        {
                            "symbol_tex": r"p_i",
                            "name": "Class Probability",
                            "meaning": r"Normalized share for class $i$, strictly inside $(0, 1)$ with $\sum_i p_i = 1$.",
                            "domain": "0 < p < 1",
                            "color": "#5CD0B3",
                        },
                        {
                            "symbol_tex": r"z_i",
                            "name": "Raw Logit Score",
                            "meaning": "Unbounded pre-activation score emitted by the final linear layer.",
                            "domain": "z ∈ ℝ",
                            "color": "#83C167",
                        },
                        {
                            "symbol_tex": r"T",
                            "name": "Temperature Dial",
                            "meaning": "Boltzmann's 1868 thermostat: low $T$ freezes on the winner; high $T$ melts toward uniform.",
                            "domain": "T > 0",
                            "color": "#F7D060",
                        },
                        {
                            "symbol_tex": r"K",
                            "name": "Total Classes",
                            "meaning": "Number of competing choices summed inside the denominator partition.",
                            "domain": "K ≥ 2",
                            "color": "#58C4DD",
                        },
                    ],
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
                        "Pull Softmax apart into four color-coded roles — starting with the bounded output probability p sub i on the left.",
                        focus="prob_out",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "The numerator e to the z_i guarantees every score becomes strictly positive while amplifying the winner exponentially.",
                        focus="exp_num",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "The denominator sums every class exponential — physicists call it the partition function — normalizing all probabilities to sum to one.",
                        focus="denom",
                    ),
                    StoryboardBeatSpec(
                        "b4",
                        "And dividing logits by Temperature T smoothly tunes confidence from razor-sharp argmax to creative exploration!",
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
                    story_kind="eureka",
                    anecdote="Boltzmann battled skeptical physicists who doubted atoms even existed — yet his temperature law now tunes every modern LLM!",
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
                chapter_title="Safe Softmax: Why Subtracting max(z) Saves FP16 Training",
                short_tab="Safe Math",
                eyebrow="STEP 5 · REAL OVERFLOW FAILURE & ALGEBRAIC FIX",
                accent="red",
                concept_goal="Derive the numerical max-shift trick that prevents catastrophic FP16 NaN crashes.",
                story_aside=StoryAside(
                    name="FP16 NaN Crash",
                    years="Mixed-Precision AI",
                    story_kind="failure",
                    anecdote=r"In FP16, max value is $65{,}504$ — so $\exp(12) \approx 162{,}755$ overflows to $\infty/\infty = \mathrm{NaN}$ and wrecks naive LLM training!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Here is a real failure that crashed countless early 16-bit GPU runs: in FP16, e to the twelve already overflows past sixty-five thousand straight to NaN!",
                        focus="0",
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Multiply top and bottom by e to the minus m, where m is the maximum logit — multiplying by one changes nothing mathematically!",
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
                            "title": "Multiply Top & Bottom by e⁻ᵐ",
                            "reason": "Let m = max(z); factor e⁻ᵐ / e⁻ᵐ = 1",
                            "tex": r"p_i \;=\; \frac{e^{-m}\, e^{z_i}}{e^{-m} \sum_{j=1}^{K} e^{z_j}}",
                            "accent": "#F7D060",
                            "highlight_note": "Shift invariance: adding any constant to every logit cancels identically.",
                        },
                        {
                            "title": "Safe Softmax Identity",
                            "reason": "Combine powers into zᵢ − m ≤ 0",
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
                eyebrow="STEP 6 · MODERN TRIUMPH & TAKEAWAY",
                accent="teal",
                concept_goal="Leave the viewer with one unified mental model and three bug-free coding habits.",
                story_aside=StoryAside(
                    name="FlashAttention",
                    years="2022",
                    location="Stanford",
                    story_kind="triumph",
                    anecdote="Streaming Safe Softmax inside fast GPU SRAM cut Transformer memory from quadratic to linear — unlocking long-context LLMs!",
                ),
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "From Boltzmann's 1868 thermodynamics to 2022 FlashAttention running Safe Softmax inside GPU SRAM, it is one unified idea: shift by the max, exponentiate, and normalize!",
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
    "SUPPORTED_RIBBON_STYLES",
    "SUPPORTED_SCENE_TRANSITIONS",
    "SUPPORTED_STORY_KINDS",
    "StoryAside",
    "StoryboardBeatSpec",
    "StoryboardSceneSpec",
    "TEMPLATE_DESCRIPTIONS",
    "build_explainer_preset",
    "collect_explainer_latex_expressions",
    "collect_explainer_referenced_paths",
    "compile_safe_math_expr",
    "compile_safe_math_expr_nd",
    "generate_explainer_script",
    "list_explainer_presets",
    "load_explainer_storyboard",
    "save_explainer_storyboard",
    "validate_explainer_storyboard",
]
