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
    from annolid.domain.explainer_video_presets import (
        list_explainer_presets as _list_explainer_presets,
    )

    return _list_explainer_presets()


def build_explainer_preset(
    preset: str = "softmax_3b1b",
    *,
    topic: str | None = None,
    palette: str = "3b1b_classic",
) -> ExplainerStoryboardSpec:
    """Build a complete, ready-to-preview 3Blue1Brown + Andrew Ng explainer storyboard."""
    from annolid.domain.explainer_video_presets import (
        build_explainer_preset as _build_explainer_preset,
    )

    return _build_explainer_preset(preset, topic=topic, palette=palette)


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
