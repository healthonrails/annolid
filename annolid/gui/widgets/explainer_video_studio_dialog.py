"""Non-modal 3Blue1Brown / Andrew Ng Explainer Video Studio dialog for Annolid.

Provides an interactive desktop workspace for creating beat-synchronized
concept explainer videos:
  1. **Storyboard & Pedagogy Builder**: Load presets (Softmax & Temperature,
     Linear Transformations, Gradient Descent, Blank Concept), author scenes
     using 16 3Blue1Brown / Andrew Ng templates (including live 3D ``scene_3d``
     surfaces, curves, vector fields, 3x3 warps, ``act_interlude`` chapter
     breaks, and ``prediction_challenge`` intuition puzzles), edit beats +
     ``ValueTracker`` targets + equation/history/math payloads, and see live
     pedagogical audit feedback.
  2. **Live Animated Preview & Timeline Scrubber**: Scrub or play any scene in
     real time on a 16:9 canvas, jump directly between beats, and test live
     ``ValueTracker`` parameter overrides interactively before encoding.
  3. **Voice, Script & Export**: Reuse Annolid's active PDF Speech / Voice
     Studio settings, export a clean runnable ``build_video.py`` script, render
     1-second per-beat QA contact sheets, or encode broadcast 1080p MP4s in a
     non-blocking background thread.
"""

from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path
import shlex
import threading
from typing import Any, Callable, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.domain.explainer_video import (
    ExplainerStoryboardSpec,
    SUPPORTED_EXPLAINER_PALETTES,
    SUPPORTED_EXPLAINER_TEMPLATES,
    SUPPORTED_STORY_KINDS,
    StoryAside,
    StoryboardBeatSpec,
    StoryboardSceneSpec,
    TEMPLATE_DESCRIPTIONS,
    build_explainer_preset,
    generate_explainer_script,
    list_explainer_presets,
    load_explainer_storyboard,
    save_explainer_storyboard,
    validate_explainer_storyboard,
)
from annolid.gui.qt_threads import (
    GuiThreadBridge,
    attach_worker_to_thread,
    retire_thread,
)
from annolid.services.explainer_storyboard import (
    estimate_storyboard_timeline,
    render_explainer_storyboard,
    render_storyboard_frame_qimage,
)
from annolid.services.explainer_video_kit import (
    describe_explainer_voice,
    resolve_explainer_voice_settings,
)
from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.tts_settings import list_voice_profiles

_ACCENT_CHOICES: tuple[str, ...] = ("cyan", "amber", "green", "violet", "red", "teal")


def _default_payload_for_template(template: str) -> dict[str, Any]:
    if template == "title_hook":
        return {
            "question": "What real problem does this concept solve?",
            "hero_tex": r"y = f(x; \theta)",
            "subtitle": "Intuition first, history second, symbols third.",
            "era_note": "Add a brief historical spark or motivation.",
        }
    if template == "act_interlude":
        return {
            "act_label": "ACT II · THE HIDDEN MECHANISM",
            "title": "Why Intuition Breaks Down",
            "hook_question": "What happens when we scale the system by 2x — does the output double, or explode?",
            "hero_tex": r"f(2x) = 2^k \, f(x)",
            "upcoming_chapters": [
                "The Surprising Law",
                "Interactive 3D Lab",
                "Real-World Impact",
            ],
        }
    if template == "prediction_challenge":
        return {
            "badge": "PAUSE & PREDICT",
            "question": "If an asset rises by 50% on Monday and drops by 50% on Tuesday, where do you end up?",
            "formula_tex": r"x \;\xrightarrow{+50\%}\; 1.5x \;\xrightarrow{-50\%}\; ?",
            "options": [
                "Back at 100% (gains and losses cancel)",
                "Up 5% (compounding boost)",
                "Down 25% (multiplicative asymmetry)",
                "Down 50% (double loss)",
            ],
            "trap_index": 0,
            "correct_index": 2,
            "explanation": r"Percentages multiply: $1.5 \times 0.5 = 0.75$, leaving you $25\%$ below where you started!",
        }
    if template == "discovery_story":
        return {
            "person": "Pierre Bouguer",
            "years": "1698–1758",
            "year": "1729",
            "location": "Le Croisic, France",
            "role": "Royal Hydrographer & Optician",
            "picture_path": "",
            "picture_title": "Stacked Glass Plates & Candlelight (1729)",
            "picture_caption": "Comparing candle flames through identical window-glass layers revealed multiplicative light decay.",
            "picture_credit": "Archival illustration",
            "anecdote": "Named Royal Professor of Hydrography at age 15, Bouguer compared candlelight to moonlight through stacked window glass and proved equal slices absorb equal fractions of light.",
            "quote": "Equal thicknesses of a uniform medium always absorb the same proportion of the light entering them.",
            "quote_attribution": "Pierre Bouguer, Essai d'optique (1729, paraphrased)",
            "formula_tex": r"\frac{I_n}{I_0} \;=\; f^{\,n}",
            "math_note": "Multiplicative dimming across identical glass layers directly motivates exponential decay!",
        }
    if template == "case_study":
        return {
            "story_kind": "failure",
            "incident": "Real-World Engineering Failure or Breakthrough",
            "year": "1969",
            "location": "Mission Control / Lab",
            "what_happened": "Describe the concrete real-world stakes, people, and tense turning point that make viewers care.",
            "formula_tex": r"\det(\mathbf{J}) = 0 \;\Longrightarrow\; \text{Singular Collapse}",
            "math_cause": r"Explain the exact mathematical mechanism behind what failed or succeeded (e.g., $\det(\mathbf{J}) \to 0$).",
            "resolution": "Share how engineers fixed the problem or turned the insight into a lasting triumph.",
            "quote": "",
            "quote_attribution": "",
        }
    if template == "history_timeline":
        return {
            "milestones": [
                {
                    "year": "1900",
                    "person": "Pioneer",
                    "title": "Original Insight",
                    "detail": "Explain the real-world problem that led to this breakthrough.",
                    "color": "#58C4DD",
                    "era_tag": "ORIGIN",
                },
                {
                    "year": "Today",
                    "person": "Modern AI",
                    "title": "Scaled Application",
                    "detail": "Explain how this idea powers modern models and science.",
                    "color": "#83C167",
                    "era_tag": "MODERN",
                },
            ]
        }
    if template == "equation_notation":
        return {
            "equation_name": "CORE EQUATION & NOTATION",
            "formula_tex": r"p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{K} e^{z_j / T}}",
            "subtitle": "Every symbol below is explained before we animate the math.",
            "notation": [
                {
                    "symbol_tex": r"p_i",
                    "name": "Output Probability",
                    "meaning": r"Normalized chance assigned to class $i$, strictly inside $(0, 1)$.",
                    "domain": "0 < p < 1",
                    "color": "#5CD0B3",
                },
                {
                    "symbol_tex": r"z_i",
                    "name": "Raw Logit Score",
                    "meaning": "Unbounded pre-activation score produced by the final linear layer.",
                    "domain": "z ∈ ℝ",
                    "color": "#83C167",
                },
                {
                    "symbol_tex": r"T",
                    "name": "Temperature Scale",
                    "meaning": "Controls confidence sharpness: small $T$ peaks hard, large $T$ flattens.",
                    "domain": "T > 0",
                    "color": "#F7D060",
                },
                {
                    "symbol_tex": r"K",
                    "name": "Number of Classes",
                    "meaning": "Total competing categories summed in the denominator partition.",
                    "domain": "K ≥ 2",
                    "color": "#58C4DD",
                },
            ],
        }
    if template == "equation_anatomy":
        return {
            "equation_name": "EQUATION ANATOMY",
            "terms": [
                {
                    "id": "lhs",
                    "tex": r"y",
                    "label": "Output",
                    "intuition": "What this output measures.",
                    "color": "#5CD0B3",
                    "example": "e.g. probability in (0, 1).",
                },
                {
                    "id": "rhs",
                    "tex": r"\sigma(w x + b)",
                    "label": "Activation",
                    "intuition": "Smooth nonlinear transformation of the weighted input.",
                    "color": "#58C4DD",
                    "example": "At wx + b = 0, sigma(0) = 0.5.",
                    "operator_before": "=",
                },
            ],
        }
    if template == "equation_derivation":
        return {
            "steps": [
                {
                    "title": "Start",
                    "tex": r"y = \frac{e^{z_i}}{\sum_j e^{z_j}}",
                    "accent": "#58C4DD",
                    "highlight_note": "Starting definition.",
                },
                {
                    "title": "Shift by max",
                    "reason": "Multiply top & bottom by e^{-m}",
                    "tex": r"y = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}}",
                    "accent": "#83C167",
                    "highlight_note": "Identical math, overflow-proof numerics.",
                },
            ]
        }
    if template == "function_dynamics":
        return {
            "expr": "sigmoid(p * x)",
            "x_range": [-5.0, 5.0, 1.0],
            "y_range": [-0.2, 1.2, 0.2],
            "x_label": "x",
            "y_label": "f(x)",
            "param_name": "p",
            "param_label": "Parameter p",
            "param_initial": 1.0,
            "param_min": 0.2,
            "param_max": 5.0,
            "param_fmt": "{:.2f}",
            "param_mode": "curve_param",
            "fill_under": True,
            "formula_tex": r"f(x; p) = \frac{1}{1 + e^{-p x}}",
            "insight_note": "Slide parameter p to watch the curve reshape continuously.",
        }
    if template == "linear_transform":
        return {
            "matrix": [[2.0, 1.0], [0.0, 1.5]],
            "test_vector": [1.0, 1.0],
            "x_range": [-4.0, 5.0, 1.0],
            "y_range": [-3.0, 4.0, 1.0],
            "insight_note": "Columns tell you exactly where basis vectors i-hat and j-hat land.",
        }
    if template == "scene_3d":
        return {
            "mode": "surface",
            "expr": "cos(p * r) * exp(-0.18 * r**2)",
            "x_range": [-3.0, 3.0, 1.0],
            "y_range": [-3.0, 3.0, 1.0],
            "z_range": [-1.2, 1.2, 0.4],
            "x_label": "x",
            "y_label": "y",
            "z_label": "z",
            "phi_deg": 62.0,
            "theta_deg": -45.0,
            "orbit_deg_per_s": 16.0,
            "colormap": "3b1b_cyan_gold",
            "param_label": "Wave Frequency p",
            "param_initial": 1.8,
            "param_min": 0.4,
            "param_max": 3.5,
            "param_fmt": "{:.2f}",
            "formula_tex": r"z(x, y; p) = \cos\!\left(p\sqrt{x^2 + y^2}\right) e^{-0.18(x^2 + y^2)}",
            "insight_note": r"Orbit the 3D camera while sliding $p$ to watch radial ripples tighten smoothly.",
        }
    if template == "pipeline_flow":
        return {
            "nodes": [
                {
                    "id": "in",
                    "title": "Input",
                    "subtitle": "Raw features",
                    "color": "#58C4DD",
                },
                {
                    "id": "op",
                    "title": "Transform",
                    "subtitle": "Core math step",
                    "color": "#F7D060",
                },
                {
                    "id": "out",
                    "title": "Output",
                    "subtitle": "Prediction",
                    "color": "#83C167",
                },
            ],
            "insight_note": "Watch glowing signal packets move stage by stage.",
        }
    if template == "comparison_split":
        return {
            "left_badge": "BEFORE",
            "left_title": "Naive Approach",
            "left_color": "red",
            "left_points": ["Simple first attempt", "Fails at extreme scales"],
            "right_badge": "AFTER",
            "right_title": "Principled Fix",
            "right_color": "green",
            "right_points": [
                "Mathematically equivalent",
                "Numerically stable everywhere",
            ],
            "takeaway": "Choose the principled formulation by default.",
        }
    if template == "summary_takeaways":
        return {
            "master_tex": r"p_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}}",
            "golden_rules": [
                {
                    "title": "Intuition First",
                    "detail": "Connect every symbol to a visual picture.",
                    "color": "#58C4DD",
                },
                {
                    "title": "Check Extremes",
                    "detail": "Verify limits at 0 and infinity.",
                    "color": "#F7D060",
                },
                {
                    "title": "Verify Numerically",
                    "detail": "Plug in concrete small numbers.",
                    "color": "#83C167",
                },
            ],
        }
    return {
        "mode": "softmax_bars",
        "prompt": "Adjust the live parameter dial to see bars respond smoothly.",
        "param_label": "Temperature T",
        "param_initial": 1.0,
        "param_min": 0.2,
        "param_max": 5.0,
        "param_fmt": "T = {:.2f}",
        "logits": [
            {"label": "Class A (2.0)", "value": 2.0, "color": "#83C167"},
            {"label": "Class B (1.0)", "value": 1.0, "color": "#58C4DD"},
            {"label": "Class C (0.0)", "value": 0.0, "color": "#F7D060"},
        ],
        "insight_note": "Continuous dynamics build intuition far faster than static tables.",
    }


class _ExplainerRenderWorker(QtCore.QObject):
    progress = QtCore.Signal(str)
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(
        self,
        fn: Callable[[Callable[[str], None], Callable[[], bool]], Any],
    ) -> None:
        super().__init__()
        self._fn = fn
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            res = self._fn(
                lambda msg: self.progress.emit(str(msg)),
                self.is_cancelled,
            )
            self.succeeded.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class ExplainerVideoStudioWidget(QtWidgets.QWidget):
    """Unified 3Blue1Brown / Andrew Ng Explainer Storyboard, Live Preview & Render Studio."""

    openVoiceStudioRequested = QtCore.Signal()

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        initial_preset: str = "softmax_3b1b",
    ) -> None:
        super().__init__(parent)
        self._spec: ExplainerStoryboardSpec = build_explainer_preset(initial_preset)
        self._spec_path: Optional[Path] = None
        self._timeline_cache: dict[str, Any] = estimate_storyboard_timeline(self._spec)
        self._current_scene_idx: int = 0
        self._syncing_scene_ui: bool = False
        self._play_timer = QtCore.QTimer(self)
        self._play_timer.setInterval(50)  # 20 FPS smooth interactive preview
        self._play_timer.timeout.connect(self._on_preview_tick)
        self._preview_t: float = 0.0
        self._is_playing: bool = False

        self._job_thread: Optional[QtCore.QThread] = None
        self._job_worker: Optional[_ExplainerRenderWorker] = None
        self._job_bridge: Optional[GuiThreadBridge] = None
        self._last_output_dir: Optional[Path] = None

        self._build_ui()
        self._load_spec_into_ui(self._spec)
        self._refresh_voice_banner()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Top Studio Header Banner
        banner = QtWidgets.QFrame(self)
        banner.setStyleSheet(
            "QFrame { background: #0E172A; border: 1px solid #293A57; border-radius: 10px; }"
        )
        b_lay = QtWidgets.QHBoxLayout(banner)
        b_lay.setContentsMargins(14, 10, 14, 10)
        b_lay.setSpacing(10)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(3)
        self.banner_title_label = QtWidgets.QLabel(
            "Explainer Video Studio · 3Blue1Brown + Andrew Ng Edition", banner
        )
        self.banner_title_label.setStyleSheet(
            "font-weight: 700; font-size: 14px; color: #58C4DD; border: none;"
        )
        title_col.addWidget(self.banner_title_label)

        self.banner_summary_label = QtWidgets.QLabel("", banner)
        self.banner_summary_label.setStyleSheet(
            "font-size: 11px; color: #CBD5E1; border: none;"
        )
        self.banner_summary_label.setWordWrap(True)
        title_col.addWidget(self.banner_summary_label)
        b_lay.addLayout(title_col, 1)

        self.preset_combo = QtWidgets.QComboBox(banner)
        for p in list_explainer_presets():
            self.preset_combo.addItem(p["title"], p["id"])
        self.preset_combo.setMinimumWidth(240)
        b_lay.addWidget(self.preset_combo)

        self.load_preset_btn = QtWidgets.QPushButton("Load Preset", banner)
        self.load_preset_btn.clicked.connect(self._on_load_preset_clicked)
        b_lay.addWidget(self.load_preset_btn)

        self.open_btn = QtWidgets.QPushButton("Open JSON/YAML…", banner)
        self.open_btn.clicked.connect(self._on_open_storyboard)
        b_lay.addWidget(self.open_btn)

        self.save_btn = QtWidgets.QPushButton("Save…", banner)
        self.save_btn.clicked.connect(self._on_save_storyboard)
        b_lay.addWidget(self.save_btn)

        root.addWidget(banner)

        # Main 3-Tab Workspace
        self.tabs = QtWidgets.QTabWidget(self)
        root.addWidget(self.tabs, 1)

        self._build_storyboard_tab()
        self._build_preview_tab()
        self._build_export_tab()

        self.tabs.currentChanged.connect(self._on_tab_changed)

        # Footer status + progress bar
        footer = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel(
            "Ready — edit scenes or scrub Live Preview.", self
        )
        footer.addWidget(self.status_label, 1)
        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setVisible(False)
        footer.addWidget(self.progress_bar)
        self.cancel_btn = QtWidgets.QPushButton("Cancel", self)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_active_job)
        footer.addWidget(self.cancel_btn)
        root.addLayout(footer)

    def _build_storyboard_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setSpacing(8)

        # Project-level metadata strip
        meta_row = QtWidgets.QHBoxLayout()
        meta_row.addWidget(QtWidgets.QLabel("Title:", tab))
        self.title_edit = QtWidgets.QLineEdit(tab)
        self.title_edit.editingFinished.connect(self._sync_project_fields_from_ui)
        meta_row.addWidget(self.title_edit, 2)

        meta_row.addWidget(QtWidgets.QLabel("Brand:", tab))
        self.brand_edit = QtWidgets.QLineEdit(tab)
        self.brand_edit.setMaximumWidth(210)
        self.brand_edit.editingFinished.connect(self._sync_project_fields_from_ui)
        meta_row.addWidget(self.brand_edit)

        meta_row.addWidget(QtWidgets.QLabel("Palette:", tab))
        self.palette_combo = QtWidgets.QComboBox(tab)
        for pal_name in SUPPORTED_EXPLAINER_PALETTES:
            self.palette_combo.addItem(pal_name, pal_name)
        self.palette_combo.currentIndexChanged.connect(
            self._sync_project_fields_from_ui
        )
        meta_row.addWidget(self.palette_combo)
        lay.addLayout(meta_row)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, tab)
        lay.addWidget(splitter, 1)

        # Left column: Scene List + buttons + Pedagogical Audit
        left = QtWidgets.QWidget(splitter)
        l_lay = QtWidgets.QVBoxLayout(left)
        l_lay.setContentsMargins(0, 0, 0, 0)
        l_lay.addWidget(QtWidgets.QLabel("Scenes (1 Concept Per Step):", left))
        self.scene_list = QtWidgets.QListWidget(left)
        self.scene_list.currentRowChanged.connect(self._on_scene_selected)
        l_lay.addWidget(self.scene_list, 1)

        sc_btns = QtWidgets.QHBoxLayout()
        self.add_scene_btn = QtWidgets.QPushButton("+ Scene", left)
        self.add_scene_btn.clicked.connect(self._on_add_scene)
        self.dup_scene_btn = QtWidgets.QPushButton("Duplicate", left)
        self.dup_scene_btn.clicked.connect(self._on_duplicate_scene)
        self.up_scene_btn = QtWidgets.QPushButton("↑", left)
        self.up_scene_btn.setFixedWidth(34)
        self.up_scene_btn.clicked.connect(lambda: self._move_scene(-1))
        self.down_scene_btn = QtWidgets.QPushButton("↓", left)
        self.down_scene_btn.setFixedWidth(34)
        self.down_scene_btn.clicked.connect(lambda: self._move_scene(1))
        self.del_scene_btn = QtWidgets.QPushButton("Remove", left)
        self.del_scene_btn.clicked.connect(self._on_remove_scene)
        for btn in (
            self.add_scene_btn,
            self.dup_scene_btn,
            self.up_scene_btn,
            self.down_scene_btn,
            self.del_scene_btn,
        ):
            sc_btns.addWidget(btn)
        l_lay.addLayout(sc_btns)

        l_lay.addWidget(QtWidgets.QLabel("3B1B / Andrew Ng Pedagogical Audit:", left))
        self.audit_box = QtWidgets.QPlainTextEdit(left)
        self.audit_box.setReadOnly(True)
        self.audit_box.setMaximumHeight(135)
        l_lay.addWidget(self.audit_box)

        # Right column: Active Scene Editor (Metadata + Beats + Template Payload JSON)
        right = QtWidgets.QWidget(splitter)
        r_lay = QtWidgets.QVBoxLayout(right)
        r_lay.setContentsMargins(4, 0, 0, 0)

        form = QtWidgets.QGridLayout()
        form.addWidget(QtWidgets.QLabel("Scene ID:", right), 0, 0)
        self.scene_id_edit = QtWidgets.QLineEdit(right)
        self.scene_id_edit.editingFinished.connect(self._apply_scene_edits)
        form.addWidget(self.scene_id_edit, 0, 1)

        form.addWidget(QtWidgets.QLabel("Template:", right), 0, 2)
        self.scene_template_combo = QtWidgets.QComboBox(right)
        for tmpl in SUPPORTED_EXPLAINER_TEMPLATES:
            self.scene_template_combo.addItem(tmpl, tmpl)
            idx = self.scene_template_combo.count() - 1
            self.scene_template_combo.setItemData(
                idx, TEMPLATE_DESCRIPTIONS.get(tmpl, ""), QtCore.Qt.ToolTipRole
            )
        self.scene_template_combo.currentIndexChanged.connect(self._on_template_changed)
        form.addWidget(self.scene_template_combo, 0, 3)

        form.addWidget(QtWidgets.QLabel("Chapter Title:", right), 1, 0)
        self.scene_title_edit = QtWidgets.QLineEdit(right)
        self.scene_title_edit.editingFinished.connect(self._apply_scene_edits)
        form.addWidget(self.scene_title_edit, 1, 1, 1, 3)

        form.addWidget(QtWidgets.QLabel("Tab / Eyebrow:", right), 2, 0)
        self.scene_tab_edit = QtWidgets.QLineEdit(right)
        self.scene_tab_edit.editingFinished.connect(self._apply_scene_edits)
        form.addWidget(self.scene_tab_edit, 2, 1)

        self.scene_eyebrow_edit = QtWidgets.QLineEdit(right)
        self.scene_eyebrow_edit.setPlaceholderText("e.g. STEP 3 · EQUATION ANATOMY")
        self.scene_eyebrow_edit.editingFinished.connect(self._apply_scene_edits)
        form.addWidget(self.scene_eyebrow_edit, 2, 2)

        self.scene_accent_combo = QtWidgets.QComboBox(right)
        for acc in _ACCENT_CHOICES:
            self.scene_accent_combo.addItem(acc, acc)
        self.scene_accent_combo.currentIndexChanged.connect(self._apply_scene_edits)
        form.addWidget(self.scene_accent_combo, 2, 3)

        form.addWidget(QtWidgets.QLabel("1-Concept Goal:", right), 3, 0)
        self.scene_goal_edit = QtWidgets.QLineEdit(right)
        self.scene_goal_edit.setPlaceholderText(
            "State the single core intuition this scene teaches"
        )
        self.scene_goal_edit.editingFinished.connect(self._apply_scene_edits)
        form.addWidget(self.scene_goal_edit, 3, 1, 1, 3)

        form.addWidget(QtWidgets.QLabel("Story Cameo:", right), 4, 0)
        self.story_name_edit = QtWidgets.QLineEdit(right)
        self.story_name_edit.setPlaceholderText(
            "Scientist / Incident & year (optional)"
        )
        self.story_name_edit.editingFinished.connect(self._apply_scene_edits)
        form.addWidget(self.story_name_edit, 4, 1)

        self.story_anecdote_edit = QtWidgets.QLineEdit(right)
        self.story_anecdote_edit.setPlaceholderText(
            "Woven origin, failure, or triumph anecdote embedded into this scene"
        )
        self.story_anecdote_edit.editingFinished.connect(self._apply_scene_edits)
        form.addWidget(self.story_anecdote_edit, 4, 2)

        self.story_kind_combo = QtWidgets.QComboBox(right)
        self.story_kind_combo.addItem("Kind: auto", "")
        for skind in SUPPORTED_STORY_KINDS:
            self.story_kind_combo.addItem(skind.replace("_", " ").title(), skind)
        self.story_kind_combo.currentIndexChanged.connect(self._apply_scene_edits)
        form.addWidget(self.story_kind_combo, 4, 3)

        form.addWidget(QtWidgets.QLabel("Portrait / Plate:", right), 5, 0)
        self.story_image_edit = QtWidgets.QLineEdit(right)
        self.story_image_edit.setPlaceholderText(
            "Optional PNG/JPG portrait or discovery picture path"
        )
        self.story_image_edit.editingFinished.connect(self._apply_scene_edits)
        form.addWidget(self.story_image_edit, 5, 1, 1, 2)
        self.story_image_btn = QtWidgets.QPushButton("Pick Image…", right)
        self.story_image_btn.clicked.connect(self._browse_story_image)
        form.addWidget(self.story_image_btn, 5, 3)
        r_lay.addLayout(form)

        # Beats table
        beats_hdr = QtWidgets.QHBoxLayout()
        beats_hdr.addWidget(
            QtWidgets.QLabel(
                "Timed Spoken Beats (Focus Term / ValueTracker Target):", right
            )
        )
        beats_hdr.addStretch(1)
        self.add_beat_btn = QtWidgets.QPushButton("+ Beat", right)
        self.add_beat_btn.clicked.connect(self._on_add_beat)
        self.del_beat_btn = QtWidgets.QPushButton("- Beat", right)
        self.del_beat_btn.clicked.connect(self._on_remove_beat)
        beats_hdr.addWidget(self.add_beat_btn)
        beats_hdr.addWidget(self.del_beat_btn)
        r_lay.addLayout(beats_hdr)

        self.beats_table = QtWidgets.QTableWidget(0, 5, right)
        self.beats_table.setHorizontalHeaderLabels(
            [
                "Beat ID",
                "Focus ID / Step",
                "Param Target",
                "Pause (s)",
                "Spoken Caption",
            ]
        )
        self.beats_table.horizontalHeader().setStretchLastSection(True)
        self.beats_table.setColumnWidth(0, 74)
        self.beats_table.setColumnWidth(1, 120)
        self.beats_table.setColumnWidth(2, 96)
        self.beats_table.setColumnWidth(3, 76)
        self.beats_table.itemChanged.connect(self._on_beat_cell_changed)
        r_lay.addWidget(self.beats_table, 2)

        # Payload JSON editor
        pl_hdr = QtWidgets.QHBoxLayout()
        pl_hdr.addWidget(
            QtWidgets.QLabel(
                "Scene Visual Payload (JSON — Equations, History, Math Expr, Matrix, Nodes):",
                right,
            )
        )
        pl_hdr.addStretch(1)
        self.reset_payload_btn = QtWidgets.QPushButton("Reset Template Default", right)
        self.reset_payload_btn.clicked.connect(self._on_reset_payload_default)
        self.apply_payload_btn = QtWidgets.QPushButton("Apply Payload JSON", right)
        self.apply_payload_btn.clicked.connect(self._apply_scene_edits)
        pl_hdr.addWidget(self.reset_payload_btn)
        pl_hdr.addWidget(self.apply_payload_btn)
        r_lay.addLayout(pl_hdr)

        self.payload_edit = QtWidgets.QPlainTextEdit(right)
        self.payload_edit.setFont(QtGui.QFont("Menlo", 11))
        r_lay.addWidget(self.payload_edit, 2)

        splitter.setSizes([310, 720])
        self.tabs.addTab(tab, "1. Storyboard && Pedagogy")

    def _build_preview_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setSpacing(8)

        ctrl = QtWidgets.QHBoxLayout()
        ctrl.addWidget(QtWidgets.QLabel("Scene:", tab))
        self.preview_scene_combo = QtWidgets.QComboBox(tab)
        self.preview_scene_combo.currentIndexChanged.connect(
            self._on_preview_scene_changed
        )
        ctrl.addWidget(self.preview_scene_combo, 1)

        self.play_btn = QtWidgets.QPushButton("▶ Play Scene", tab)
        self.play_btn.clicked.connect(self._toggle_play_preview)
        ctrl.addWidget(self.play_btn)

        self.restart_btn = QtWidgets.QPushButton("⏮ Restart", tab)
        self.restart_btn.clicked.connect(self._restart_preview)
        ctrl.addWidget(self.restart_btn)

        self.preview_time_label = QtWidgets.QLabel("0.00s / 0.00s", tab)
        self.preview_time_label.setMinimumWidth(115)
        ctrl.addWidget(self.preview_time_label)
        lay.addLayout(ctrl)

        # 16:9 Live Preview Canvas
        self.preview_canvas = QtWidgets.QLabel(tab)
        self.preview_canvas.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_canvas.setMinimumSize(640, 360)
        self.preview_canvas.setStyleSheet(
            "background: #070B12; border: 1px solid #293A57; border-radius: 8px;"
        )
        self.preview_canvas.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        lay.addWidget(self.preview_canvas, 1)

        # Scrubber Slider
        self.time_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, tab)
        self.time_slider.setRange(0, 1000)
        self.time_slider.valueChanged.connect(self._on_time_slider_changed)
        lay.addWidget(self.time_slider)

        # Beat Jump Buttons strip
        self.beat_buttons_widget = QtWidgets.QWidget(tab)
        self.beat_buttons_layout = QtWidgets.QHBoxLayout(self.beat_buttons_widget)
        self.beat_buttons_layout.setContentsMargins(0, 0, 0, 0)
        self.beat_buttons_layout.setSpacing(6)
        lay.addWidget(self.beat_buttons_widget)

        # Live ValueTracker Interactive Parameter Scrub Row
        vt_row = QtWidgets.QHBoxLayout()
        self.param_override_check = QtWidgets.QCheckBox(
            "Interactive ValueTracker Override:", tab
        )
        self.param_override_check.toggled.connect(self._on_param_override_toggled)
        vt_row.addWidget(self.param_override_check)

        self.param_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, tab)
        self.param_slider.setRange(0, 1000)
        self.param_slider.setEnabled(False)
        self.param_slider.valueChanged.connect(self._on_param_slider_changed)
        vt_row.addWidget(self.param_slider, 1)

        self.param_val_label = QtWidgets.QLabel("auto", tab)
        self.param_val_label.setMinimumWidth(88)
        vt_row.addWidget(self.param_val_label)
        lay.addLayout(vt_row)

        # Current beat caption readout
        self.preview_caption_label = QtWidgets.QLabel("", tab)
        self.preview_caption_label.setWordWrap(True)
        self.preview_caption_label.setStyleSheet(
            "background: #121A2B; color: #F8FAFC; padding: 8px 12px; "
            "border-radius: 6px; border: 1px solid #293A57; font-size: 12px;"
        )
        lay.addWidget(self.preview_caption_label)

        self.tabs.addTab(tab, "2. Live Animated Preview")

    def _build_export_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setSpacing(10)

        # Voice settings group
        v_box = QtWidgets.QGroupBox(
            "Narration Voice (Inherits Annolid PDF Speech / Voice Studio)", tab
        )
        v_lay = QtWidgets.QGridLayout(v_box)
        self.voice_desc_label = QtWidgets.QLabel("", v_box)
        self.voice_desc_label.setWordWrap(True)
        v_lay.addWidget(self.voice_desc_label, 0, 0, 1, 3)

        self.open_voice_btn = QtWidgets.QPushButton("Open Voice Studio…", v_box)
        self.open_voice_btn.clicked.connect(self.openVoiceStudioRequested.emit)
        v_lay.addWidget(self.open_voice_btn, 0, 3)

        v_lay.addWidget(QtWidgets.QLabel("Profile Override:", v_box), 1, 0)
        self.profile_combo = QtWidgets.QComboBox(v_box)
        v_lay.addWidget(self.profile_combo, 1, 1)

        self.silent_check = QtWidgets.QCheckBox(
            "Silent timing track (fast offline dry-run)", v_box
        )
        v_lay.addWidget(self.silent_check, 1, 2, 1, 2)
        lay.addWidget(v_box)

        # Output & encoding group
        o_box = QtWidgets.QGroupBox("Output Bundle & Render Settings", tab)
        o_lay = QtWidgets.QGridLayout(o_box)
        o_lay.addWidget(QtWidgets.QLabel("Output Directory:", o_box), 0, 0)
        self.out_dir_edit = QtWidgets.QLineEdit(
            str(Path("output/videos/explainer_preview")), o_box
        )
        o_lay.addWidget(self.out_dir_edit, 0, 1, 1, 2)
        browse_btn = QtWidgets.QPushButton("Browse…", o_box)
        browse_btn.clicked.connect(self._browse_out_dir)
        o_lay.addWidget(browse_btn, 0, 3)

        o_lay.addWidget(QtWidgets.QLabel("MP4 Filename:", o_box), 1, 0)
        self.mp4_name_edit = QtWidgets.QLineEdit(o_box)
        o_lay.addWidget(self.mp4_name_edit, 1, 1)

        o_lay.addWidget(QtWidgets.QLabel("FPS:", o_box), 1, 2)
        self.fps_spin = QtWidgets.QSpinBox(o_box)
        self.fps_spin.setRange(10, 60)
        self.fps_spin.setValue(30)
        o_lay.addWidget(self.fps_spin, 1, 3)

        self.per_beat_qa_check = QtWidgets.QCheckBox(
            "Generate per-beat QA stills && scene contact sheets", o_box
        )
        self.per_beat_qa_check.setChecked(True)
        o_lay.addWidget(self.per_beat_qa_check, 2, 0, 1, 2)

        self.reuse_vo_check = QtWidgets.QCheckBox(
            "Reuse cached beats (incremental re-synthesis)", o_box
        )
        self.reuse_vo_check.setChecked(True)
        o_lay.addWidget(self.reuse_vo_check, 2, 2, 1, 2)
        lay.addWidget(o_box)

        # Action Buttons Row
        act_row = QtWidgets.QHBoxLayout()
        self.qa_preview_btn = QtWidgets.QPushButton("1s Visual QA Preview", tab)
        self.qa_preview_btn.clicked.connect(
            lambda: self._start_render_job(qa_only=True)
        )
        self.render_mp4_btn = QtWidgets.QPushButton("Render 1080p MP4", tab)
        self.render_mp4_btn.clicked.connect(
            lambda: self._start_render_job(qa_only=False)
        )
        self.export_script_btn = QtWidgets.QPushButton("Export build_video.py", tab)
        self.export_script_btn.clicked.connect(self._on_export_script)
        self.copy_cli_btn = QtWidgets.QPushButton("Copy CLI Command", tab)
        self.copy_cli_btn.clicked.connect(self._on_copy_cli)
        for btn in (
            self.qa_preview_btn,
            self.render_mp4_btn,
            self.export_script_btn,
            self.copy_cli_btn,
        ):
            act_row.addWidget(btn)
        lay.addLayout(act_row)

        # Render log console
        self.log_box = QtWidgets.QPlainTextEdit(tab)
        self.log_box.setReadOnly(True)
        self.log_box.setPlaceholderText(
            "Render progress, QA still paths, and verification summary appear here…"
        )
        lay.addWidget(self.log_box, 1)

        self.tabs.addTab(tab, "3. Voice, Script && Export")

    # ------------------------------------------------------------------
    # State Sync & Storyboard Editing
    # ------------------------------------------------------------------

    def current_spec(self) -> ExplainerStoryboardSpec:
        self._sync_project_fields_from_ui()
        return self._spec

    def _load_spec_into_ui(self, spec: ExplainerStoryboardSpec) -> None:
        self._spec = copy.deepcopy(spec)
        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        self._syncing_scene_ui = True
        try:
            self.title_edit.setText(self._spec.title)
            self.brand_edit.setText(self._spec.brand_label)
            p_idx = self.palette_combo.findData(self._spec.palette)
            if p_idx >= 0:
                self.palette_combo.setCurrentIndex(p_idx)
            self.mp4_name_edit.setText(self._spec.output_filename)
            self.fps_spin.setValue(int(self._spec.fps))
            self._rebuild_scene_lists()
        finally:
            self._syncing_scene_ui = False

        if self._spec.scenes:
            self._current_scene_idx = 0
            self.scene_list.setCurrentRow(0)
            self._populate_scene_editor(0)
        self._refresh_audit_and_banner()
        self._refresh_preview_controls()

    def _rebuild_scene_lists(self) -> None:
        prev_row = max(0, self.scene_list.currentRow())
        self.scene_list.blockSignals(True)
        self.preview_scene_combo.blockSignals(True)
        self.scene_list.clear()
        self.preview_scene_combo.clear()
        for idx, sc in enumerate(self._spec.scenes):
            label = f"{idx + 1:02d}. {sc.short_tab} [{sc.template}]"
            self.scene_list.addItem(label)
            self.preview_scene_combo.addItem(f"{idx + 1:02d}. {sc.chapter_title}", idx)
        if self._spec.scenes:
            row = min(prev_row, len(self._spec.scenes) - 1)
            self.scene_list.setCurrentRow(row)
            self.preview_scene_combo.setCurrentIndex(row)
        self.scene_list.blockSignals(False)
        self.preview_scene_combo.blockSignals(False)

    def _populate_scene_editor(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._spec.scenes):
            return
        sc = self._spec.scenes[idx]
        self._syncing_scene_ui = True
        try:
            self.scene_id_edit.setText(sc.id)
            t_idx = self.scene_template_combo.findData(sc.template)
            if t_idx >= 0:
                self.scene_template_combo.setCurrentIndex(t_idx)
            self.scene_title_edit.setText(sc.chapter_title)
            self.scene_tab_edit.setText(sc.short_tab)
            self.scene_eyebrow_edit.setText(sc.eyebrow)
            a_idx = self.scene_accent_combo.findData(sc.accent)
            if a_idx >= 0:
                self.scene_accent_combo.setCurrentIndex(a_idx)
            self.scene_goal_edit.setText(sc.concept_goal)
            aside = sc.story_aside
            self.story_name_edit.setText(aside.name if aside is not None else "")
            self.story_anecdote_edit.setText(
                (aside.anecdote or aside.quote) if aside is not None else ""
            )
            self.story_image_edit.setText(
                (aside.portrait_path or aside.picture_path) if aside is not None else ""
            )
            sk_idx = self.story_kind_combo.findData(
                aside.story_kind if aside is not None else ""
            )
            self.story_kind_combo.setCurrentIndex(sk_idx if sk_idx >= 0 else 0)

            self.beats_table.blockSignals(True)
            self.beats_table.setRowCount(len(sc.beats))
            for r, b in enumerate(sc.beats):
                self.beats_table.setItem(r, 0, QtWidgets.QTableWidgetItem(b.id))
                self.beats_table.setItem(
                    r,
                    1,
                    QtWidgets.QTableWidgetItem("" if b.focus is None else str(b.focus)),
                )
                self.beats_table.setItem(
                    r,
                    2,
                    QtWidgets.QTableWidgetItem(
                        "" if b.param_target is None else f"{b.param_target:g}"
                    ),
                )
                self.beats_table.setItem(
                    r, 3, QtWidgets.QTableWidgetItem(f"{b.pause_after_s:.2f}")
                )
                self.beats_table.setItem(r, 4, QtWidgets.QTableWidgetItem(b.caption))
            self.beats_table.blockSignals(False)

            self.payload_edit.setPlainText(
                json.dumps(sc.payload or {}, indent=2, ensure_ascii=False)
            )
        finally:
            self._syncing_scene_ui = False

    def _sync_project_fields_from_ui(self) -> None:
        if self._syncing_scene_ui:
            return
        self._spec.title = self.title_edit.text().strip() or self._spec.title
        self._spec.brand_label = (
            self.brand_edit.text().strip() or self._spec.brand_label
        )
        pal = self.palette_combo.currentData()
        if pal:
            self._spec.palette = str(pal)
        if self.mp4_name_edit.text().strip():
            self._spec.output_filename = self.mp4_name_edit.text().strip()
        self._spec.fps = int(self.fps_spin.value())
        self._refresh_audit_and_banner()

    def _apply_scene_edits(self) -> None:
        if self._syncing_scene_ui:
            return
        idx = self._current_scene_idx
        if idx < 0 or idx >= len(self._spec.scenes):
            return
        sc = self._spec.scenes[idx]
        sc.id = self.scene_id_edit.text().strip() or sc.id
        tmpl = self.scene_template_combo.currentData()
        if tmpl:
            sc.template = str(tmpl)
        sc.chapter_title = self.scene_title_edit.text().strip() or sc.chapter_title
        sc.short_tab = self.scene_tab_edit.text().strip() or sc.short_tab
        sc.eyebrow = self.scene_eyebrow_edit.text().strip()
        acc = self.scene_accent_combo.currentData()
        if acc:
            sc.accent = str(acc)
        sc.concept_goal = self.scene_goal_edit.text().strip()
        s_name = self.story_name_edit.text().strip()
        s_anec = self.story_anecdote_edit.text().strip()
        s_img = self.story_image_edit.text().strip()
        s_kind = str(self.story_kind_combo.currentData() or "").strip()
        if s_name or s_anec or s_img:
            prev = sc.story_aside or StoryAside()
            sc.story_aside = StoryAside(
                figure_id=prev.figure_id,
                name=s_name,
                years=prev.years,
                location=prev.location,
                anecdote=s_anec,
                quote=prev.quote if not s_anec else "",
                portrait_path=s_img,
                picture_path=prev.picture_path if s_img else "",
                picture_caption=prev.picture_caption,
                picture_credit=prev.picture_credit,
                accent=prev.accent,
                story_kind=s_kind,
                badge=prev.badge,
                beat_id=prev.beat_id,
            )
        elif sc.story_aside is not None and not sc.story_aside.figure_id:
            sc.story_aside = None

        raw_pl = self.payload_edit.toPlainText().strip()
        if raw_pl:
            try:
                parsed = json.loads(raw_pl)
                if isinstance(parsed, dict):
                    sc.payload = parsed
            except json.JSONDecodeError as exc:
                self.status_label.setText(f"Payload JSON syntax error: {exc.msg}")
                return

        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        self._rebuild_scene_lists()
        self._refresh_audit_and_banner()
        self.status_label.setText(f"Updated scene '{sc.id}'.")

    def _browse_story_image(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Historical Portrait or Discovery Illustration",
            "",
            "Images (*.png *.jpg *.jpeg *.webp);;All Files (*)",
        )
        if path:
            self.story_image_edit.setText(path)
            self._apply_scene_edits()

    def _on_scene_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._spec.scenes):
            return
        self._current_scene_idx = row
        self._populate_scene_editor(row)

    def _on_template_changed(self) -> None:
        if self._syncing_scene_ui:
            return
        self._apply_scene_edits()

    def _on_reset_payload_default(self) -> None:
        tmpl = str(self.scene_template_combo.currentData() or "intuition_visual")
        self.payload_edit.setPlainText(
            json.dumps(
                _default_payload_for_template(tmpl), indent=2, ensure_ascii=False
            )
        )
        self._apply_scene_edits()

    def _on_beat_cell_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._syncing_scene_ui:
            return
        idx = self._current_scene_idx
        if idx < 0 or idx >= len(self._spec.scenes):
            return
        sc = self._spec.scenes[idx]
        r = item.row()
        if r < 0 or r >= len(sc.beats):
            return
        b = sc.beats[r]
        col = item.column()
        txt = item.text().strip()
        if col == 0 and txt:
            b.id = txt
        elif col == 1:
            b.focus = txt or None
        elif col == 2:
            if not txt:
                b.param_target = None
            else:
                try:
                    b.param_target = float(txt)
                except ValueError:
                    return
        elif col == 3:
            try:
                b.pause_after_s = max(0.0, float(txt))
            except ValueError:
                return
        elif col == 4:
            b.caption = txt
        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        self._refresh_audit_and_banner()

    def _on_add_beat(self) -> None:
        idx = self._current_scene_idx
        if idx < 0 or idx >= len(self._spec.scenes):
            return
        sc = self._spec.scenes[idx]
        next_id = f"b{len(sc.beats) + 1}"
        sc.beats.append(
            StoryboardBeatSpec(
                next_id, "Explain one focused intuition step cleanly here."
            )
        )
        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        self._populate_scene_editor(idx)
        self._refresh_audit_and_banner()

    def _on_remove_beat(self) -> None:
        idx = self._current_scene_idx
        if idx < 0 or idx >= len(self._spec.scenes):
            return
        sc = self._spec.scenes[idx]
        if len(sc.beats) <= 1:
            return
        row = self.beats_table.currentRow()
        if row < 0:
            row = len(sc.beats) - 1
        sc.beats.pop(row)
        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        self._populate_scene_editor(idx)
        self._refresh_audit_and_banner()

    def _on_add_scene(self) -> None:
        n = len(self._spec.scenes) + 1
        sc = StoryboardSceneSpec(
            id=f"{n:02d}_step_{n}",
            template="equation_anatomy",
            chapter_title=f"Step {n}: New Concept",
            short_tab=f"Step {n}",
            eyebrow=f"STEP {n} · ONE CONCEPT",
            accent=_ACCENT_CHOICES[(n - 1) % len(_ACCENT_CHOICES)],
            concept_goal="State the single intuition this step introduces.",
            beats=[
                StoryboardBeatSpec(
                    "b1", "Introduce the equation overview.", focus=None
                ),
                StoryboardBeatSpec("b2", "Spotlight the key component.", focus="rhs"),
            ],
            payload=_default_payload_for_template("equation_anatomy"),
        )
        self._spec.scenes.append(sc)
        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        self._rebuild_scene_lists()
        self.scene_list.setCurrentRow(len(self._spec.scenes) - 1)
        self._refresh_audit_and_banner()

    def _on_duplicate_scene(self) -> None:
        idx = self._current_scene_idx
        if idx < 0 or idx >= len(self._spec.scenes):
            return
        dup = copy.deepcopy(self._spec.scenes[idx])
        existing_ids = {s.id for s in self._spec.scenes}
        base_id = f"{dup.id}_copy"
        cand_id = base_id
        suffix = 2
        while cand_id in existing_ids:
            cand_id = f"{base_id}_{suffix}"
            suffix += 1
        dup.id = cand_id
        self._spec.scenes.insert(idx + 1, dup)
        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        self._rebuild_scene_lists()
        self.scene_list.setCurrentRow(idx + 1)
        self._refresh_audit_and_banner()

    def _move_scene(self, delta: int) -> None:
        idx = self._current_scene_idx
        new_idx = idx + delta
        if new_idx < 0 or new_idx >= len(self._spec.scenes):
            return
        self._spec.scenes[idx], self._spec.scenes[new_idx] = (
            self._spec.scenes[new_idx],
            self._spec.scenes[idx],
        )
        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        self._rebuild_scene_lists()
        self.scene_list.setCurrentRow(new_idx)
        self._refresh_audit_and_banner()

    def _on_remove_scene(self) -> None:
        if len(self._spec.scenes) <= 1:
            return
        idx = self._current_scene_idx
        if 0 <= idx < len(self._spec.scenes):
            self._spec.scenes.pop(idx)
            self._timeline_cache = estimate_storyboard_timeline(self._spec)
            self._rebuild_scene_lists()
            self.scene_list.setCurrentRow(max(0, idx - 1))
            self._refresh_audit_and_banner()

    def _refresh_audit_and_banner(self) -> None:
        audit = validate_explainer_storyboard(self._spec)
        st = audit.stats
        badge = "✓ Audit OK" if audit.ok else f"✗ {len(audit.errors)} Error(s)"
        tips = f" · {len(audit.warnings)} Pedagogy Tip(s)" if audit.warnings else ""
        self.banner_summary_label.setText(
            f"{self._spec.title}  |  {st['scenes']} scenes · {st['beats']} beats · "
            f"~{st['estimated_duration_s']}s  |  Palette: {self._spec.palette}  |  {badge}{tips}"
        )
        lines: list[str] = []
        if audit.ok and not audit.warnings:
            lines.append(
                "✓ Storyboard passes schema, safe math, and 1-concept-per-step pedagogy checks."
            )
        for e in audit.errors:
            lines.append(f"[ERROR] {e}")
        for w in audit.warnings:
            lines.append(f"[TIP] {w}")
        self.audit_box.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------
    # Tab 2: Live Animated Preview & Interactive ValueTracker Scrubber
    # ------------------------------------------------------------------

    def _on_tab_changed(self, tab_idx: int) -> None:
        if tab_idx == 1:
            self._refresh_preview_controls()
            self.render_live_preview_frame()
        else:
            self._stop_preview_playback()
        if tab_idx == 2:
            self._refresh_voice_banner()

    def _current_preview_scene_meta(self) -> dict[str, Any] | None:
        scenes = list(self._timeline_cache.get("scenes") or ())
        if not scenes:
            return None
        idx = max(0, min(len(scenes) - 1, int(self.preview_scene_combo.currentIndex())))
        return scenes[idx]

    def _refresh_preview_controls(self) -> None:
        self._timeline_cache = estimate_storyboard_timeline(self._spec)
        sc_meta = self._current_preview_scene_meta()
        # Clear existing beat buttons cleanly
        while self.beat_buttons_layout.count():
            item = self.beat_buttons_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if sc_meta is None:
            return
        for b in sc_meta.get("beats") or ():
            bid = str(b["id"])
            t_jump = float(b["local_start_s"]) + float(b["duration_s"]) * 0.80
            btn = QtWidgets.QPushButton(f"Beat {bid}", self.beat_buttons_widget)
            btn.setToolTip(str(b.get("caption") or ""))
            btn.clicked.connect(
                lambda _checked=False, tj=t_jump: self.seek_preview_time(tj)
            )
            self.beat_buttons_layout.addWidget(btn)
        self.beat_buttons_layout.addStretch(1)

        # Configure interactive ValueTracker slider bounds from scene payload
        sc_idx = max(
            0,
            min(
                len(self._spec.scenes) - 1, int(self.preview_scene_combo.currentIndex())
            ),
        )
        sc = self._spec.scenes[sc_idx]
        pl = sc.payload or {}
        if sc.template == "linear_transform" or (
            sc.template == "scene_3d"
            and str(pl.get("mode") or "").strip().lower() == "linear_transform_3d"
        ):
            p_min, p_max, p_init = 0.0, 1.0, 0.5
        else:
            p_min = float(pl.get("param_min", 0.0))
            p_max = float(pl.get("param_max", 5.0))
            p_init = float(pl.get("param_initial", (p_min + p_max) * 0.5))
        self._vt_bounds = (p_min, p_max)
        frac = (p_init - p_min) / max(p_max - p_min, 1e-6)
        self.param_slider.blockSignals(True)
        self.param_slider.setValue(int(round(max(0.0, min(1.0, frac)) * 1000)))
        self.param_slider.blockSignals(False)

    def _on_preview_scene_changed(self) -> None:
        self._preview_t = 0.0
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(0)
        self.time_slider.blockSignals(False)
        self._refresh_preview_controls()
        if self.tabs.currentIndex() == 1:
            self.render_live_preview_frame()

    def seek_preview_time(self, t_local: float) -> None:
        sc_meta = self._current_preview_scene_meta()
        if sc_meta is None:
            return
        dur = max(float(sc_meta["duration_s"]), 0.1)
        self._preview_t = max(0.0, min(dur, float(t_local)))
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(int(round((self._preview_t / dur) * 1000)))
        self.time_slider.blockSignals(False)
        self.render_live_preview_frame()

    def _on_time_slider_changed(self, value: int) -> None:
        sc_meta = self._current_preview_scene_meta()
        if sc_meta is None:
            return
        dur = max(float(sc_meta["duration_s"]), 0.1)
        self._preview_t = (float(value) / 1000.0) * dur
        self.render_live_preview_frame()

    def _toggle_play_preview(self) -> None:
        if self._is_playing:
            self._stop_preview_playback()
        else:
            self._is_playing = True
            self.play_btn.setText("⏸ Pause")
            self._play_timer.start()

    def _stop_preview_playback(self) -> None:
        self._is_playing = False
        self._play_timer.stop()
        self.play_btn.setText("▶ Play Scene")

    def _restart_preview(self) -> None:
        self.seek_preview_time(0.0)

    def _on_preview_tick(self) -> None:
        sc_meta = self._current_preview_scene_meta()
        if sc_meta is None:
            self._stop_preview_playback()
            return
        dur = max(float(sc_meta["duration_s"]), 0.1)
        self._preview_t += 0.05
        if self._preview_t >= dur:
            self._preview_t = dur
            self._stop_preview_playback()
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(int(round((self._preview_t / dur) * 1000)))
        self.time_slider.blockSignals(False)
        self.render_live_preview_frame()

    def _on_param_override_toggled(self) -> None:
        enabled = self.param_override_check.isChecked()
        self.param_slider.setEnabled(enabled)
        if not enabled:
            self.param_val_label.setText("auto")
        else:
            self._on_param_slider_changed(self.param_slider.value())
            return
        self.render_live_preview_frame()

    def _on_param_slider_changed(self, val: int) -> None:
        p_min, p_max = getattr(self, "_vt_bounds", (0.0, 5.0))
        v = p_min + (float(val) / 1000.0) * (p_max - p_min)
        self.param_val_label.setText(f"{v:.2f}")
        if self.param_override_check.isChecked():
            self.render_live_preview_frame()

    def render_live_preview_frame(self) -> Optional[QtGui.QImage]:
        """Render the current preview frame onto ``self.preview_canvas``."""
        sc_meta = self._current_preview_scene_meta()
        if sc_meta is None:
            return None
        sc_idx = max(
            0,
            min(
                len(self._spec.scenes) - 1, int(self.preview_scene_combo.currentIndex())
            ),
        )
        dur = max(float(sc_meta["duration_s"]), 0.1)
        self.preview_time_label.setText(f"{self._preview_t:.2f}s / {dur:.2f}s")

        # Update caption display for active beat
        active_cap = ""
        for b in sc_meta.get("beats") or ():
            if self._preview_t >= float(b["local_start_s"]) - 1e-3:
                active_cap = f"[{b['id']}] {b['caption']}"
        self.preview_caption_label.setText(active_cap or "(Lead-in)")

        param_override: float | None = None
        if self.param_override_check.isChecked():
            p_min, p_max = getattr(self, "_vt_bounds", (0.0, 5.0))
            param_override = p_min + (float(self.param_slider.value()) / 1000.0) * (
                p_max - p_min
            )

        target_w = max(640, self.preview_canvas.width() - 8)
        target_h = max(360, self.preview_canvas.height() - 8)
        try:
            img = render_storyboard_frame_qimage(
                self._spec,
                sc_idx,
                self._preview_t,
                timeline=self._timeline_cache,
                param_override=param_override,
                asset_root=(self._spec_path.parent if self._spec_path else None),
                scaled_size=(target_w, target_h),
            )
            self.preview_canvas.setPixmap(QtGui.QPixmap.fromImage(img))
            return img
        except Exception as exc:
            self.status_label.setText(f"Preview error: {exc}")
            return None

    # ------------------------------------------------------------------
    # Tab 3: File I/O, Voice Settings, Script Export & Background Render
    # ------------------------------------------------------------------

    def _refresh_voice_banner(self) -> None:
        try:
            settings = resolve_explainer_voice_settings()
            desc = describe_explainer_voice(settings)
        except Exception:
            desc = "Annolid default voice settings"
        self.voice_desc_label.setText(
            f"Active PDF Speech / Voice Studio default: {desc}"
        )

        prev = self.profile_combo.currentData()
        self.profile_combo.clear()
        self.profile_combo.addItem("(Use Active Annolid Default)", None)
        with contextlib.suppress(Exception):
            for prof in list_voice_profiles():
                name = str(prof.get("name") or "")
                if name:
                    self.profile_combo.addItem(name, name)
        if prev is not None:
            idx = self.profile_combo.findData(prev)
            if idx >= 0:
                self.profile_combo.setCurrentIndex(idx)

    def _on_load_preset_clicked(self) -> None:
        preset_id = str(self.preset_combo.currentData() or "softmax_3b1b")
        pal = str(self.palette_combo.currentData() or "3b1b_classic")
        self._load_spec_into_ui(build_explainer_preset(preset_id, palette=pal))
        self.status_label.setText(f"Loaded preset '{preset_id}'.")

    def _on_open_storyboard(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Explainer Storyboard",
            str(
                Path("output/videos").resolve()
                if Path("output/videos").exists()
                else Path.cwd()
            ),
            "Storyboards (*.json *.yaml *.yml);;All Files (*)",
        )
        if not path:
            return
        try:
            spec = load_explainer_storyboard(path)
            self._spec_path = Path(path)
            self._load_spec_into_ui(spec)
            self.out_dir_edit.setText(str(Path(path).parent))
            self.status_label.setText(f"Opened {path}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Open Failed", str(exc))

    def _on_save_storyboard(self) -> None:
        self._sync_project_fields_from_ui()
        default_path = str(
            self._spec_path
            or (
                Path(self.out_dir_edit.text().strip() or "output/videos/explainer")
                / "storyboard.json"
            )
        )
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Explainer Storyboard",
            default_path,
            "JSON Storyboard (*.json);;YAML Storyboard (*.yaml)",
        )
        if not path:
            return
        try:
            saved = save_explainer_storyboard(self._spec, path)
            self._spec_path = saved
            self.status_label.setText(f"Saved storyboard -> {saved}")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Save Failed", str(exc))

    def _browse_out_dir(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Output Directory",
            self.out_dir_edit.text().strip() or str(Path.cwd()),
        )
        if chosen:
            self.out_dir_edit.setText(chosen)

    def _on_export_script(self) -> None:
        self._sync_project_fields_from_ui()
        out_dir = (
            Path(self.out_dir_edit.text().strip() or "output/videos/explainer_preview")
            .expanduser()
            .resolve()
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        spec_file = save_explainer_storyboard(self._spec, out_dir / "storyboard.json")
        script_file = out_dir / "build_video.py"
        atomic_write_text(
            script_file,
            generate_explainer_script(spec_file.name, title=self._spec.title),
        )
        self._spec_path = spec_file
        self.log_box.appendPlainText(f"Exported storyboard -> {spec_file}")
        self.log_box.appendPlainText(f"Exported Python driver -> {script_file}")
        self.status_label.setText(f"Exported storyboard + build_video.py to {out_dir}")

    def _on_copy_cli(self) -> None:
        out_dir = self.out_dir_edit.text().strip() or "output/videos/explainer_preview"
        spec_path = str(self._spec_path or (Path(out_dir) / "storyboard.json"))
        flags = [
            "annolid-run",
            "explainer-video",
            "render",
            "--spec",
            spec_path,
            "--out-dir",
            out_dir,
        ]
        if self.per_beat_qa_check.isChecked():
            flags.append("--per-beat")
        if self.reuse_vo_check.isChecked():
            flags.append("--reuse-voiceover")
        if self.silent_check.isChecked():
            flags.append("--silent")
        cmd = shlex.join(flags)
        QtWidgets.QApplication.clipboard().setText(cmd)
        self.status_label.setText("Copied CLI command to clipboard.")
        self.log_box.appendPlainText(f"CLI: {cmd}")

    def _set_job_busy(self, busy: bool) -> None:
        self.qa_preview_btn.setEnabled(not busy)
        self.render_mp4_btn.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        self.cancel_btn.setVisible(busy)

    def _start_render_job(self, *, qa_only: bool) -> None:
        if self._job_thread is not None:
            return
        self._sync_project_fields_from_ui()
        audit = validate_explainer_storyboard(self._spec)
        if not audit.ok:
            self.log_box.appendPlainText(
                "Validation failed:\n" + "\n".join(audit.errors)
            )
            self.status_label.setText("Fix storyboard errors before rendering.")
            return

        out_dir = (
            Path(self.out_dir_edit.text().strip() or "output/videos/explainer_preview")
            .expanduser()
            .resolve()
        )
        spec_snapshot = copy.deepcopy(self._spec)
        save_explainer_storyboard(spec_snapshot, out_dir / "storyboard.json")
        per_beat = self.per_beat_qa_check.isChecked()
        reuse_vo = self.reuse_vo_check.isChecked()
        silent = qa_only or self.silent_check.isChecked()
        profile = self.profile_combo.currentData()
        fps = int(self.fps_spin.value())

        asset_root = self._spec_path.parent if self._spec_path else out_dir

        def _work(progress_cb: Callable[[str], None], is_cancelled: Callable[[], bool]):
            if is_cancelled():
                raise RuntimeError("Cancelled.")
            progress_cb(
                f"Starting {'QA preview' if qa_only else '1080p MP4 render'} -> {out_dir}"
            )
            return render_explainer_storyboard(
                spec_snapshot,
                out_dir,
                qa_only=qa_only,
                qa_per_beat=per_beat,
                reuse_voiceover=reuse_vo,
                silent=silent,
                profile=str(profile) if profile else None,
                fps=fps,
                asset_root=asset_root,
                progress_callback=progress_cb,
            )

        self._set_job_busy(True)
        worker = _ExplainerRenderWorker(_work)
        thread, bridge = attach_worker_to_thread(
            worker,
            owner=self,
            on_thread_finished=self._on_job_finished,
        )
        thread.started.connect(worker.run)
        bridge.connect(worker.progress, self._on_job_progress, arity=1)
        bridge.connect(worker.succeeded, self._on_job_succeeded, arity=1)
        bridge.connect(worker.failed, self._on_job_failed, arity=1)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)

        self._job_thread = thread
        self._job_worker = worker
        self._job_bridge = bridge
        thread.start()

    def _cancel_active_job(self) -> None:
        if self._job_worker is not None:
            self._job_worker.cancel()
            self.status_label.setText("Cancelling active render…")

    def _on_job_progress(self, msg: str) -> None:
        self.log_box.appendPlainText(msg)
        self.status_label.setText(msg)

    def _on_job_succeeded(self, result: Any) -> None:
        self._last_output_dir = getattr(result, "output_dir", None)
        summary = json.dumps(result.to_dict(), indent=2)
        self.log_box.appendPlainText("DONE:\n" + summary)
        if getattr(result, "video_path", None):
            self.status_label.setText(f"Rendered MP4 -> {result.video_path}")
        else:
            self.status_label.setText(
                f"QA stills ready ({len(result.qa_stills)} scenes, {len(result.contact_sheets)} contact sheets)."
            )

    def _on_job_failed(self, err: str) -> None:
        self.log_box.appendPlainText(f"[ERROR] {err}")
        self.status_label.setText(f"Render failed: {err}")

    def _on_job_finished(self) -> None:
        self._job_thread = None
        self._job_worker = None
        self._job_bridge = None
        self._set_job_busy(False)

    def select_tab(self, tab_name: str) -> None:
        mapping = {"storyboard": 0, "preview": 1, "export": 2}
        idx = mapping.get(str(tab_name or "").strip().lower(), 0)
        self.tabs.setCurrentIndex(idx)

    def shutdown(self) -> None:
        """Stop live preview playback and cancel any active background render job."""
        self._stop_preview_playback()
        worker = self._job_worker
        thread = self._job_thread
        bridge = self._job_bridge
        self._job_worker = None
        self._job_thread = None
        self._job_bridge = None
        if worker is not None:
            worker.cancel()
        if thread is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=0)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.shutdown()
        super().closeEvent(event)


class ExplainerVideoStudioDialog(QtWidgets.QDialog):
    """Non-modal desktop dialog hosting :class:`ExplainerVideoStudioWidget`."""

    openVoiceStudioRequested = QtCore.Signal()

    def __init__(
        self,
        *,
        initial_tab: str = "storyboard",
        initial_preset: str = "softmax_3b1b",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annolid Explainer Video Studio (3B1B / Lecture)")
        self.resize(1140, 760)
        self.setModal(False)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.studio = ExplainerVideoStudioWidget(self, initial_preset=initial_preset)
        self.studio.openVoiceStudioRequested.connect(self.openVoiceStudioRequested.emit)
        lay.addWidget(self.studio)
        self.studio.select_tab(initial_tab)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.studio.shutdown()
        super().closeEvent(event)


__all__ = [
    "ExplainerVideoStudioDialog",
    "ExplainerVideoStudioWidget",
]
