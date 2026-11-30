import functools
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, TYPE_CHECKING
import webbrowser

from qtpy import QtCore, QtGui, QtWidgets
from annolid.gui.qt_compat import configure_compact_combo
from annolid.gui.theme import (
    apply_modern_theme,
    apply_light_theme,
    apply_dark_theme,
    refresh_app_styles,
)

from annolid.gui.window_base import utils
from annolid.gui.window_base import newAction, format_tool_button_text

from annolid.gui.widgets.text_prompt import AiRectangleWidget
from annolid.gui.widgets.video_recording import RecordingWidget
from annolid.services.agent_update import resolve_update_runtime_options


if TYPE_CHECKING:
    from annolid.gui.app import AnnolidWindow


class MenuController:
    """Manage Annolid main window menus, tool actions, and related widgets."""

    def __init__(self, window: "AnnolidWindow") -> None:
        self._window = window
        self._action_factory = functools.partial(newAction, window)
        self._actions: Dict[str, QtWidgets.QAction] = {}

    def setup(self) -> None:
        """Create actions, populate menus/toolbars, and configure custom menus."""
        self._ensure_all_menus()
        self._ensure_docks_menu()
        self._create_core_actions()
        self._populate_tools_and_menus()
        self._reorder_top_menus()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _is_menu_alive(self, menu: object) -> bool:
        """Return True when a QMenu wrapper still points to a live Qt object."""
        if not isinstance(menu, QtWidgets.QMenu):
            return False
        try:
            _ = menu.title()
            _ = menu.menuAction()
            return True
        except RuntimeError:
            # PySide/PyQt raise when the wrapped C++ object has been deleted.
            return False

    def _ensure_named_menu(self, name: str, title: str) -> QtWidgets.QMenu:
        """Get a top-level menu by name, recreating it if missing/stale."""
        w = self._window
        if not hasattr(w, "menus"):
            w.menus = SimpleNamespace()
        menu = getattr(w.menus, name, None)
        if self._is_menu_alive(menu):
            try:
                menu.setTitle(w.tr(title))
                return menu
            except RuntimeError:
                pass
        menu = QtWidgets.QMenu(w.tr(title), w)
        setattr(w.menus, name, menu)
        return menu

    def _ensure_all_menus(self) -> None:
        """Create all custom menus for organized, user-friendly navigation."""
        w = self._window
        action = self._action_factory

        # Base menus can be missing in some UI reconstruction paths.
        # Ensure menu references are live wrappers before population/reorder.
        self._ensure_named_menu("file", "&File")
        self._ensure_named_menu("edit", "&Edit")
        self._ensure_named_menu("view", "&View")
        self._ensure_named_menu("help", "&Help")

        # Video Tools menu
        self._ensure_named_menu("video_tools", "&Video Tools")
        w.open_segment_editor_action = action(
            w.tr("Define Video Segments..."),
            w._open_segment_editor_dialog,
            shortcut="Ctrl+Alt+S",
            tip=w.tr("Define tracking segments for the current video"),
        )
        w.open_segment_editor_action.setEnabled(False)

        # AI & Models menu - central hub for machine learning
        self._ensure_named_menu("ai_models", "&AI && Models")

        # Analysis menu - reports and visualization
        self._ensure_named_menu("analysis", "&Analysis")

        # Convert menu - format conversions
        self._ensure_named_menu("convert", "&Convert")

        # Settings menu
        self._ensure_named_menu("settings", "&Settings")

    def _ensure_docks_menu(self) -> None:
        """Create a dynamic View->Docks submenu for showing/hiding dock widgets."""
        w = self._window
        self._docks_menu = QtWidgets.QMenu(w.tr("&Docks"), w)
        self._docks_menu.aboutToShow.connect(self._populate_docks_menu)

    def _iter_toggleable_docks(self) -> list[QtWidgets.QDockWidget]:
        w = self._window
        docks = [
            dock
            for dock in w.findChildren(QtWidgets.QDockWidget)
            if isinstance(dock, QtWidgets.QDockWidget)
        ]
        # Keep menu stable and easy to scan.
        docks.sort(key=lambda d: str(d.windowTitle() or d.objectName() or "").lower())
        return docks

    def _set_all_docks_visible(self, visible: bool) -> None:
        for dock in self._iter_toggleable_docks():
            try:
                dock.setVisible(bool(visible))
            except Exception:
                continue

    def _populate_docks_menu(self) -> None:
        menu = getattr(self, "_docks_menu", None)
        if menu is None:
            return
        menu.clear()
        # PDF view control is not a dock, but users expect it near dock/view toggles.
        try:
            toggle_pdf_view_action = getattr(
                self._window, "toggle_pdf_view_action", None
            )
            if isinstance(toggle_pdf_view_action, QtWidgets.QAction):
                toggle_pdf_view_action.setChecked(self._is_pdf_view_active())
                menu.addAction(toggle_pdf_view_action)
                menu.addSeparator()
        except Exception:
            pass
        docks = self._iter_toggleable_docks()
        if not docks:
            no_docks = QtWidgets.QAction(self._window.tr("No docks available"), menu)
            no_docks.setEnabled(False)
            menu.addAction(no_docks)
            return

        for dock in docks:
            try:
                action = dock.toggleViewAction()
                title = str(dock.windowTitle() or dock.objectName() or "").strip()
                if title:
                    action.setText(title)
                menu.addAction(action)
            except Exception:
                continue

        menu.addSeparator()
        show_all = QtWidgets.QAction(self._window.tr("Show All Docks"), menu)
        show_all.triggered.connect(lambda: self._set_all_docks_visible(True))
        menu.addAction(show_all)
        hide_all = QtWidgets.QAction(self._window.tr("Hide All Docks"), menu)
        hide_all.triggered.connect(lambda: self._set_all_docks_visible(False))
        menu.addAction(hide_all)

    def _create_core_actions(self) -> None:
        w = self._window
        here = w.here
        registry = self._actions
        settings_profile_specs = self._settings_profile_action_specs()

        w.createPolygonSAMMode = self._action_factory(
            w.tr("AI Polygons"),
            w.segmentAnything,
            icon="objects",
            tip=w.tr("Start creating polygons with segment anything"),
        )
        w.createPolygonSAMMode.setIcon(QtGui.QIcon(str(here / "icons/ai_polygons.svg")))

        # Configure in-tree actions from AnnolidWindowBase (do not replace them).
        # We wire draw-mode actions in AnnolidWindow after the canvas exists.
        try:
            w.actions.createAiPolygonMode.setIcon(QtGui.QIcon.fromTheme("objects"))
            w.actions.createAiPolygonMode.setToolTip(
                w.tr("Start drawing AI polygons. Ctrl+Click ends creation.")
            )
        except Exception:
            pass
        try:
            w.actions.createAiMaskMode.setIcon(QtGui.QIcon.fromTheme("objects"))
            w.actions.createAiMaskMode.setToolTip(
                w.tr("Start drawing AI masks. Ctrl+Click ends creation.")
            )
        except Exception:
            pass

        w.createGroundingSAMMode = self._action_factory(
            w.tr("Grounding SAM"),
            lambda: w.toggleDrawMode(False, createMode="grounding_sam"),
            None,
            "objects",
            w.tr("Start using grounding_sam"),
            enabled=False,
        )
        w.actions.createGroundingSAMMode = w.createGroundingSAMMode

        step_size = QtWidgets.QWidgetAction(w)
        step_size.setIcon(QtGui.QIcon(str(here / "icons/fast_forward.png")))
        step_size.setDefaultWidget(w.stepSizeWidget)
        w.stepSizeWidget.setWhatsThis(w.tr("Step for the next or prev image. e.g. 30"))
        w.stepSizeWidget.setEnabled(False)
        registry["step_size"] = step_size

        zoom_widget_action = QtWidgets.QWidgetAction(w)
        zoom_container = QtWidgets.QWidget(w)
        zoom_layout = QtWidgets.QVBoxLayout(zoom_container)
        zoom_layout.setContentsMargins(0, 0, 0, 0)
        zoom_layout.setSpacing(1)
        zoom_label = QtWidgets.QLabel(w.tr("Zoom"), zoom_container)
        zoom_label.setAlignment(QtCore.Qt.AlignCenter)
        zoom_layout.addWidget(zoom_label)
        zoom_layout.addWidget(w.zoomWidget)
        zoom_widget_action.setDefaultWidget(zoom_container)
        registry["zoom_widget"] = zoom_widget_action

        ai_model_action = QtWidgets.QWidgetAction(w)
        model_container = QtWidgets.QWidget(w)
        model_layout = QtWidgets.QVBoxLayout(model_container)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.setSpacing(1)
        model_label = QtWidgets.QLabel(w.tr("AI Model"), model_container)
        model_label.setAlignment(QtCore.Qt.AlignCenter)
        model_layout.addWidget(model_label)
        configure_compact_combo(
            w._selectAiModelComboBox,
            min_chars=14,
            popup_min_width=310,
            max_width=195,
        )
        w._selectAiModelComboBox.setMinimumWidth(145)
        model_layout.addWidget(w._selectAiModelComboBox)
        ai_model_action.setDefaultWidget(model_container)
        registry["ai_model_widget"] = ai_model_action

        simple_specs = [
            {
                "name": "open_video",
                "text": w.tr("&Open Video"),
                "slot": w.openVideo,
                "tip": w.tr("Open video"),
                "icon_path": here / "icons/open_video.png",
            },
            {
                "name": "open_youtube_video",
                "text": w.tr("Open &YouTube Video"),
                "slot": w.open_youtube_video,
                "tip": w.tr("Download a YouTube video and open it in Annolid"),
            },
            {
                "name": "advance_params",
                "text": w.tr("&Advanced Parameters"),
                "slot": w.set_advanced_params,
                "tip": w.tr("Advanced Parameters"),
            },
            settings_profile_specs["advanced_parameters"]["apply"],
            settings_profile_specs["advanced_parameters"]["save"],
            {
                "name": "open_audio",
                "text": w.tr("&Open Audio"),
                "slot": w.openAudio,
                "tip": w.tr("Open Audio"),
            },
            {
                "name": "open_3d",
                "text": w.tr("Open &3D File…"),
                "slot": self._open_3d_file,
                "tip": w.tr(
                    "Open a 3D model file (STL, OBJ, PLY, GLB, GLTF, CSV, XYZ) in Three.js viewer. OBJ files with MTL material files are supported."
                ),
                "icon_path": here / "icons/visualization.png",
            },
            {
                "name": "open_caption",
                "text": w.tr("Open &Caption"),
                "slot": w.openCaption,
                "tip": w.tr(
                    "Open caption widget for adding text captions to images/videos"
                ),
            },
            {
                "name": "import_svg_overlay",
                "text": w.tr("Import &Vector Overlay…"),
                "slot": w.importSvgOverlay,
                "tip": w.tr(
                    "Import SVG, PDF, or PDF-compatible Illustrator vectors as editable overlay shapes"
                ),
            },
            {
                "name": "import_label_image_overlay",
                "text": w.tr("Import &Label Image Overlay…"),
                "slot": w.importLabelImageOverlay,
                "tip": w.tr(
                    "Import an integer-valued TIFF labels image as a colorized atlas overlay"
                ),
            },
            {
                "name": "import_raster_image_layers",
                "text": w.tr("Import &TIFF Layers…"),
                "slot": w.importRasterImageLayers,
                "tip": w.tr(
                    "Import multiple large TIFF images as additional raster layers"
                ),
            },
            {
                "name": "import_label_image_mapping",
                "text": w.tr("Import Label &Mapping…"),
                "slot": w.importLabelImageMapping,
                "tip": w.tr(
                    "Import a CSV/TSV mapping from region ids to acronyms and names"
                ),
            },
            {
                "name": "toggle_vector_overlays_visible",
                "text": w.tr("Show &Vector Overlays"),
                "slot": w.toggleVectorOverlaysVisible,
                "tip": w.tr("Show or hide imported vector overlay layers"),
                "checkable": True,
                "checked": True,
            },
            {
                "name": "toggle_label_image_overlay_visible",
                "text": w.tr("Show &Label Image Overlay"),
                "slot": w.toggleLabelImageOverlayVisible,
                "tip": w.tr("Show or hide the loaded label image overlay"),
                "checkable": True,
                "checked": False,
            },
            {
                "name": "toggle_optical_flow_overlay_visible",
                "text": w.tr("Show Optical &Flow Overlay"),
                "slot": w.toggleOpticalFlowOverlayVisible,
                "tip": w.tr("Show or hide the optical flow canvas overlay"),
                "checkable": True,
                "checked": True,
            },
            {
                "name": "toggle_depth_overlay_visible",
                "text": w.tr("Show &Depth Overlay"),
                "slot": w.toggleDepthOverlayVisible,
                "tip": w.tr("Show or hide the depth preview canvas overlay"),
                "checkable": True,
                "checked": True,
            },
            {
                "name": "set_label_image_overlay_opacity",
                "text": w.tr("Set Label Overlay &Opacity…"),
                "slot": w.setLabelImageOverlayOpacity,
                "tip": w.tr("Adjust the opacity of the loaded label image overlay"),
            },
            {
                "name": "clear_label_image_overlay",
                "text": w.tr("&Clear Label Image Overlay"),
                "slot": w.clearLabelImageOverlay,
                "tip": w.tr(
                    "Remove the current label image overlay from the large-image viewer"
                ),
            },
            {
                "name": "optimize_large_tiff",
                "text": w.tr("Optimize Large &TIFF for Fast Viewing…"),
                "slot": w.optimizeLargeImageForViewing,
                "tip": w.tr(
                    "Build a pyramidal cached TIFF for faster future pan/zoom sessions"
                ),
            },
            {
                "name": "show_large_tiff_cache_info",
                "text": w.tr("Large TIFF Cache &Info…"),
                "slot": w.showLargeImageCacheInfo,
                "tip": w.tr(
                    "Show cache location, size, and the current optimized TIFF cache"
                ),
            },
            {
                "name": "configure_large_tiff_cache_limits",
                "text": w.tr("Configure Large TIFF Cache &Limits…"),
                "slot": w.configureLargeImageCachePolicy,
                "tip": w.tr(
                    "Set how many optimized TIFF caches Annolid keeps and how much disk space they may use"
                ),
            },
            {
                "name": "open_large_tiff_cache_folder",
                "text": w.tr("Open Large TIFF Cache &Folder"),
                "slot": w.openLargeImageCacheFolder,
                "tip": w.tr("Open the folder where optimized TIFF caches are stored"),
            },
            {
                "name": "clear_current_large_tiff_cache",
                "text": w.tr("Clear Current TIFF &Cache…"),
                "slot": w.clearCurrentLargeImageCache,
                "tip": w.tr("Delete the optimized cache for the current image only"),
            },
            {
                "name": "clear_all_large_tiff_caches",
                "text": w.tr("Clear &All TIFF Caches…"),
                "slot": w.clearAllLargeImageCaches,
                "tip": w.tr("Delete all optimized TIFF caches created by Annolid"),
            },
            {
                "name": "export_vector_overlay",
                "text": w.tr("Export Corrected &Overlay…"),
                "slot": w.exportVectorOverlay,
                "tip": w.tr(
                    "Export the selected corrected vector overlay as SVG or JSON"
                ),
            },
            {
                "name": "open_ai_chat",
                "text": w.tr("Annolid &Bot…"),
                "slot": w.open_annolid_bot_dock,
                "tip": w.tr(
                    "Open Annolid Bot with multimodal chat, canvas/window sharing, and voice interaction"
                ),
                "icon_path": here / "icons/icon_annolid.png",
            },
            {
                "name": "draft_research_paper",
                "text": w.tr("Draft Research Paper with Swarm…"),
                "slot": w.open_research_paper_swarm,
                "tip": w.tr(
                    "Seed Annolid Bot with the multi-agent research paper workflow"
                ),
            },
            {
                "name": "open_memory_manager",
                "text": w.tr("&Memory Manager…"),
                "slot": self._open_memory_manager,
                "tip": w.tr(
                    "Create, browse, edit, and delete memory records across scopes"
                ),
            },
            {
                "name": "open_agent_workspace_onboarding",
                "text": w.tr("Agent Workspace &Onboarding…"),
                "slot": self._open_agent_workspace_onboarding,
                "tip": w.tr(
                    "Guide workspace template initialization, updates, and prune operations"
                ),
            },
            {
                "name": "open_agent_capabilities",
                "text": w.tr("Agent &Capabilities…"),
                "slot": self._open_agent_capabilities,
                "tip": w.tr(
                    "Inspect combined agent tools, skills, and task-based suggestions"
                ),
            },
            {
                "name": "open_runtime_manager",
                "text": w.tr("&Runtime && Optional Packages…"),
                "slot": w.open_runtime_manager_dialog,
                "tip": w.tr(
                    "Inspect and install optional ML, tracking, scientific, and WebEngine runtimes on demand"
                ),
            },
            {
                "name": "open_florence2",
                "text": w.tr("Florence-&2 Assistant"),
                "slot": w.openFlorence2,
                "tip": w.tr(
                    "Florence-2 captioning and segmentation panel for the current project"
                ),
                "icon_path": here / "icons/florence2.svg",
            },
            {
                "name": "open_image_editing",
                "text": w.tr("Image &Editing…"),
                "slot": w.openImageEditing,
                "tip": w.tr(
                    "Generate/edit images with Diffusers or stable-diffusion.cpp (supports Qwen-Image GGUF presets)"
                ),
                "icon_path": here / "icons/image_editing.svg",
            },
            {
                "name": "downsample_video",
                "text": w.tr("&Downsample Video(s)…"),
                "slot": w.downsample_videos,
                "tip": w.tr("Downsample one video or a folder of videos"),
            },
            {
                "name": "zones",
                "text": w.tr("&Zones…"),
                "slot": w.open_zone_manager,
                "tip": w.tr(
                    "Open the zone dock to draw, label, recolor, and export explicit zone shapes"
                ),
            },
            {
                "name": "run_optical_flow",
                "text": w.tr("Run &Optical Flow..."),
                "slot": w.run_optical_flow_tool,
                "tip": w.tr(
                    "Run optical flow with saved settings, preview on canvas, and optionally export stats"
                ),
            },
            {
                "name": "tracking_reports",
                "text": w.tr("&Tracking Reports"),
                "slot": w.trigger_gap_analysis,
                "tip": w.tr("Generate tracking reports for the selected video"),
            },
            {
                "name": "identity_governor",
                "text": w.tr("&Identity Governor…"),
                "slot": w.open_identity_governor_dialog,
                "tip": w.tr(
                    "Review and repair identity swaps using policy-based distance, zone, and area rules"
                ),
            },
            {
                "name": "sam3_reset_session",
                "text": w.tr("Reset SAM3 &Session"),
                "slot": w.reset_sam3_session,
                "tip": w.tr(
                    "Reset active SAM3 session state without restarting the app"
                ),
            },
            {
                "name": "sam3_close_session",
                "text": w.tr("Close SAM3 S&ession"),
                "slot": w.close_sam3_session,
                "tip": w.tr("Close active SAM3 session and release its resources"),
            },
            {
                "name": "sam3_remove_object",
                "text": w.tr("Remove SAM3 &Object…"),
                "slot": w.remove_sam3_object,
                "tip": w.tr(
                    "Remove one tracked object by object ID from the active SAM3 session"
                ),
            },
            {
                "name": "analysis_studio",
                "text": w.tr("Analysis && &Reporting Studio…"),
                "slot": w.open_analysis_studio,
                "shortcut": "Ctrl+Shift+R",
                "tip": w.tr(
                    "Open unified workbench for Track QC, Kinematics, Freezing, Ethograms, IRR, Cohort Stats, and HTML5/SVG Reports"
                ),
                "icon_name": "visualization",
            },
            {
                "name": "fastpose_studio",
                "text": w.tr("&FastPose Studio (Train, Infer && Reports)…"),
                "slot": w.open_fastpose_studio,
                "tip": w.tr(
                    "Train FastPose v2.1 models (ResNet-18, ShuffleNetV2, MobileNetV3-Small, RepRes), run batched/ONNX/INT8 inference & temporal tracking, benchmark vs. SLEAP, and generate HTML/Markdown/CSV results reports"
                ),
                "icon_name": "train",
            },
            {
                "name": "voice_studio",
                "text": w.tr("&Voice && Narration Studio…"),
                "slot": w.open_voice_studio,
                "tip": w.tr(
                    "Configure Pocket (Kyutai), Kokoro, Chatterbox, and gTTS voices, save/share portable voice profile bundles, preview speech, export WAV/MP3 audio, and generate multi-scene narration packs with SRT captions"
                ),
            },
            {
                "name": "ocr_studio",
                "text": w.tr("&OCR Studio (OCRia-nano-1)…"),
                "slot": w.open_ocr_studio,
                "tip": w.tr(
                    "Run local CPU OCR (llamaindex/OCRia-nano-1) on canvas frames, images, video frames, and scanned PDFs, add OCR boxes to canvas, and export Markdown/JSON/CSV/SRT/LabelMe"
                ),
            },
            {
                "name": "pose_workbench",
                "text": w.tr("&Pose Estimation Workbench…"),
                "slot": w.open_pose_workbench,
                "shortcut": "Ctrl+Shift+P",
                "tip": w.tr(
                    "Evaluate pose predictions (RMSE/PCK/OKS), filter & interpolate tracks, extract active-learning outliers, compute pose kinematics, render labeled videos, swap identities, and run Label QC"
                ),
                "icon_name": "visualization",
            },
            {
                "name": "pose_label_qc",
                "text": w.tr("Pose Label &QC…"),
                "slot": lambda: w.open_pose_workbench(initial_tab="qc"),
                "tip": w.tr(
                    "Run automated pose label quality checks (L/R swaps, chimeras, duplicate/split instances, bone & extent outliers, chain order, negative conflicts)"
                ),
            },
            {
                "name": "next_labeled_frame",
                "text": w.tr("Next &Labeled Frame"),
                "slot": w.jumpToNextLabeledFrame,
                "shortcut": "Ctrl+Alt+Right",
                "tip": w.tr(
                    "Jump forward to the next labeled frame (including negative frames)"
                ),
            },
            {
                "name": "prev_labeled_frame",
                "text": w.tr("Previous La&beled Frame"),
                "slot": w.jumpToPrevLabeledFrame,
                "shortcut": "Ctrl+Alt+Left",
                "tip": w.tr(
                    "Jump backward to the previous labeled frame (including negative frames)"
                ),
            },
            {
                "name": "delete_predictions_outside_range",
                "text": w.tr("Delete Predictions &Outside Frame Range…"),
                "slot": w.promptDeletePredictionsOutsideRange,
                "tip": w.tr(
                    "Delete predicted annotations before Start Frame and after End Frame while protecting manual seeds and negative frames"
                ),
            },
            {
                "name": "tracking_stats_dashboard",
                "text": w.tr("Tracking Stats &Dashboard…"),
                "slot": w.open_tracking_stats_dashboard,
                "tip": w.tr(
                    "Analyze and visualize manual/abnormal tracking stats across videos"
                ),
            },
            {
                "name": "behavior_time_budget",
                "text": w.tr("&Behavior Time Budget"),
                "slot": w.show_behavior_time_budget_dialog,
                "tip": w.tr("Summarise recorded behavior events"),
            },
            {
                "name": "labeling_progress_dashboard",
                "text": w.tr("Labeling &Progress Dashboard…"),
                "slot": w.open_labeling_progress_dashboard,
                "tip": w.tr(
                    "Show labeling stats, activity, and gamified project progress"
                ),
            },
            {
                "name": "run_agent",
                "text": w.tr("Run &Agent Analysis…"),
                "slot": w.open_agent_run_dialog,
                "tip": w.tr("Configure and launch the unified agent pipeline"),
                "icon_name": "visualization",
            },
            # New streamlined wizard actions
            {
                "name": "new_project_wizard",
                "text": w.tr("&New Project…"),
                "slot": w.open_new_project_wizard,
                "shortcut": "Ctrl+Shift+N",
                "tip": w.tr("Create a new annotation project with guided wizard"),
            },
            {
                "name": "open_project",
                "text": w.tr("Open &Project…"),
                "slot": getattr(w, "open_project", lambda: None),
                "shortcut": "Ctrl+Shift+O",
                "tip": w.tr("Open an existing Annolid project folder"),
            },
            {
                "name": "project_hub",
                "text": w.tr("Project && &Workflow Hub…"),
                "slot": getattr(w, "open_project_hub", lambda: None),
                "tip": w.tr(
                    "Inspect active project stats, live workflow progress, and recent projects"
                ),
            },
            {
                "name": "audit_annotations",
                "text": w.tr("Audit &Annotations…"),
                "slot": getattr(w, "open_annotation_audit_dialog", lambda: None),
                "tip": w.tr(
                    "Audit LabelMe JSON pairs and AnnotationStore NDJSON files in the active project or a folder"
                ),
            },
            {
                "name": "export_project",
                "text": w.tr("Export &Project Bundle…"),
                "slot": getattr(w, "export_current_project", lambda: None),
                "tip": w.tr(
                    "Export active project configuration, annotations, and media to a folder or ZIP archive"
                ),
            },
            {
                "name": "export_dataset_wizard",
                "text": w.tr("&Export Dataset…"),
                "slot": w.open_export_dataset_wizard,
                "tip": w.tr("Export annotations to COCO, YOLO, or JSONL format"),
            },
            {
                "name": "training_wizard",
                "text": w.tr("Training &Wizard…"),
                "slot": w.open_training_wizard,
                "tip": w.tr("Step-by-step training configuration wizard"),
            },
            {
                "name": "model_zoo",
                "text": w.tr("Pretrained Model &Zoo…"),
                "slot": getattr(w, "open_model_zoo", lambda: None),
                "tip": w.tr(
                    "Browse, download, install, and share pretrained models by behavioral paradigm (~/.annolid/models)"
                ),
                "icon_name": "models",
            },
            {
                "name": "training_dashboard",
                "text": w.tr("Training &Monitor && Visualization…"),
                "slot": w.open_training_dashboard,
                "tip": w.tr(
                    "Open unified Training Monitor & Visualization Dashboard (live curves, run comparison, plots, and TensorBoard)"
                ),
                "icon_path": here / "icons/visualization.png",
            },
            {
                "name": "inference_wizard",
                "text": w.tr("&Inference Wizard…"),
                "slot": w.open_inference_wizard,
                "tip": w.tr("Run inference on videos with trained models"),
            },
            {
                "name": "polygon_classifier_workbench",
                "text": w.tr("&Polygon Classifier Workbench…"),
                "slot": w.open_polygon_classifier_workbench,
                "tip": w.tr(
                    "Create polygon feature datasets, train behavior classifiers, and run inference"
                ),
            },
            {
                "name": "project_schema",
                "text": w.tr("Project &Schema"),
                "slot": w.open_project_schema_dialog,
                "tip": w.tr("Edit categories, modifiers, and behaviors"),
            },
            {
                "name": "import_boris",
                "text": w.tr("Import &BORIS Project / Events…"),
                "slot": getattr(w, "import_boris_dialog", lambda: None),
                "tip": w.tr(
                    "Import BORIS (.boris) ethogram, subjects, modifiers, exclusions, and observation events, or BORIS CSV/TSV files"
                ),
            },
            {
                "name": "export_boris",
                "text": w.tr("Export to BORIS (.boris / CSV)…"),
                "slot": getattr(w, "export_boris_dialog", lambda: None),
                "tip": w.tr(
                    "Export project schema and recorded behavior events to .boris or BORIS Tabular/Aggregated CSV"
                ),
            },
            {
                "name": "boris_sync_dock",
                "text": w.tr("Synchronized &Cameras && Data Streams…"),
                "slot": getattr(w, "open_boris_sync_dock", lambda: None),
                "tip": w.tr(
                    "Open BORIS-style synchronized multi-camera video views and external CSV/TSV physiological data plotter"
                ),
            },
            {
                "name": "convert_csv",
                "text": w.tr("&Export Tracking CSV(s)"),
                "slot": w.convert_labelme_json_to_csv,
                "tip": w.tr("Export tracking CSV files from LabelMe JSON predictions"),
            },
            {
                "name": "extract_shape_keypoints",
                "text": w.tr("&Extract Shape Keypoints"),
                "slot": w.extract_and_save_shape_keypoints,
                "tip": w.tr("Extract Shape Keypoints"),
            },
            {
                "name": "convert_sleap",
                "text": w.tr("&SLEAP (.slp / .h5) Import && Export…"),
                "slot": w.convert_sleap_h5_to_labelme,
                "tip": w.tr(
                    "Import SLEAP (.slp, .pkg.slp, .analysis.h5) or export Annolid pose annotations to SLEAP"
                ),
            },
            {
                "name": "convert_deeplabcut",
                "text": w.tr("&DeepLabCut / Lightning Pose Import && Export…"),
                "slot": w.convert_deeplabcut_csv_to_labelme,
                "tip": w.tr(
                    "Import DeepLabCut / Lightning Pose CSV/H5 or training data, or export Annolid annotations to DLC / SimBA format"
                ),
            },
            {
                "name": "convert_labelme2yolo_format",
                "text": w.tr("&Convert Labelme to YOLO format"),
                "slot": w.convert_labelme2yolo_format,
                "tip": w.tr("Convert Labelme to YOLO format"),
            },
            {
                "name": "batch_rename_labels",
                "text": w.tr("&Batch Rename Shape Labels..."),
                "slot": w.batch_rename_shape_labels,
                "tip": w.tr(
                    "Rename shape labels across LabelMe JSON and AnnotationStore files"
                ),
            },
            {
                "name": "pose_schema",
                "text": w.tr("Pose && Keypoint &Manager"),
                "slot": w.open_pose_schema_dialog,
                "tip": w.tr(
                    "Open unified pose/keypoint manager (schema path, order, sequencing)"
                ),
            },
            {
                "name": "place_preference",
                "text": w.tr("&Zone Analysis"),
                "slot": w.place_preference_analyze,
                "tip": w.tr(
                    "Export legacy place-preference CSV or generic zone metrics from saved zones"
                ),
            },
            {
                "name": "about_annolid",
                "text": w.tr("&About Annolid"),
                "slot": w.about_annolid_and_system_info,
                "tip": w.tr("About Annolid"),
            },
            {
                "name": "help_docs",
                "text": w.tr("&Docs"),
                "slot": lambda: self._open_help_url("https://cplab.science/annolid"),
                "tip": w.tr("Open Annolid documentation website"),
            },
            {
                "name": "help_tutorials",
                "text": w.tr("&Tutorials"),
                "slot": lambda: self._open_help_url(
                    "https://github.com/healthonrails/annolid/tree/main/docs/tutorials"
                ),
                "tip": w.tr("Open Annolid tutorials on GitHub"),
            },
            {
                "name": "help_check_updates",
                "text": w.tr("Check for &Updates"),
                "slot": self._check_for_updates_from_help,
                "tip": w.tr("Check Annolid update availability"),
            },
            {
                "name": "help_update_now",
                "text": w.tr("&Update Annolid Now"),
                "slot": self._run_update_from_help,
                "tip": w.tr("Run Annolid self-update now"),
            },
            {
                "name": "coco",
                "text": w.tr("LabelMe -> &COCO"),
                "slot": w.coco,
                "shortcut": "Ctrl+C+O",
                "tip": w.tr("Export LabelMe annotations to a COCO train/valid dataset"),
                "icon_path": here / "icons/coco.png",
            },
            {
                "name": "coco_to_labelme",
                "text": w.tr("COCO to &LabelMe"),
                "slot": w.coco_to_labelme,
                "tip": w.tr("Convert COCO annotations to LabelMe JSON files"),
            },
            {
                "name": "save_labels",
                "text": w.tr("&Save labels"),
                "slot": w.save_labels,
                "shortcut": "Ctrl+Shift+L",
                "tip": w.tr("Save labels to txt file"),
                "icon_path": here / "icons/label_list.png",
            },
            {
                "name": "frames",
                "text": w.tr("&Select / Extract frames"),
                "slot": w.frames,
                "shortcut": "Ctrl+Shift+E",
                "tip": w.tr(
                    "Select diverse frames for pose or segmentation (queue in video or extract images)"
                ),
                "icon_path": here / "icons/extract_frames.png",
            },
            {
                "name": "models",
                "text": w.tr("&Train models"),
                "slot": w.models,
                "shortcut": "Ctrl+Shift+T",
                "tip": w.tr("Train neural networks"),
                "icon_path": here / "icons/models.png",
            },
            {
                "name": "tracks",
                "text": w.tr("&Track Animals"),
                "slot": w.tracks,
                "shortcut": "Ctrl+Shift+O",
                "tip": w.tr("Track animals and Objects"),
                "icon_path": here / "icons/track.png",
            },
            {
                "name": "glitter2",
                "text": w.tr("&Glitter2"),
                "slot": w.glitter2,
                "shortcut": "Ctrl+Shift+G",
                "tip": w.tr("Convert to Glitter2 nix format"),
                "icon_path": here / "icons/glitter2_logo.png",
            },
            {
                "name": "quality_control",
                "text": w.tr("&Quality Control"),
                "slot": w.quality_control,
                "shortcut": "Ctrl+Shift+Q",
                "tip": w.tr("Convert to tracking results to labelme format"),
                "icon_path": here / "icons/quality_control.png",
            },
            {
                "name": "visualization",
                "text": w.tr("&Visualization"),
                "slot": w.visualization,
                "shortcut": "Ctrl+Shift+V",
                "tip": w.tr(
                    "Open Training Monitor & Visualization Dashboard (metrics curves, plots, and TensorBoard)"
                ),
                "icon_path": here / "icons/visualization.png",
            },
            {
                "name": "toggle_pose_edges",
                "text": w.tr("Show Pose &Edges"),
                "slot": w.toggle_pose_edges_display,
                "tip": w.tr("Show/hide pose skeleton edges on the canvas"),
                "checkable": True,
                "checked": bool(getattr(w, "_show_pose_edges", False)),
            },
            {
                "name": "toggle_agent_mode",
                "text": w.tr("&Agent Mode"),
                "slot": w.toggle_agent_mode,
                "tip": w.tr("Show or hide agent-powered workflow tools"),
                "checkable": True,
                "checked": bool(getattr(w, "_agent_mode_enabled", True)),
            },
            {
                "name": "toggle_embedding_search",
                "text": w.tr("Frame Search (&Embedding)"),
                "slot": w.toggle_embedding_search,
                "tip": w.tr("Show/hide frame search (embedding) dock"),
                "checkable": True,
                "checked": bool(getattr(w, "_show_embedding_search", False)),
            },
            {
                "name": "toggle_pose_bbox_display",
                "text": w.tr("Show Pose &BBoxes"),
                "slot": w.toggle_pose_bbox_display,
                "tip": w.tr("Show/hide pose bounding boxes on the canvas"),
                "checkable": True,
                "checked": bool(getattr(w, "_show_pose_bboxes", True)),
            },
            {
                "name": "toggle_pose_bbox_save",
                "text": w.tr("Save Pose &BBoxes"),
                "slot": w.toggle_pose_bbox_saving,
                "tip": w.tr("Save pose bounding boxes for YOLO pose inference"),
                "checkable": True,
                "checked": bool(getattr(w, "_save_pose_bbox", True)),
            },
            {
                "name": "video_depth_anything",
                "text": w.tr("Video Depth Anything..."),
                "slot": w.run_video_depth_anything,
                "tip": w.tr("Estimate depth for a video with Video-Depth-Anything"),
                "icon_path": here / "icons/depth_anything.svg",
            },
            {
                "name": "sam3d_reconstruct",
                "text": w.tr("Reconstruct 3D (SAM 3D)..."),
                "slot": w.run_sam3d_reconstruction,
                "tip": w.tr("Generate a 3D Gaussian splat from video"),
                "icon_path": here / "icons/reconstruct_3d.svg",
            },
            {
                "name": "build_brain_3d_model",
                "text": w.tr("Build Brain 3D Model..."),
                "slot": w.startBrain3DReconstructionWorkflow,
                "tip": w.tr(
                    "Reconstruct canonical 3D region tracks from sagittal polygon pages"
                ),
                "icon_path": here / "icons/reconstruct_3d.svg",
            },
            {
                "name": "open_brain_3d_session",
                "text": w.tr("Open Brain 3D Session"),
                "slot": w.openBrain3DSession,
                "tip": w.tr(
                    "Open the Brain 3D session dock for coronal plane and region-state editing"
                ),
            },
            {
                "name": "regenerate_brain_3d_coronal",
                "text": w.tr("Regenerate Coronal Planes"),
                "slot": w.regenerateBrain3DCoronalPlanes,
                "tip": w.tr(
                    "Generate synchronized editable coronal polygons from Brain 3D model"
                ),
            },
            {
                "name": "brain_3d_create_region_on_plane",
                "text": w.tr("Create Region On Plane"),
                "slot": w.createBrain3DRegionOnPlane,
                "tip": w.tr(
                    "Create the selected Brain 3D region on the active coronal plane"
                ),
            },
            {
                "name": "brain_3d_hide_region_on_plane",
                "text": w.tr("Hide Region On Plane"),
                "slot": w.hideBrain3DRegionOnPlane,
                "tip": w.tr(
                    "Hide the selected Brain 3D region on the active coronal plane"
                ),
            },
            {
                "name": "brain_3d_restore_region_on_plane",
                "text": w.tr("Restore Region On Plane"),
                "slot": w.restoreBrain3DRegionOnPlane,
                "tip": w.tr(
                    "Restore the selected Brain 3D region on the active coronal plane"
                ),
            },
            {
                "name": "apply_coronal_edits_to_brain_3d",
                "text": w.tr("Apply Current Coronal Edits to Brain 3D"),
                "slot": w.applyCurrentCoronalEditsToBrain3DModel,
                "tip": w.tr(
                    "Push current coronal polygon edits back into the canonical Brain 3D model"
                ),
            },
            {
                "name": "open_brain_3d_preview",
                "text": w.tr("Open Brain 3D Preview"),
                "slot": w.openBrain3DMeshPreview,
                "tip": w.tr(
                    "Export canonical Brain 3D mesh and open it in the Three.js viewer"
                ),
            },
            {
                "name": "optical_flow_settings",
                "text": w.tr("Optical Flow Settings..."),
                "slot": w.configure_optical_flow_settings,
                "tip": w.tr("Configure optical flow backend, overlays, and outputs"),
            },
            settings_profile_specs["optical_flow"]["apply"],
            settings_profile_specs["optical_flow"]["save"],
            {
                "name": "depth_settings",
                "text": w.tr("Depth Settings..."),
                "slot": w.configure_video_depth_settings,
                "tip": w.tr("Configure Video-Depth-Anything defaults"),
            },
            settings_profile_specs["video_depth_anything"]["apply"],
            settings_profile_specs["video_depth_anything"]["save"],
            {
                "name": "sam3d_settings",
                "text": w.tr("SAM 3D Settings..."),
                "slot": w.configure_sam3d_settings,
                "tip": w.tr("Configure SAM 3D repository, checkpoints, and Python env"),
            },
            settings_profile_specs["sam3d"]["apply"],
            settings_profile_specs["sam3d"]["save"],
            {
                "name": "colab",
                "text": w.tr("Google &Colab…"),
                "slot": w.train_on_colab,
                "tip": w.tr(
                    "Authenticate with Google Colab and run GPU training or inference remotely"
                ),
                "icon_path": here / "icons/colab.png",
            },
            {
                "name": "sim2real_studio",
                "text": w.tr("Sim-to-Real &Studio (3D Sim → Colab)…"),
                "slot": w.open_sim2real_studio,
                "tip": w.tr(
                    "Match example videos to Mouse/Fly 3D simulations, generate synthetic datasets, iterate on Colab, and write reports"
                ),
                "icon_path": here / "icons/colab.png",
            },
            {
                "name": "add_stamps_action",
                "text": w.tr("Add Real-Time Stamps…"),
                "slot": w._add_real_time_stamps,
                "tip": w.tr("Populate CSVs with true frame timestamps"),
                "icon_name": "timestamp",
            },
        ]

        for spec in simple_specs:
            action = self._create_action_from_spec(spec)
            name = spec["name"]
            registry[name] = action
            if hasattr(w, "actions") and not hasattr(w.actions, name):
                try:
                    setattr(w.actions, name, action)
                except Exception:
                    pass

        w.shortcuts = w._config["shortcuts"]

        w.aiRectangle = AiRectangleWidget()
        w.aiRectangle.runRequested.connect(w._grounding_sam_interactive)
        w.aiRectangle.stopRequested.connect(w._cancel_grounding_sam)

        def _active_recording_view():
            stack = getattr(w, "_viewer_stack", None) or getattr(
                w, "viewer_stack", None
            )
            if stack is not None and hasattr(stack, "currentWidget"):
                current = stack.currentWidget()
                if current is not None:
                    # Prefer raw canvas widget when a scroll area wrapping canvas is active.
                    for scroll_attr in ("_main_scroll_area", "scrollArea"):
                        scroll = getattr(w, scroll_attr, None)
                        if scroll is not None and current is scroll:
                            return getattr(w, "canvas", current)
                    return current
            return getattr(w, "canvas", None)

        def _recording_source_fps():
            loader = getattr(w, "video_loader", None)
            return getattr(loader, "fps", None) if loader is not None else None

        def _recording_default_dir():
            for attr in ("video_file", "imagePath", "filename"):
                raw = getattr(w, attr, None)
                if raw:
                    parent = Path(str(raw)).parent
                    if parent.is_dir():
                        return str(parent)
            last_dir = getattr(w, "lastOpenDir", None)
            if last_dir and Path(str(last_dir)).is_dir():
                return str(last_dir)
            return None

        def _recording_source_stem():
            for attr in ("video_file", "imagePath", "filename"):
                raw = getattr(w, attr, None)
                if raw:
                    return Path(str(raw)).stem
            return "canvas"

        def _show_recording_status(msg: str) -> None:
            bar = w.statusBar() if hasattr(w, "statusBar") else None
            if bar is not None:
                bar.showMessage(msg, 4000)

        w.recording_widget = RecordingWidget(
            lambda: w.canvas,
            parent=w,
            active_view_getter=_active_recording_view,
            window_getter=lambda: w,
            source_fps_getter=_recording_source_fps,
            default_dir_getter=_recording_default_dir,
            source_stem_getter=_recording_source_stem,
            settings_getter=lambda: getattr(w, "settings", None),
        )
        w.recording_widget.recording_status_changed.connect(_show_recording_status)
        w.recording_menu = w.recording_widget.build_menu(w)

        w.patch_similarity_action = self._action_factory(
            w.tr("Patch Similarity"),
            w._toggle_patch_similarity_tool,
            icon="visualization",
            tip=w.tr("Click on the frame to generate a DINO patch similarity heatmap"),
        )
        w.patch_similarity_action.setCheckable(True)
        w.patch_similarity_action.setIcon(
            QtGui.QIcon(str(here / "icons/visualization.png"))
        )

        w.patch_similarity_settings_action = self._action_factory(
            w.tr("Patch Similarity Settings…"),
            w._open_patch_similarity_settings,
            tip=w.tr("Choose model and overlay opacity for patch similarity"),
        )
        w.apply_patch_similarity_profile_action = self._create_action_from_spec(
            settings_profile_specs["patch_similarity"]["apply"]
        )
        w.save_patch_similarity_profile_action = self._create_action_from_spec(
            settings_profile_specs["patch_similarity"]["save"]
        )

        w.pca_map_action = self._action_factory(
            w.tr("PCA Feature Map"),
            w._toggle_pca_map_tool,
            icon="visualization",
            tip=w.tr(
                "Toggle a PCA-colored DINO feature map overlay for the current frame"
            ),
        )
        w.pca_map_action.setCheckable(True)
        w.pca_map_action.setIcon(QtGui.QIcon(str(here / "icons/visualization.png")))

        w.pca_map_settings_action = self._action_factory(
            w.tr("PCA Feature Map Settings…"),
            w._open_pca_map_settings,
            tip=w.tr("Choose model and overlay opacity for the PCA map"),
        )
        w.apply_pca_map_profile_action = self._create_action_from_spec(
            settings_profile_specs["pca_map"]["apply"]
        )
        w.save_pca_map_profile_action = self._create_action_from_spec(
            settings_profile_specs["pca_map"]["save"]
        )

        w.realtime_control_action = self._action_factory(
            w.tr("Realtime Control…"),
            w._show_realtime_control_dialog,
            icon="fast_forward",
            tip=w.tr("Configure and launch realtime inference"),
        )
        w.realtime_control_action.setIcon(
            QtGui.QIcon(str(here / "icons/fast_forward.png"))
        )

        # Keep a registry entry for backwards compatibility.
        try:
            registry["create_ai_polygon_mode"] = w.actions.createAiPolygonMode
        except Exception:
            pass

        # 3D Viewer action
        w.open_3d_viewer_action = self._action_factory(
            w.tr("3D Viewer…"),
            w.open_3d_viewer,
            tip=w.tr("Open Three.js 3D model/simulation viewer"),
        )
        w.close_3d_viewer_action = self._action_factory(
            w.tr("Close 3D View"),
            self._close_3d_viewer,
            tip=w.tr("Close the Three.js 3D view and return to canvas"),
        )
        w.close_pdf_action = self._action_factory(
            w.tr("Close PDF View"),
            self._close_pdf_view,
            tip=w.tr("Close the PDF view and return to canvas"),
        )
        w.toggle_pdf_view_action = self._action_factory(
            w.tr("PDF View"),
            self._toggle_pdf_view,
            tip=w.tr("Show or hide the current PDF view"),
            checkable=True,
            enabled=True,
            checked=False,
        )
        w.toggle_web_view_action = self._action_factory(
            w.tr("Web View"),
            self._toggle_web_view,
            tip=w.tr("Show or hide the current web view"),
            checkable=True,
            enabled=True,
            checked=False,
        )
        w.toggle_threejs_view_action = self._action_factory(
            w.tr("3D View"),
            self._toggle_threejs_view,
            tip=w.tr("Show or hide the current 3D view"),
            checkable=True,
            enabled=True,
            checked=False,
        )
        w.threejs_example_helix_action = self._action_factory(
            w.tr("Helix Point Cloud"),
            lambda: w.open_threejs_example("helix_points_csv"),
            tip=w.tr("Open a generated helix point cloud example in Three.js"),
        )
        w.threejs_example_wave_action = self._action_factory(
            w.tr("Wave Surface Mesh"),
            lambda: w.open_threejs_example("wave_surface_obj"),
            tip=w.tr("Open a generated wave mesh example in Three.js"),
        )
        w.threejs_example_sphere_action = self._action_factory(
            w.tr("Sphere Point Cloud"),
            lambda: w.open_threejs_example("sphere_points_ply"),
            tip=w.tr("Open a generated sphere point cloud example in Three.js"),
        )
        w.threejs_example_torus_stl_action = self._action_factory(
            w.tr("Torus Knot Mesh (STL)"),
            lambda: w.open_threejs_example("torus_knot_stl"),
            tip=w.tr("Open a generated binary STL torus knot example in Three.js"),
        )
        w.threejs_example_flybody_action = self._action_factory(
            w.tr("FlyBody 3D Example"),
            lambda: w.open_threejs_example("flybody_simulation_json"),
            tip=w.tr(
                "Open the FlyBody 3D model example in Three.js with in-viewer live controls"
            ),
        )
        w.open_simulation_3d_viewer_action = self._action_factory(
            w.tr("Open Simulation Output…"),
            w.open_simulation_3d_viewer,
            tip=w.tr("Open FlyBody or simulation NDJSON in the 3D viewer"),
        )
        w.run_simulation_3d_viewer_action = self._action_factory(
            w.tr("Run Simulation to 3D Viewer…"),
            w.run_simulation_3d_viewer,
            tip=w.tr(
                "Run FlyBody or identity simulation from pose input and open the result in 3D"
            ),
        )
        w.install_flybody_action = self._action_factory(
            w.tr("Install FlyBody…"),
            w.install_flybody_optional,
            tip=w.tr("Clone and install optional FlyBody support with uv"),
        )
        w.flybody_status_action = self._action_factory(
            w.tr("FlyBody Status…"),
            w.show_flybody_status_dialog,
            tip=w.tr("Inspect optional FlyBody repo and runtime readiness"),
        )
        w.threejs_example_rat_ncap_action = self._action_factory(
            w.tr("Rat NCAP 3D Simulation"),
            lambda: w.open_threejs_example("rat_ncap_html"),
            tip=w.tr(
                "Open the interactive 3D Long-Evans Rat v2 & spinal NCAP circuit simulation with gait transitions, muscle interfaces, and in-silico ablations"
            ),
        )
        w.threejs_example_rat_ncap_payload_action = self._action_factory(
            w.tr("Rat NCAP Simulation Example"),
            lambda: w.open_threejs_example("rat_ncap_simulation_json"),
            tip=w.tr(
                "Open a 3D Rat NCAP gait-transition rollout in the Three.js viewer"
            ),
        )
        w.rat_ncap_status_action = self._action_factory(
            w.tr("Rat NCAP Status…"),
            w.show_rat_ncap_status_dialog,
            tip=w.tr(
                "Inspect built-in Rat NCAP controller and optional MuJoCo / rat-ncap checkout readiness"
            ),
        )
        w.threejs_example_brain_viewer_action = self._action_factory(
            w.tr("Brain 3D Viewer (Web)"),
            lambda: w.open_threejs_example("brain_viewer_html"),
            tip=w.tr("Open the standalone Brain 3D point cloud viewer in a browser"),
        )
        w.threejs_example_two_mice_action = self._action_factory(
            w.tr("Two Mice"),
            lambda: w.open_threejs_example("two_mice_html"),
            tip=w.tr("Open an animated importmap-based Three.js point cloud"),
        )
        w.threejs_example_fly_brain_mouse_action = self._action_factory(
            w.tr("Fly-Brain Mouse"),
            lambda: w.open_threejs_example("fly_brain_mouse_html"),
            tip=w.tr(
                "Control the 3D mouse simulation with a live spiking Drosophila connectome, dopamine plasticity, and optogenetics"
            ),
        )
        w.threejs_example_swarm_visualizer_action = self._action_factory(
            w.tr("3D Swarm Visualizer"),
            lambda: w.open_threejs_example("swarm_visualizer_html"),
            tip=w.tr("Open the interactive 3D Swarm Command Center visualization"),
        )
        w.threejs_examples_menu = QtWidgets.QMenu(w.tr("3D Examples"), w)
        w.threejs_examples_menu.addAction(w.threejs_example_helix_action)
        w.threejs_examples_menu.addAction(w.threejs_example_wave_action)
        w.threejs_examples_menu.addAction(w.threejs_example_sphere_action)
        w.threejs_examples_menu.addAction(w.threejs_example_torus_stl_action)
        w.threejs_examples_menu.addAction(w.threejs_example_flybody_action)
        w.threejs_examples_menu.addAction(w.threejs_example_rat_ncap_payload_action)
        w.threejs_examples_menu.addSeparator()
        w.threejs_examples_menu.addAction(w.open_simulation_3d_viewer_action)
        w.threejs_examples_menu.addAction(w.run_simulation_3d_viewer_action)
        w.threejs_examples_menu.addAction(w.flybody_status_action)
        w.threejs_examples_menu.addAction(w.install_flybody_action)
        w.threejs_examples_menu.addAction(w.rat_ncap_status_action)
        w.threejs_examples_menu.addSeparator()
        w.threejs_examples_menu.addAction(w.threejs_example_brain_viewer_action)
        w.threejs_examples_menu.addAction(w.threejs_example_two_mice_action)
        w.threejs_examples_menu.addAction(w.threejs_example_fly_brain_mouse_action)
        w.threejs_examples_menu.addAction(w.threejs_example_rat_ncap_action)
        w.threejs_examples_menu.addAction(w.threejs_example_swarm_visualizer_action)

        # ------------------------------------------------------------------
        # Pose/keypoint annotation helpers (visible vs occluded)
        # ------------------------------------------------------------------
        w.toggle_keypoint_visibility_action = self._action_factory(
            w.tr("Toggle Keypoint Visibility"),
            w.toggle_selected_keypoint_visibility,
            shortcut="Ctrl+Alt+I",
            tip=w.tr("Toggle selected keypoint(s) between visible and occluded"),
        )
        w.mark_keypoint_visible_action = self._action_factory(
            w.tr("Mark Keypoint Visible"),
            lambda: w.set_selected_keypoint_visibility(True),
            shortcut="Ctrl+Alt+V",
            tip=w.tr("Mark selected keypoint(s) as visible (v=2)"),
        )
        w.mark_keypoint_occluded_action = self._action_factory(
            w.tr("Mark Keypoint Occluded"),
            lambda: w.set_selected_keypoint_visibility(False),
            shortcut="Ctrl+Alt+O",
            tip=w.tr("Mark selected keypoint(s) as occluded (v=1)"),
        )
        w.toggle_negative_frame_action = self._action_factory(
            w.tr("Toggle Negative (Background) Frame"),
            w.toggleNegativeFrame,
            shortcut="Ctrl+Shift+B",
            tip=w.tr(
                "Mark or unmark the current frame as an explicit negative (empty background) training frame"
            ),
        )
        w.merge_pose_instances_action = self._action_factory(
            w.tr("Merge Pose Instances…"),
            w.mergePoseInstances,
            tip=w.tr(
                "Merge two partial pose instances on the current frame into one complete instance"
            ),
        )

        # View pose display helpers (occluded toggle, transient focus mode, live trails)
        def _toggle_show_occluded(checked: bool) -> None:
            canvas_obj = getattr(w, "canvas", None)
            if canvas_obj is not None and hasattr(
                canvas_obj, "setShowOccludedKeypoints"
            ):
                canvas_obj.setShowOccludedKeypoints(bool(checked))

        w.toggle_show_occluded_keypoints_action = self._action_factory(
            w.tr("Show &Occluded Keypoints"),
            _toggle_show_occluded,
            shortcut="Shift+V",
            tip=w.tr("Show or hide occluded pose keypoints on the canvas"),
            checkable=True,
            checked=True,
        )

        def _toggle_live_pose_trails(checked: bool) -> None:
            canvas_obj = getattr(w, "canvas", None)
            if canvas_obj is not None and hasattr(canvas_obj, "setShowPoseTrails"):
                canvas_obj.setShowPoseTrails(bool(checked))

        w.toggle_pose_trails_action = self._action_factory(
            w.tr("Show Live Pose &Trails"),
            _toggle_live_pose_trails,
            tip=w.tr("Show fading recent pose motion trails on the canvas"),
            checkable=True,
            checked=False,
        )

        w.instance_focus_menu = QtWidgets.QMenu(w.tr("Instance &Focus Mode"), w)
        w.instance_focus_group = QtWidgets.QActionGroup(w)
        w.instance_focus_group.setExclusive(True)
        w.instance_focus_actions = {}
        for mode_key, mode_label, mode_tip in (
            (
                "manual",
                "Manual Visibility (Default)",
                "Respect individual shape visibility checkboxes",
            ),
            (
                "selected_only",
                "Only Selected Pose Instance",
                "Temporarily isolate only the currently selected pose instance on the canvas",
            ),
            (
                "all_visible_selected_occluded",
                "All Visible + Selected Occluded",
                "Show visible keypoints for all instances, and occluded keypoints only for the selected instance",
            ),
        ):
            act = self._action_factory(
                w.tr(mode_label),
                lambda _checked=False, mk=mode_key: (
                    w.canvas.setInstanceFocusMode(mk)
                    if getattr(w, "canvas", None) is not None
                    and hasattr(w.canvas, "setInstanceFocusMode")
                    else None
                ),
                tip=w.tr(mode_tip),
                checkable=True,
                checked=(mode_key == "manual"),
            )
            w.instance_focus_group.addAction(act)
            w.instance_focus_menu.addAction(act)
            w.instance_focus_actions[mode_key] = act

        try:
            w.actions.editMenu = tuple(getattr(w.actions, "editMenu", ())) + (
                None,
                w.toggle_keypoint_visibility_action,
                w.mark_keypoint_visible_action,
                w.mark_keypoint_occluded_action,
                None,
                w.merge_pose_instances_action,
                w.toggle_negative_frame_action,
            )
        except Exception:
            pass
        try:
            edit_menu = getattr(w.menus, "edit", None)
            if self._is_menu_alive(edit_menu):
                edit_menu.addSeparator()
                edit_menu.addAction(w.merge_pose_instances_action)
                edit_menu.addAction(w.toggle_negative_frame_action)
        except Exception:
            pass

        try:
            w.actions.menu = tuple(getattr(w.actions, "menu", ())) + (
                None,
                w.toggle_keypoint_visibility_action,
                w.mark_keypoint_visible_action,
                w.mark_keypoint_occluded_action,
            )
        except Exception:
            pass

        try:
            label_list_menu = getattr(w.menus, "labelList", None)
            if label_list_menu is not None:
                label_list_menu.addSeparator()
                label_list_menu.addAction(w.toggle_keypoint_visibility_action)
                label_list_menu.addAction(w.mark_keypoint_visible_action)
                label_list_menu.addAction(w.mark_keypoint_occluded_action)
        except Exception:
            pass

        # Toolbar toggle
        w.toggle_toolbar_action = w.tools.toggleViewAction()
        w.toggle_toolbar_action.setText(w.tr("Show &Toolbar"))
        registry["toggle_toolbar"] = w.toggle_toolbar_action

    def _create_action_from_spec(self, spec: dict) -> QtWidgets.QAction:
        action = self._action_factory(
            spec["text"],
            spec["slot"],
            spec.get("shortcut"),
            spec.get("icon_name"),
            spec.get("tip"),
            checkable=spec.get("checkable", False),
            enabled=spec.get("enabled", True),
            checked=spec.get("checked", False),
        )
        icon_path = spec.get("icon_path")
        if icon_path:
            action.setIcon(QtGui.QIcon(str(icon_path)))
        action.setIconText(self._format_tool_button_text(action.text()))
        return action

    @staticmethod
    def _format_tool_button_text(text: str) -> str:
        return format_tool_button_text(text)

    def _settings_profile_action_specs(self) -> dict[str, dict[str, dict]]:
        workflows = {
            "advanced_parameters": {
                "panel": "Advanced Parameters",
                "apply_name": "apply_advanced_profile",
                "save_name": "save_advanced_profile",
            },
            "optical_flow": {
                "panel": "Optical Flow",
                "apply_name": "apply_optical_flow_profile",
                "save_name": "save_optical_flow_profile",
            },
            "video_depth_anything": {
                "panel": "Depth",
                "apply_name": "apply_depth_profile",
                "save_name": "save_depth_profile",
            },
            "sam3d": {
                "panel": "SAM 3D",
                "apply_name": "apply_sam3d_profile",
                "save_name": "save_sam3d_profile",
            },
            "patch_similarity": {
                "panel": "Patch Similarity",
                "apply_name": "apply_patch_similarity_profile",
                "save_name": "save_patch_similarity_profile",
            },
            "pca_map": {
                "panel": "PCA Feature Map",
                "apply_name": "apply_pca_map_profile",
                "save_name": "save_pca_map_profile",
            },
        }
        specs: dict[str, dict[str, dict]] = {}
        for workflow, meta in workflows.items():
            panel = str(meta["panel"])
            specs[workflow] = {
                "apply": {
                    "name": meta["apply_name"],
                    "text": self._window.tr(f"Apply {panel} Profile"),
                    "slot": lambda _checked=False,
                    wf=workflow,
                    pl=panel: self._apply_settings_profile(wf, pl),
                    "tip": self._window.tr(
                        f"Apply a saved settings profile to {panel.lower()}"
                    ),
                },
                "save": {
                    "name": meta["save_name"],
                    "text": self._window.tr(f"Save {panel} as Profile"),
                    "slot": lambda _checked=False,
                    wf=workflow,
                    pl=panel: self._save_settings_profile(wf, pl),
                    "tip": self._window.tr(
                        f"Save current {panel.lower()} settings as a reusable profile"
                    ),
                },
            }
        return specs

    def _populate_tools_and_menus(self) -> None:
        w = self._window
        actions = self._actions

        tool_actions = [
            actions["frames"],
            actions["open_video"],
            actions["step_size"],
            w.actions.open,
            w.actions.openDir,
            w.actions.openPrevImg,
            w.actions.openNextImg,
            w.actions.save,
            w.actions.deleteFile,
            w.actions.createMode,
            w.actions.editMode,
            w.actions.duplicateShapes,
            w.actions.deleteShapes,
            w.actions.undo,
            w.actions.brightnessContrast,
            w.actions.fitWindow,
            w.actions.zoomOut,
            w.actions.zoomIn,
            actions["ai_model_widget"],
            w.aiRectangle.aiRectangleAction,
            actions["tracks"],
            actions["glitter2"],
            actions["coco"],
            actions["models"],
            w.createPolygonSAMMode,
            None,
            actions["colab"],
            actions["video_depth_anything"],
            actions["sam3d_reconstruct"],
            actions["visualization"],
            actions["open_florence2"],
            actions["open_image_editing"],
            w.patch_similarity_action,
            w.pca_map_action,
            w.recording_widget.record_action,
        ]
        w.actions.tool = tuple(tool_actions)

        w.tools.clear()
        w.tools.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        w.tools.setIconSize(QtCore.QSize(32, 32))
        # Use AnnolidToolButton widgets to guarantee multi-line labels (macOS styles
        # often force toolbar labels to single-line otherwise).
        for item in w.actions.tool:
            if item is None:
                w.tools.addSeparator()
                continue

            # QWidgetAction: embeds its own widget (combo boxes, prompt panel, etc).
            if isinstance(item, QtWidgets.QWidgetAction):
                w.tools.addAction(item)
                continue

            # QMenu objects (rare in the main toolbar).
            if hasattr(item, "menuAction") and not isinstance(item, QtWidgets.QAction):
                w.tools.addAction(item.menuAction())
                continue

            if isinstance(item, QtWidgets.QAction):
                formatted = self._format_tool_button_text(item.text())
                try:
                    item.setIconText(formatted)
                except Exception:
                    pass
                widget_action = w.tools.add_stacked_action(
                    item,
                    formatted,
                    width=58,
                    min_height=68,
                    icon_size=QtCore.QSize(32, 32),
                )
                if item is w.recording_widget.record_action:
                    btn = w.tools.widgetForAction(widget_action)
                    if btn is not None:
                        w.recording_widget.attach_toolbar_button(btn, w.recording_menu)
                continue

            # Fallback: keep existing behavior.
            w.tools.addAction(item)

        # ============================================================
        # FILE MENU - Open, Save, Export operations only
        # ============================================================
        overlay_menu = self._build_submenu(
            "&Overlays",
            (
                actions["import_svg_overlay"],
                actions["import_label_image_overlay"],
                actions["import_raster_image_layers"],
                actions["import_label_image_mapping"],
                actions["toggle_vector_overlays_visible"],
                actions["toggle_label_image_overlay_visible"],
                actions["toggle_optical_flow_overlay_visible"],
                actions["toggle_depth_overlay_visible"],
                actions["set_label_image_overlay_opacity"],
                actions["clear_label_image_overlay"],
                actions["export_vector_overlay"],
            ),
        )
        large_tiff_menu = self._build_submenu(
            "Large &TIFF",
            (
                actions["optimize_large_tiff"],
                actions["show_large_tiff_cache_info"],
                actions["configure_large_tiff_cache_limits"],
                actions["open_large_tiff_cache_folder"],
                actions["clear_current_large_tiff_cache"],
                actions["clear_all_large_tiff_caches"],
            ),
        )
        w.menus.recent = QtWidgets.QMenu(w.tr("Open &Recent"), w)
        w.menus.recent.aboutToShow.connect(self._populate_recent_menu)
        file_sections = [
            (
                actions["new_project_wizard"],
                actions["open_project"],
                actions["project_hub"],
                actions["audit_annotations"],
                w.menus.recent,
            ),
            (
                w.actions.open,
                w.actions.openDir,
                w.actions.close,
                actions["open_video"],
                actions["open_youtube_video"],
                actions["open_3d"],
                actions["open_caption"],
            ),
            (overlay_menu, large_tiff_menu),
            (
                w.actions.save,
                w.actions.saveAs,
                w.actions.saveAuto,
            ),
            (actions["open_audio"],),
            (
                actions["save_labels"],
                actions["export_dataset_wizard"],
                actions["export_project"],
            ),
        ]
        self._add_menu_sections(w.menus.file, file_sections)

        # ============================================================
        # VIDEO TOOLS MENU - Video processing and manipulation
        # ============================================================
        video_sections = [
            (
                actions["prev_labeled_frame"],
                actions["next_labeled_frame"],
                actions["delete_predictions_outside_range"],
            ),
            (
                w.open_segment_editor_action,
                actions["frames"],
                actions["downsample_video"],
                actions["zones"],
                actions["boris_sync_dock"],
            ),
            (
                actions["run_optical_flow"],
                actions["identity_governor"],
                actions["video_depth_anything"],
                actions["add_stamps_action"],
            ),
        ]
        self._add_menu_sections(w.menus.video_tools, video_sections)

        # ============================================================
        # AI & MODELS MENU - Machine learning hub
        # ============================================================
        ai_sections = [
            # Streamlined wizards first
            (
                actions["model_zoo"],
                actions["training_wizard"],
                actions["training_dashboard"],
                actions["inference_wizard"],
                actions["fastpose_studio"],
                actions["voice_studio"],
                actions["ocr_studio"],
                actions["polygon_classifier_workbench"],
            ),
            # Legacy training dialog
            (
                actions["models"],
                actions["colab"],
                actions["sim2real_studio"],
            ),
            # AI-assisted annotation tools
            (
                actions["open_ai_chat"],
                actions["draft_research_paper"],
                w.createPolygonSAMMode,
                actions["open_florence2"],
                actions["open_image_editing"],
            ),
            # Tracking and quality
            (
                actions["tracks"],
                actions["quality_control"],
                w.realtime_control_action,
            ),
            (
                actions["sam3_reset_session"],
                actions["sam3_close_session"],
                actions["sam3_remove_object"],
            ),
        ]
        self._add_menu_sections(w.menus.ai_models, ai_sections)

        # ============================================================
        # ANALYSIS MENU - Reports and visualization
        # ============================================================
        analysis_sections = [
            (
                actions["analysis_studio"],
                actions["fastpose_studio"],
                actions["pose_workbench"],
                actions["pose_label_qc"],
                actions["labeling_progress_dashboard"],
                actions["tracking_stats_dashboard"],
                actions["tracking_reports"],
                actions["identity_governor"],
                actions["behavior_time_budget"],
                actions["run_agent"],
                actions["place_preference"],
            ),
            (actions["visualization"],),
        ]
        self._add_menu_sections(w.menus.analysis, analysis_sections)

        # ============================================================
        # VIEW MENU - Display toggles and 3D visualization
        # ============================================================
        w.menus.view.aboutToShow.connect(self._update_view_menu_states)
        view_3d_menu = QtWidgets.QMenu(w.tr("3D && Reconstruction"), w)
        self._add_menu_sections(
            view_3d_menu,
            [
                (
                    w.open_3d_viewer_action,
                    w.close_3d_viewer_action,
                ),
                (w.threejs_examples_menu.menuAction(),),
                (actions["sam3d_reconstruct"],),
                (
                    actions["build_brain_3d_model"],
                    actions["open_brain_3d_session"],
                    actions["regenerate_brain_3d_coronal"],
                    actions["apply_coronal_edits_to_brain_3d"],
                    actions["open_brain_3d_preview"],
                ),
            ],
        )
        view_sections = [
            (self._docks_menu.menuAction(),),
            (
                w.actions.fitSelection,
                w.actions.showAllPolygons,
                w.actions.hideAllPolygons,
                w.actions.toggleAllPolygons,
                w.actions.toggleShowLabelNames,
                w.actions.toggleShowBehaviorOverlay,
                w.actions.toggleAllowPointsOutsideImage,
            ),
            (
                w.actions.displayZonesAllFrames,
                w.actions.keepPrevMode,
            ),
            (
                w.toggle_web_view_action,
                actions["toggle_pose_edges"],
                actions["toggle_pose_bbox_display"],
                w.toggle_show_occluded_keypoints_action,
                w.instance_focus_menu.menuAction(),
                w.toggle_pose_trails_action,
                actions["toggle_agent_mode"],
                actions["toggle_toolbar"],
                w.patch_similarity_action,
                w.pca_map_action,
            ),
            (view_3d_menu.menuAction(),),
            (w.recording_menu.menuAction(),),
            (actions["glitter2"],),
        ]
        self._add_menu_sections(w.menus.view, view_sections)

        # ============================================================
        # CONVERT MENU - Format conversion utilities
        # ============================================================
        convert_sections = [
            (
                actions["convert_labelme2yolo_format"],
                actions["coco"],
                actions["coco_to_labelme"],
            ),
            (actions["batch_rename_labels"],),
            (
                actions["convert_deeplabcut"],
                actions["convert_sleap"],
            ),
            (
                actions["convert_csv"],
                actions["extract_shape_keypoints"],
            ),
            (
                actions["import_boris"],
                actions["export_boris"],
            ),
        ]
        self._add_menu_sections(w.menus.convert, convert_sections)

        # ============================================================
        # SETTINGS MENU - Configuration dialogs
        # ============================================================
        apply_profiles_menu = QtWidgets.QMenu(w.tr("Apply Profiles"), w)
        apply_profiles_menu.addAction(actions["apply_advanced_profile"])
        apply_profiles_menu.addAction(actions["apply_optical_flow_profile"])
        apply_profiles_menu.addAction(actions["apply_depth_profile"])
        apply_profiles_menu.addAction(actions["apply_sam3d_profile"])
        apply_profiles_menu.addAction(w.apply_patch_similarity_profile_action)
        apply_profiles_menu.addAction(w.apply_pca_map_profile_action)

        save_profiles_menu = QtWidgets.QMenu(w.tr("Save Profiles"), w)
        save_profiles_menu.addAction(actions["save_advanced_profile"])
        save_profiles_menu.addAction(actions["save_optical_flow_profile"])
        save_profiles_menu.addAction(actions["save_depth_profile"])
        save_profiles_menu.addAction(actions["save_sam3d_profile"])
        save_profiles_menu.addAction(w.save_patch_similarity_profile_action)
        save_profiles_menu.addAction(w.save_pca_map_profile_action)

        settings_sections = [
            (
                actions["advance_params"],
                actions["voice_studio"],
                actions["open_runtime_manager"],
                actions["project_schema"],
                actions["pose_schema"],
                actions["open_agent_workspace_onboarding"],
                actions["open_agent_capabilities"],
                actions["open_memory_manager"],
            ),
            (actions["toggle_pose_bbox_save"],),
            (
                actions["optical_flow_settings"],
                actions["depth_settings"],
                actions["sam3d_settings"],
                w.recording_widget.settings_action,
            ),
            (
                w.patch_similarity_settings_action,
                w.pca_map_settings_action,
            ),
            (
                apply_profiles_menu.menuAction(),
                save_profiles_menu.menuAction(),
            ),
        ]

        # Themes submenu: allow switching between UI themes (stored in QSettings)
        try:
            # Default to empty (no theme) so users must opt-in to custom themes
            theme_setting = str(w.settings.value("ui/theme", "") or "")
            themes_menu = QtWidgets.QMenu(w.tr("&Themes"), w)
            theme_group = QtWidgets.QActionGroup(w)
            theme_group.setExclusive(True)

            # If empty, the user has not selected a custom theme (use system)
            system_checked = theme_setting == ""

            light_checked = theme_setting == "light"

            def _set_light(checked=False, _w=w):
                _w.settings.setValue("ui/theme", "light")
                try:
                    app = QtWidgets.QApplication.instance()
                    apply_light_theme(app)
                    refresh_app_styles(app)
                except Exception:
                    pass

            dark_checked = theme_setting == "dark"

            def _set_dark(checked=False, _w=w):
                _w.settings.setValue("ui/theme", "dark")
                try:
                    app = QtWidgets.QApplication.instance()
                    apply_dark_theme(app)
                    refresh_app_styles(app)
                except Exception:
                    pass

            modern_checked = theme_setting == "modern"

            def _set_modern(checked=False, _w=w):
                _w.settings.setValue("ui/theme", "modern")
                try:
                    app = QtWidgets.QApplication.instance()
                    apply_modern_theme(app)
                    refresh_app_styles(app)
                except Exception:
                    pass

            def _set_system(checked=False, _w=w):
                # Clear the theme setting so the app uses the system/default style
                _w.settings.setValue("ui/theme", "")
                try:
                    app = QtWidgets.QApplication.instance()
                    # Remove any custom stylesheet; keep the platform style
                    app.setStyleSheet("")
                    refresh_app_styles(app)
                except Exception:
                    pass

            light_action = self._action_factory(
                w.tr("Light"),
                _set_light,
                None,
                None,
                w.tr("Use a light (OS-like) theme for the application"),
                checkable=True,
                checked=light_checked,
            )
            dark_action = self._action_factory(
                w.tr("Dark"),
                _set_dark,
                None,
                None,
                w.tr("Use a dark (OS-like) theme for the application"),
                checkable=True,
                checked=dark_checked,
            )
            modern_action = self._action_factory(
                w.tr("Modern"),
                _set_modern,
                None,
                None,
                w.tr("Use the modern accent theme for the application"),
                checkable=True,
                checked=modern_checked,
            )

            # System/default (no custom theme) should be first
            system_action = self._action_factory(
                w.tr("System"),
                _set_system,
                None,
                None,
                w.tr("Use the system/default style (no custom theme)"),
                checkable=True,
                checked=system_checked,
            )

            theme_group.addAction(system_action)
            theme_group.addAction(light_action)
            theme_group.addAction(dark_action)
            theme_group.addAction(modern_action)

            themes_menu.addAction(system_action)
            themes_menu.addAction(light_action)
            themes_menu.addAction(dark_action)
            themes_menu.addAction(modern_action)

            # Insert the themes submenu as its own section in Settings
            settings_sections.insert(0, (themes_menu.menuAction(),))
        except Exception:
            pass
        self._add_menu_sections(w.menus.settings, settings_sections)

        # ============================================================
        # HELP MENU
        # ============================================================
        if not hasattr(w.menus, "help") or getattr(w.menus, "help", None) is None:
            w.menus.help = w.menuBar().addMenu(w.tr("&Help"))
        else:
            try:
                w.menus.help.setTitle(w.tr("&Help"))
            except Exception:
                pass
        try:
            w.menus.help.clear()
        except Exception:
            pass
        self._add_menu_sections(
            w.menus.help,
            [
                (
                    actions["help_docs"],
                    actions["help_tutorials"],
                ),
                (
                    actions["open_runtime_manager"],
                    actions["help_check_updates"],
                    actions["help_update_now"],
                ),
                (actions["about_annolid"],),
            ],
        )

    @staticmethod
    def _add_menu_sections(menu: QtWidgets.QMenu, sections) -> None:
        """Add grouped actions to a menu with separators between sections."""
        if menu is None:
            return
        total = len(sections)
        for idx, section in enumerate(sections):
            utils.addActions(menu, tuple(section))
            if idx < total - 1:
                menu.addSeparator()

    def _build_submenu(self, title: str, items) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self._window.tr(title), self._window)
        utils.addActions(menu, tuple(items))
        return menu

    def _reorder_top_menus(self) -> None:
        """Keep top-level menu order consistent and professional."""
        w = self._window
        bar = w.menuBar()
        # Professional menu order: File, Edit, View, then domain menus, then Settings/Help
        desired_names = [
            "file",
            "edit",
            "view",
            "video_tools",
            "ai_models",
            "analysis",
            "convert",
            "settings",
            "help",
        ]
        top_menu_titles = {
            "file": "&File",
            "edit": "&Edit",
            "view": "&View",
            "video_tools": "&Video Tools",
            "ai_models": "&AI && Models",
            "analysis": "&Analysis",
            "convert": "&Convert",
            "settings": "&Settings",
            "help": "&Help",
        }
        menus = [
            self._ensure_named_menu(name, top_menu_titles[name])
            for name in desired_names
        ]

        # Remove existing menu actions so we can re-add in a stable order.
        # Use menuAction() directly (instead of addMenu(menu)) to avoid platform-
        # specific issues where a detached QMenu can fail to reappear.
        for action in list(bar.actions()):
            menu = action.menu()
            if menu is not None and menu in menus:
                bar.removeAction(action)

        # Re-add in the requested order.
        # PySide6 can invalidate the old QAction wrapper after removeAction(),
        # so reattach the QMenu itself instead of reusing menu.menuAction().
        for menu in menus:
            if not self._is_menu_alive(menu):
                continue
            bar.addMenu(menu)

    def _open_help_url(self, url: str) -> None:
        if not url:
            return
        try:
            ok = QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))
            if ok:
                return
        except Exception:
            pass
        try:
            webbrowser.open(url)
        except Exception:
            pass

    def _resolve_auto_update_runtime_options(self) -> tuple[str, float, bool]:
        return resolve_update_runtime_options(
            agent_config=getattr(self._window, "_agent_config", None)
        )

    def _open_update_dialog(self, *, auto_prompt_update: bool = False):
        from annolid.gui.widgets.update_dialog import AnnolidUpdateDialog

        channel, timeout_s, require_signature = (
            self._resolve_auto_update_runtime_options()
        )
        dialog = AnnolidUpdateDialog(
            self._window,
            project="annolid",
            channel=channel,
            timeout_s=timeout_s,
            require_signature=require_signature,
            auto_check=True,
            auto_prompt_update=bool(auto_prompt_update),
        )
        dialog.exec_()
        return dialog

    def _check_for_updates_from_help(self) -> None:
        self._open_update_dialog(auto_prompt_update=False)

    def _run_update_from_help(self) -> None:
        self._open_update_dialog(auto_prompt_update=True)

    def _apply_settings_profile(self, workflow: str, panel_label: str) -> None:
        try:
            from annolid.gui.widgets.settings_profile_flow import (
                apply_profile_for_workflow,
            )

            apply_profile_for_workflow(self._window, workflow, panel_label)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self._window,
                self._window.tr("Apply settings profile"),
                self._window.tr("Failed to apply profile: %s") % str(exc),
            )

    def _save_settings_profile(self, workflow: str, panel_label: str) -> None:
        try:
            from annolid.gui.widgets.settings_profile_flow import (
                save_current_profile_for_workflow,
            )

            save_current_profile_for_workflow(self._window, workflow, panel_label)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self._window,
                self._window.tr("Save settings profile"),
                self._window.tr("Failed to save profile: %s") % str(exc),
            )

    def _open_memory_manager(self) -> None:
        w = self._window
        dialog = getattr(w, "_memory_manager_dialog", None)
        if dialog is None:
            from annolid.gui.widgets.memory_manager_dialog import MemoryManagerDialog

            dialog = MemoryManagerDialog(w)
            w._memory_manager_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _open_agent_workspace_onboarding(self) -> None:
        w = self._window
        dialog = getattr(w, "_agent_workspace_onboarding_dialog", None)
        if dialog is None:
            from annolid.gui.widgets.agent_workspace_onboarding_dialog import (
                AgentWorkspaceOnboardingDialog,
            )

            dialog = AgentWorkspaceOnboardingDialog(w)
            w._agent_workspace_onboarding_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _open_agent_capabilities(self) -> None:
        w = self._window
        dialog = getattr(w, "_agent_capabilities_dialog", None)
        if dialog is None:
            from annolid.gui.widgets.agent_capabilities_dialog import (
                AgentCapabilitiesDialog,
            )

            dialog = AgentCapabilitiesDialog(w)
            w._agent_capabilities_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _close_3d_viewer(self) -> None:
        """Close the Three.js 3D view and return to canvas."""
        if (
            hasattr(self._window, "threejs_manager")
            and self._window.threejs_manager is not None
        ):
            self._window.threejs_manager.close_threejs()

    def _close_pdf_view(self) -> None:
        """Close the PDF view and return to canvas."""
        if (
            hasattr(self._window, "pdf_manager")
            and self._window.pdf_manager is not None
        ):
            self._window.pdf_manager.close_pdf()

    def _is_pdf_view_active(self) -> bool:
        """Return True when the PDF viewer is the current central view."""
        try:
            viewer_stack = getattr(self._window, "_viewer_stack", None)
            pdf_manager = getattr(self._window, "pdf_manager", None)
            if viewer_stack is None or pdf_manager is None:
                return False
            pdf_widget = pdf_manager.pdf_widget()
            if pdf_widget is None:
                return False
            return viewer_stack.currentWidget() is pdf_widget
        except Exception:
            return False

    def _update_view_menu_states(self) -> None:
        self._sync_view_toggle_actions()

    def _set_checked_safely(self, action_name: str, checked: bool) -> None:
        action = getattr(self._window, action_name, None)
        if not isinstance(action, QtWidgets.QAction):
            return
        action.blockSignals(True)
        try:
            action.setChecked(bool(checked))
        except Exception:
            return
        finally:
            action.blockSignals(False)

    def _sync_view_toggle_actions(self) -> None:
        try:
            self._set_checked_safely(
                "toggle_pdf_view_action", self._is_pdf_view_active()
            )
            self._set_checked_safely(
                "toggle_web_view_action", self._is_web_view_active()
            )
            self._set_checked_safely(
                "toggle_threejs_view_action", self._is_threejs_view_active()
            )
            canvas_obj = getattr(self._window, "canvas", None)
            if canvas_obj is not None:
                if hasattr(canvas_obj, "showOccludedKeypoints"):
                    self._set_checked_safely(
                        "toggle_show_occluded_keypoints_action",
                        bool(canvas_obj.showOccludedKeypoints()),
                    )
                if hasattr(canvas_obj, "showPoseTrails"):
                    self._set_checked_safely(
                        "toggle_pose_trails_action",
                        bool(canvas_obj.showPoseTrails()),
                    )
                focus_actions = getattr(self._window, "instance_focus_actions", None)
                if isinstance(focus_actions, dict) and hasattr(
                    canvas_obj, "instanceFocusMode"
                ):
                    cur_mode = canvas_obj.instanceFocusMode()
                    for mk, act in focus_actions.items():
                        act.blockSignals(True)
                        try:
                            act.setChecked(mk == cur_mode)
                        finally:
                            act.blockSignals(False)
            keep_prev_action = getattr(self._window.actions, "keepPrevMode", None)
            if isinstance(keep_prev_action, QtWidgets.QAction):
                keep_prev_action.blockSignals(True)
                try:
                    keep_prev_action.setChecked(
                        bool(getattr(self._window, "_config", {}).get("keep_prev"))
                    )
                finally:
                    keep_prev_action.blockSignals(False)

            zones_action = getattr(self._window.actions, "displayZonesAllFrames", None)
            if isinstance(zones_action, QtWidgets.QAction):
                zones_action.blockSignals(True)
                try:
                    zones_action.setChecked(
                        bool(
                            getattr(self._window, "_display_zones_on_all_frames", True)
                        )
                    )
                finally:
                    zones_action.blockSignals(False)
        except Exception:
            return

    def _show_annolid_bot_dock(self) -> None:
        try:
            open_bot = getattr(self._window, "open_annolid_bot_dock", None)
            if callable(open_bot):
                open_bot()
        except Exception:
            return

    def _is_web_view_active(self) -> bool:
        """Return True when the web viewer is the current central view."""
        try:
            viewer_stack = getattr(self._window, "_viewer_stack", None)
            web_manager = getattr(self._window, "web_manager", None)
            if viewer_stack is None or web_manager is None:
                return False
            web_widget = web_manager.viewer_widget()
            if web_widget is None:
                return False
            return viewer_stack.currentWidget() is web_widget
        except Exception:
            return False

    def _toggle_web_view(self, checked: bool) -> None:
        """Show/hide web view without closing the loaded web session."""
        web_manager = getattr(self._window, "web_manager", None)
        if (
            checked
            and web_manager is None
            and hasattr(self._window, "ensure_web_manager")
        ):
            try:
                web_manager = self._window.ensure_web_manager()
            except Exception:
                web_manager = None
        if web_manager is None:
            self._set_checked_safely("toggle_web_view_action", False)
            return
        web_widget = web_manager.viewer_widget()
        if checked:
            if web_widget is None:
                try:
                    web_widget = web_manager.ensure_web_viewer()
                except Exception:
                    self._set_checked_safely("toggle_web_view_action", False)
                    return
            self._window._set_active_view("web")
            self._show_annolid_bot_dock()
        elif self._is_web_view_active():
            self._window._set_active_view("canvas")
        self._sync_view_toggle_actions()

    def _is_threejs_view_active(self) -> bool:
        """Return True when the Three.js viewer is the current central view."""
        try:
            viewer_stack = getattr(self._window, "_viewer_stack", None)
            threejs_manager = getattr(self._window, "threejs_manager", None)
            if viewer_stack is None or threejs_manager is None:
                return False
            threejs_widget = threejs_manager.viewer_widget()
            if threejs_widget is None:
                return False
            return viewer_stack.currentWidget() is threejs_widget
        except Exception:
            return False

    def _toggle_threejs_view(self, checked: bool) -> None:
        """Show/hide Three.js view without closing the loaded 3D session."""
        threejs_manager = getattr(self._window, "threejs_manager", None)
        if (
            checked
            and threejs_manager is None
            and hasattr(self._window, "ensure_threejs_manager")
        ):
            try:
                threejs_manager = self._window.ensure_threejs_manager()
            except Exception:
                threejs_manager = None
        if threejs_manager is None:
            self._set_checked_safely("toggle_threejs_view_action", False)
            return
        threejs_widget = threejs_manager.viewer_widget()
        if checked:
            if threejs_widget is None:
                try:
                    open_example = getattr(self._window, "open_threejs_example", None)
                    if callable(open_example):
                        open_example("two_mice_html")
                    threejs_widget = threejs_manager.viewer_widget()
                    if threejs_widget is None:
                        threejs_widget = threejs_manager.ensure_threejs_viewer()
                except Exception:
                    self._set_checked_safely("toggle_threejs_view_action", False)
                    return
            self._window._set_active_view("threejs")
            self._show_annolid_bot_dock()
        elif self._is_threejs_view_active():
            self._window._set_active_view("canvas")
        self._sync_view_toggle_actions()

    def _toggle_pdf_view(self, checked: bool) -> None:
        """Show/hide PDF view without closing the loaded PDF session."""
        pdf_manager = getattr(self._window, "pdf_manager", None)
        if (
            checked
            and pdf_manager is None
            and hasattr(self._window, "ensure_pdf_manager")
        ):
            try:
                pdf_manager = self._window.ensure_pdf_manager()
            except Exception:
                pdf_manager = None
        if pdf_manager is None:
            return
        pdf_widget = pdf_manager.pdf_widget()
        if checked:
            if pdf_widget is None:
                # No loaded PDF yet; keep action off and guide user to open one.
                action = getattr(self._window, "toggle_pdf_view_action", None)
                if isinstance(action, QtWidgets.QAction):
                    action.blockSignals(True)
                    try:
                        action.setChecked(False)
                    finally:
                        action.blockSignals(False)
                self._window.statusBar().showMessage(
                    self._window.tr("No PDF is loaded. Open a PDF first."),
                    3000,
                )
                return
            self._window._set_active_view("pdf")
            # Restore PDF helper docks if they were hidden while keeping loaded document.
            for dock in (
                getattr(pdf_manager, "pdf_tts_dock", None),
                getattr(pdf_manager, "pdf_controls_dock", None),
                getattr(pdf_manager, "pdf_reader_dock", None),
                getattr(pdf_manager, "pdf_log_dock", None),
            ):
                try:
                    if dock is not None:
                        dock.show()
                except Exception:
                    continue
            return

        # Hide PDF view and related docks, but do not close/clear current PDF document.
        self._window._set_active_view("canvas")
        for dock in (
            getattr(pdf_manager, "pdf_tts_dock", None),
            getattr(pdf_manager, "pdf_controls_dock", None),
            getattr(pdf_manager, "pdf_reader_dock", None),
            getattr(pdf_manager, "pdf_log_dock", None),
        ):
            try:
                if dock is not None:
                    dock.hide()
            except Exception:
                continue

    def _open_3d_file(self) -> None:
        """Open a 3D model, volume, or simulation source in the Three.js viewer."""
        manager = getattr(self._window, "threejs_manager", None)
        if manager is None and hasattr(self._window, "ensure_threejs_manager"):
            try:
                manager = self._window.ensure_threejs_manager()
            except Exception:
                manager = None
        if manager is None:
            QtWidgets.QMessageBox.warning(
                self._window,
                self._window.tr("3D Viewer Not Available"),
                self._window.tr(
                    "The Three.js 3D viewer is not available in this session."
                ),
            )
            return

        pick_source = getattr(self._window, "_pick_3d_source_from_dialog", None)
        if callable(pick_source):
            source_path = pick_source()
        else:
            start_dir = getattr(self._window, "lastOpenDir", str(Path.home()))
            filters = self._window.tr(
                "3D sources (*.ply *.csv *.xyz *.stl *.STL *.obj *.OBJ *.glb *.gltf *.zarr *.tif *.tiff *.json *.jpg *.jpeg *.png *.webp *.bmp *.gif);;All files (*.*)"
            )
            source_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self._window,
                self._window.tr("Open 3D Model/Simulation Source"),
                start_dir,
                filters,
            )
        if not source_path:
            return

        path = Path(source_path)
        self._window.lastOpenDir = str(path.parent)
        if path.suffix.lower() == ".json":
            success = manager.show_simulation_in_viewer(source_path)
        else:
            success = manager.show_model_in_viewer(source_path)
        if not success:
            QtWidgets.QMessageBox.warning(
                self._window,
                self._window.tr("Load Error"),
                self._window.tr("Failed to load the 3D source: %1").replace(
                    "%1", path.name
                ),
            )

    def _populate_recent_menu(self) -> None:
        """Populate File -> Open Recent with recent projects and recent files."""
        w = self._window
        recent_menu = getattr(getattr(w, "menus", None), "recent", None)
        if recent_menu is None:
            return
        recent_menu.clear()

        recent_projects: list[dict[str, str]] = []
        getter = getattr(w, "get_recent_projects", None)
        if callable(getter):
            try:
                recent_projects = list(getter(prune_missing=True) or [])
            except Exception:
                recent_projects = []

        added_any = False
        if recent_projects:
            header = recent_menu.addAction(w.tr("Recent Projects"))
            header.setEnabled(False)
            for entry in recent_projects[:8]:
                path_str = str((entry or {}).get("path") or "").strip()
                if not path_str:
                    continue
                name = str((entry or {}).get("name") or Path(path_str).name)
                act = recent_menu.addAction(f"📁 {name}")
                act.setToolTip(path_str)
                act.triggered.connect(
                    lambda _checked=False, p=path_str: (
                        w.open_project(p) if hasattr(w, "open_project") else None
                    )
                )
                added_any = True

        raw_files = list(getattr(w, "recentFiles", []) or [])
        existing_files = [
            str(p) for p in raw_files if str(p or "").strip() and Path(str(p)).exists()
        ]
        if existing_files:
            if added_any:
                recent_menu.addSeparator()
            header = recent_menu.addAction(w.tr("Recent Files"))
            header.setEnabled(False)
            for path_str in existing_files[:10]:
                act = recent_menu.addAction(Path(path_str).name)
                act.setToolTip(path_str)
                act.triggered.connect(
                    lambda _checked=False, p=path_str: self._open_recent_file_path(p)
                )
                added_any = True

        if not added_any:
            empty_act = recent_menu.addAction(w.tr("(No recent projects or files)"))
            empty_act.setEnabled(False)
            return

        recent_menu.addSeparator()
        clear_act = recent_menu.addAction(w.tr("Clear Recent History"))
        clear_act.triggered.connect(
            lambda _checked=False: (
                w.clear_recent_history() if hasattr(w, "clear_recent_history") else None
            )
        )

    def _open_recent_file_path(self, path_str: str) -> None:
        w = self._window
        path = Path(str(path_str or "")).expanduser()
        if not path.exists():
            status = w.statusBar() if hasattr(w, "statusBar") else None
            if status is not None:
                status.showMessage(w.tr("Missing recent file: %s") % str(path), 4000)
            return
        if path.is_dir() or path.name == "project.annolid.json":
            if hasattr(w, "open_project"):
                w.open_project(path)
            return
        video_suffixes = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
        if path.suffix.lower() in video_suffixes and hasattr(w, "openVideo"):
            w.openVideo(from_video_list=True, video_path=str(path))
            return
        if hasattr(w, "loadFile"):
            w.loadFile(str(path))
