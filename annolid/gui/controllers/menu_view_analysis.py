"""View, Overlay, Analysis, Behavior, Export, Settings, and Help menu builders for MenuController."""

from __future__ import annotations

from pathlib import Path
import webbrowser

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.theme import (
    THEME_CHOICES,
    apply_theme,
    normalize_theme_name,
)
from annolid.services.agent_update import resolve_update_runtime_options
from annolid.utils.logger import logger

__all__ = ["MenuViewAnalysisMixin"]


class MenuViewAnalysisMixin:
    """Mixin providing View, Analysis, Convert, Settings, Help, and Recent menu helpers."""

    def _view_analysis_file_action_specs(
        self, settings_profile_specs: dict[str, dict[str, dict]]
    ) -> list[dict]:
        return [
            *self._media_settings_and_overlay_action_specs(settings_profile_specs),
            *self._analysis_project_and_boris_action_specs(),
            *self._conversion_help_and_export_action_specs(),
        ]

    def _media_settings_and_overlay_action_specs(
        self, settings_profile_specs: dict[str, dict[str, dict]]
    ) -> list[dict]:
        w = self._window
        here = w.here
        return [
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
                "name": "open_preferences",
                "text": w.tr("&Preferences…"),
                "slot": w.open_preferences_dialog,
                "shortcut": "Ctrl+,",
                "tip": w.tr(
                    "Open unified Preferences (appearance, session, display, tools, profiles, and backup)"
                ),
            },
            {
                "name": "ai_model_settings",
                "text": w.tr("&AI Model && Agent Settings…"),
                "slot": w.open_ai_model_settings,
                "tip": w.tr(
                    "Configure AI providers, API keys, agent timeouts, integrations, and updates"
                ),
            },
            {
                "name": "manage_settings_profiles",
                "text": w.tr("Manage Settings &Profiles…"),
                "slot": w.open_settings_profile_manager,
                "tip": w.tr(
                    "Browse, inspect, save, apply, or delete settings profiles"
                ),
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
                "tip": w.tr(
                    "Open Audio Analysis & Spectrogram workbench for the active video or an audio file"
                ),
            },
            {
                "name": "open_3d",
                "text": w.tr("Open &3D File…"),
                "slot": self._open_3d_file,
                "tip": w.tr(
                    "Choose a model, point cloud, volume, panorama, or simulation file."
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
        ]

    def _analysis_project_and_boris_action_specs(self) -> list[dict]:
        w = self._window
        return [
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
                "name": "spatial_calibration",
                "text": w.tr("Spatial &Calibration (Ruler && Homography)…"),
                "slot": w.open_spatial_calibration_dialog,
                "tip": w.tr(
                    "Calibrate physical arena scale (px/cm) or 4-corner planar perspective homography directly on a video frame"
                ),
            },
            {
                "name": "blinding_manager",
                "text": w.tr("&Blinded Scoring Manager…"),
                "slot": w.open_blinding_dialog,
                "tip": w.tr(
                    "Create zero-copy randomized blinding manifests, score videos with masked filenames, and export unblinded cohort metadata"
                ),
            },
            {
                "name": "bidirectional_verify",
                "text": w.tr("Bidirectional &VOS Verification…"),
                "slot": w.open_bidirectional_verify_dialog,
                "tip": w.tr(
                    "Compare forward and reverse tracking passes to isolate identity swaps and jump directly to disagreement spans"
                ),
            },
            {
                "name": "active_motif_explorer",
                "text": w.tr("Active Behavior && &Motif Explorer…"),
                "slot": w.open_active_motif_dialog,
                "tip": w.tr(
                    "Discover unsupervised behavioral motifs with 2D PCA scatter, NBO naming, and A-SOiD explainable active-learning triage"
                ),
            },
            {
                "name": "keypoint_moseq_studio",
                "text": w.tr("Keypoint-&MoSeq Studio…"),
                "slot": w.open_keypoint_moseq_studio,
                "tip": w.tr(
                    "Unsupervised behavioral syllable discovery from keypoint trajectories (PCA, Kappa scan, Student-t SLDS, trajectories, dendrograms, transitions & group stats)"
                ),
            },
            {
                "name": "video_timing_guard",
                "text": w.tr("Video &Timing && CFR Guard…"),
                "slot": w.open_video_timing_dialog,
                "tip": w.tr(
                    "Inspect video files for VFR or dropped frames, convert to Constant Frame Rate (CFR), or attach hardware timestamps CSVs"
                ),
            },
            {
                "name": "track_qc",
                "text": w.tr("Track &QC && Review Queue…"),
                "slot": lambda: w.open_analysis_studio(initial_tab="track_qc"),
                "tip": w.tr(
                    "Inspect tracking anomalies (ID swaps, duplicates, velocity spikes, area jumps, overlaps, gaps) and prioritize review bouts"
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
        ]

    def _conversion_help_and_export_action_specs(self) -> list[dict]:
        w = self._window
        here = w.here
        return [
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
                "name": "place_preference",
                "text": w.tr("&Zone Analysis"),
                "slot": w.place_preference_analyze,
                "tip": w.tr(
                    "Export legacy place-preference CSV or generic zone metrics from saved zones"
                ),
            },
            {
                "name": "recover_unsaved_drafts",
                "text": w.tr("Recover &Unsaved Drafts…"),
                "slot": self._open_crash_recovery_dialog,
                "tip": w.tr(
                    "Inspect, restore, or discard non-destructive shadow crash-recovery drafts"
                ),
            },
            {
                "name": "open_command_palette",
                "text": w.tr("&Command Palette…"),
                "slot": self._open_command_palette,
                "shortcut": "Ctrl+K",
                "tip": w.tr(
                    "Search and launch any Annolid menu command, studio, or tool (Ctrl+K)"
                ),
            },
            {
                "name": "export_diagnostics_bundle",
                "text": w.tr("Export &Diagnostics Bundle…"),
                "slot": self._export_diagnostics_bundle,
                "tip": w.tr(
                    "Save a secret-redacted ZIP support bundle with environment, capabilities, and recent logs"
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
                "name": "glitter2",
                "text": w.tr("&Glitter2"),
                "slot": w.glitter2,
                "shortcut": "Ctrl+Shift+G",
                "tip": w.tr("Convert to Glitter2 nix format"),
                "icon_path": here / "icons/glitter2_logo.png",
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
        ]

    def _create_threejs_and_view_actions(self) -> None:
        w = self._window

        # 3D Viewer action
        w.open_3d_viewer_action = self._action_factory(
            w.tr("View Current Source in 3D…"),
            w.open_3d_viewer,
            tip=w.tr(
                "Use the current 3D source or choose a file if none is available."
            ),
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
            w.tr("Show 3D View"),
            self._toggle_threejs_view,
            tip=w.tr("Switch between the loaded 3D view and the canvas."),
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
        w.open_simulation_studio_action = self._action_factory(
            w.tr("Simulation Studio…"),
            w.open_simulation_studio,
            tip=w.tr(
                "Open the unified Simulation Studio for MuJoCo Mouse assays, Rat NCAP, FlyBody, Three.js simulators, and pose replay"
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
            w.tr("Mouse Behavior Simulator"),
            lambda: w.open_threejs_example("two_mice_html"),
            tip=w.tr(
                "Simulate mouse behavior in configurable arenas with adjustable subjects and cameras."
            ),
        )
        w.threejs_example_mouse_mujoco_action = self._action_factory(
            w.tr("MuJoCo Mouse 3D Behavior"),
            lambda: w.open_threejs_example("mouse_mujoco_simulation_json"),
            tip=w.tr(
                "Watch a hyper-realistic Mus musculus digital twin act out a live MuJoCo behavioral assay inside the Three.js viewer"
            ),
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
        self._add_menu_sections(
            w.threejs_examples_menu,
            [
                (
                    w.threejs_example_mouse_mujoco_action,
                    w.threejs_example_fly_brain_mouse_action,
                    w.threejs_example_flybody_action,
                    w.threejs_example_rat_ncap_action,
                    w.threejs_example_rat_ncap_payload_action,
                ),
                (
                    w.threejs_example_brain_viewer_action,
                    w.threejs_example_swarm_visualizer_action,
                ),
                (
                    w.threejs_example_helix_action,
                    w.threejs_example_sphere_action,
                    w.threejs_example_wave_action,
                    w.threejs_example_torus_stl_action,
                ),
            ],
        )

    def _build_3d_menu(self) -> QtWidgets.QMenu:
        w = self._window
        actions = self._actions
        menu = QtWidgets.QMenu(w.tr("3D && Reconstruction"), w)
        simulation = QtWidgets.QMenu(w.tr("Simulation"), menu)
        self._add_menu_sections(
            simulation,
            [
                (
                    w.threejs_example_two_mice_action,
                    w.open_simulation_studio_action,
                ),
                (
                    w.open_simulation_3d_viewer_action,
                    w.run_simulation_3d_viewer_action,
                    actions["sim2real_studio"],
                ),
                (w.flybody_status_action, w.install_flybody_action),
                (w.rat_ncap_status_action,),
            ],
        )
        brain = QtWidgets.QMenu(w.tr("Brain 3D"), menu)
        self._add_menu_sections(
            brain,
            [
                (actions["build_brain_3d_model"], actions["open_brain_3d_session"]),
                (
                    actions["regenerate_brain_3d_coronal"],
                    actions["apply_coronal_edits_to_brain_3d"],
                ),
                (
                    actions["brain_3d_create_region_on_plane"],
                    actions["brain_3d_hide_region_on_plane"],
                    actions["brain_3d_restore_region_on_plane"],
                ),
                (actions["open_brain_3d_preview"],),
            ],
        )
        self._add_menu_sections(
            menu,
            [
                (
                    actions["open_3d"],
                    w.open_3d_viewer_action,
                    w.toggle_threejs_view_action,
                ),
                (w.threejs_examples_menu.menuAction(), simulation.menuAction()),
                (
                    brain.menuAction(),
                    actions["sam3d_reconstruct"],
                    actions["sam3d_settings"],
                ),
            ],
        )
        menu.aboutToShow.connect(self._sync_3d_view_action)
        return menu

    def _sync_3d_view_action(self) -> None:
        # A visibility toggle must never start the default example on an empty session.
        manager = getattr(self._window, "threejs_manager", None)
        self._window.toggle_threejs_view_action.setEnabled(
            manager is not None and manager.viewer_widget() is not None
        )
        self._set_checked_safely(
            "toggle_threejs_view_action", self._is_threejs_view_active()
        )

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

    def _populate_view_analysis_convert_settings_help_menus(self) -> None:
        w = self._window
        actions = self._actions

        # ============================================================
        # ANALYSIS MENU - Reports and visualization
        # ============================================================
        analysis_sections = [
            (
                actions["analysis_studio"],
                actions["spatial_calibration"],
                actions["video_timing_guard"],
                actions["blinding_manager"],
                actions["track_qc"],
                actions["fastpose_studio"],
                actions["vlm_keypoint_draft_studio"],
                actions["mouse_body_part_studio"],
                actions["pose_workbench"],
                actions["pose_label_qc"],
                actions["cutie_pose_id_audit"],
                actions["labeling_progress_dashboard"],
                actions["tracking_stats_dashboard"],
                actions["tracking_reports"],
                actions["identity_governor"],
                actions["bidirectional_verify"],
                actions["active_motif_explorer"],
                actions["keypoint_moseq_studio"],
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
        view_sections = [
            (actions["open_command_palette"],),
            (self._docks_menu.menuAction(), self._build_3d_menu().menuAction()),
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
                actions["open_preferences"],
                actions["ai_model_settings"],
            ),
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
                actions["manage_settings_profiles"],
                apply_profiles_menu.menuAction(),
                save_profiles_menu.menuAction(),
            ),
        ]

        # Themes submenu: allow switching between UI themes (stored in QSettings)
        try:
            theme_setting = normalize_theme_name(w.settings.value("ui/theme", ""))
            themes_menu = QtWidgets.QMenu(w.tr("&Themes"), w)
            theme_group = QtWidgets.QActionGroup(w)
            theme_group.setExclusive(True)
            theme_tips = {
                "": w.tr("Use the system/default style (no custom theme)"),
                "light": w.tr("Use a light (OS-like) theme for the application"),
                "dark": w.tr("Use a dark (OS-like) theme for the application"),
                "modern": w.tr("Use the modern accent theme for the application"),
            }
            theme_actions: dict[str, QtWidgets.QAction] = {}
            for theme_key, theme_label in THEME_CHOICES:

                def _select_theme(_checked=False, _w=w, _key=theme_key) -> None:
                    apply_fn = getattr(_w, "apply_ui_theme", None)
                    if callable(apply_fn):
                        apply_fn(_key, persist=True)
                    else:
                        _w.settings.setValue("ui/theme", _key)
                        apply_theme(
                            QtWidgets.QApplication.instance(), _key, refresh=True
                        )

                act = self._action_factory(
                    w.tr(theme_label),
                    _select_theme,
                    None,
                    None,
                    theme_tips.get(theme_key, ""),
                    checkable=True,
                    checked=(theme_setting == theme_key),
                )
                theme_group.addAction(act)
                themes_menu.addAction(act)
                theme_actions[theme_key] = act

            w._theme_actions = theme_actions
            settings_sections.insert(1, (themes_menu.menuAction(),))
        except Exception as exc:
            logger.debug("Failed building Themes submenu: %s", exc)
        self._add_menu_sections(w.menus.settings, settings_sections)

        # ============================================================
        # HELP MENU
        # ============================================================
        if not hasattr(w.menus, "help") or getattr(w.menus, "help", None) is None:
            w.menus.help = w.menuBar().addMenu(w.tr("&Help"))
        else:
            try:
                w.menus.help.setTitle(w.tr("&Help"))
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed setting Help menu title: %s", exc)
        try:
            w.menus.help.clear()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed clearing Help menu before repopulating: %s", exc)
        self._add_menu_sections(
            w.menus.help,
            [
                (
                    actions["open_command_palette"],
                    actions["help_docs"],
                    actions["help_tutorials"],
                ),
                (
                    actions["open_runtime_manager"],
                    actions["export_diagnostics_bundle"],
                    actions["help_check_updates"],
                    actions["help_update_now"],
                ),
                (actions["about_annolid"],),
            ],
        )

    def _open_crash_recovery_dialog(self) -> None:
        """Open the non-destructive Crash Recovery draft restoration dialog."""
        try:
            from annolid.gui.widgets.crash_recovery_dialog import CrashRecoveryDialog

            journal_fn = getattr(self._window, "_get_crash_recovery_journal", None)
            journal = journal_fn() if callable(journal_fn) else None
            dialog = CrashRecoveryDialog(
                owner_window=self._window,
                journal=journal,
                parent=self._parent_widget(),
            )
            dialog.exec_()
            restored = dialog.restored_paths
            if restored:
                status_fn = getattr(self._window, "statusBar", None)
                if callable(status_fn):
                    sb = status_fn()
                    if sb is not None:
                        sb.showMessage(
                            self._tr("Restored %d recovery draft(s).") % len(restored),
                            6000,
                        )
        except Exception as exc:
            logger.warning(
                "Could not open Crash Recovery dialog: %s", exc, exc_info=True
            )
            status_fn = getattr(self._window, "statusBar", None)
            if callable(status_fn):
                sb = status_fn()
                if sb is not None:
                    sb.showMessage(f"Could not open Crash Recovery dialog: {exc}", 5000)

    def _open_command_palette(self) -> None:
        """Open the keyboard-first Command Palette (Ctrl+K) for main window actions."""
        try:
            from annolid.gui.widgets.command_palette_dialog import (
                CommandPaletteDialog,
            )

            dialog = CommandPaletteDialog(
                owner_window=self._window,
                parent=self._parent_widget(),
            )
            dialog.exec_()
        except Exception as exc:
            logger.warning("Could not open Command Palette: %s", exc, exc_info=True)
            status_fn = getattr(self._window, "statusBar", None)
            if callable(status_fn):
                sb = status_fn()
                if sb is not None:
                    sb.showMessage(f"Could not open Command Palette: {exc}", 5000)

    def _export_diagnostics_bundle(self) -> None:
        """Export a secret-redacted ZIP support bundle for bug reports."""
        try:
            from datetime import datetime, timezone
            from annolid.services.diagnostics import export_diagnostics_bundle

            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            start_dir = getattr(self._window, "lastOpenDir", None) or str(Path.home())
            default_path = str(Path(start_dir) / f"annolid_diagnostics_{stamp}.zip")
            out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self._parent_widget(),
                self._tr("Export Diagnostics Support Bundle"),
                default_path,
                self._tr("ZIP Archives (*.zip)"),
            )
            if not out_path:
                return
            saved = export_diagnostics_bundle(out_path)
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Diagnostics Bundle Saved"),
                self._tr("Saved secret-redacted diagnostics support bundle to:\n%s")
                % str(saved),
            )
        except Exception as exc:
            logger.warning(
                "Failed exporting diagnostics bundle: %s", exc, exc_info=True
            )
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Diagnostics Export Failed"),
                self._tr("Failed to export diagnostics bundle: %s") % str(exc),
            )

    def _open_help_url(self, url: str) -> None:
        target = str(url or "").strip()
        if not target:
            return
        from annolid.gui.widgets.web_viewer_helpers import (
            _is_safe_external_browser_url,
        )

        if not _is_safe_external_browser_url(target, allow_local_docs=False):
            logger.warning("Blocked unsafe help URL: %s", target)
            return
        try:
            ok = QtGui.QDesktopServices.openUrl(QtCore.QUrl(target))
            if ok:
                return
        except Exception as exc:
            logger.debug("QDesktopServices.openUrl failed for %s: %s", target, exc)
        try:
            webbrowser.open(target)
        except Exception as exc:
            logger.debug("webbrowser.open fallback failed for %s: %s", target, exc)

    def _resolve_auto_update_runtime_options(self) -> tuple[str, float, bool]:
        return resolve_update_runtime_options(
            agent_config=getattr(self._window, "_agent_config", None)
        )

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _open_update_dialog(self, *, auto_prompt_update: bool = False):
        from annolid.gui.widgets.update_dialog import AnnolidUpdateDialog

        channel, timeout_s, require_signature = (
            self._resolve_auto_update_runtime_options()
        )
        dialog = AnnolidUpdateDialog(
            self._parent_widget(),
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
                self._parent_widget(),
                self._tr("Apply settings profile"),
                self._tr("Failed to apply profile: %s") % str(exc),
            )

    def _save_settings_profile(self, workflow: str, panel_label: str) -> None:
        try:
            from annolid.gui.widgets.settings_profile_flow import (
                save_current_profile_for_workflow,
            )

            save_current_profile_for_workflow(self._window, workflow, panel_label)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Save settings profile"),
                self._tr("Failed to save profile: %s") % str(exc),
            )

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
        except Exception as exc:
            logger.debug("Failed checking active PDF view state: %s", exc)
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
        except Exception as exc:
            logger.debug("Failed syncing action %s checked state: %s", action_name, exc)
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
        except Exception as exc:
            logger.debug("Failed syncing view toggle actions: %s", exc)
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
        except Exception as exc:
            logger.debug("Failed checking active web view state: %s", exc)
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
            except Exception as exc:
                logger.debug("Failed initializing web manager: %s", exc)
                web_manager = None
        if web_manager is None:
            self._set_checked_safely("toggle_web_view_action", False)
            return
        web_widget = web_manager.viewer_widget()
        if checked:
            if web_widget is None:
                try:
                    web_widget = web_manager.ensure_web_viewer()
                except Exception as exc:
                    logger.debug("Failed initializing web viewer: %s", exc)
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
        except Exception as exc:
            logger.debug("Failed checking active Three.js view state: %s", exc)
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
            except Exception as exc:
                logger.debug("Failed initializing Three.js manager: %s", exc)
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
                except Exception as exc:
                    logger.debug("Failed initializing Three.js viewer: %s", exc)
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
            except Exception as exc:
                logger.debug("Failed initializing PDF manager: %s", exc)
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
            # Keep the PDF reader full-width by default (controls open on demand via toolbar icons).
            close_popover = getattr(pdf_manager, "close_pdf_settings_popover", None)
            if callable(close_popover):
                close_popover()
            return

        # Hide PDF view, floating settings popover, and any docks without closing the loaded PDF.
        close_popover = getattr(pdf_manager, "close_pdf_settings_popover", None)
        if callable(close_popover):
            close_popover()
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
            except Exception as exc:
                logger.debug("Failed hiding PDF helper dock: %s", exc)
                continue

    def _open_3d_file(self) -> None:
        """Open a 3D model, volume, or simulation source in the Three.js viewer."""
        manager = getattr(self._window, "threejs_manager", None)
        if manager is None and hasattr(self._window, "ensure_threejs_manager"):
            try:
                manager = self._window.ensure_threejs_manager()
            except Exception as exc:
                logger.debug(
                    "Failed ensuring Three.js manager for 3D file open: %s", exc
                )
                manager = None
        if manager is None:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("3D Viewer Not Available"),
                self._tr("The Three.js 3D viewer is not available in this session."),
            )
            return

        pick_source = getattr(self._window, "_pick_3d_source_from_dialog", None)
        if callable(pick_source):
            source_path = pick_source()
        else:
            start_dir = getattr(self._window, "lastOpenDir", str(Path.home()))
            filters = self._tr(
                "3D sources (*.ply *.csv *.xyz *.stl *.STL *.obj *.OBJ *.glb *.gltf *.zarr *.tif *.tiff *.json *.jpg *.jpeg *.png *.webp *.bmp *.gif);;All files (*.*)"
            )
            source_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self._parent_widget(),
                self._tr("Open 3D Model/Simulation Source"),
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
                self._parent_widget(),
                self._tr("Load Error"),
                self._tr("Failed to load the 3D source: %1").replace("%1", path.name),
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
            except Exception as exc:
                logger.debug("Failed loading recent projects: %s", exc)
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
