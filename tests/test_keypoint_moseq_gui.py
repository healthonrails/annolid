"""Headless Qt GUI tests for Keypoint-MoSeq Studio, interactive charts, and workbench wiring."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

from qtpy import QtCore, QtWidgets  # noqa: E402

from annolid.behavior.keypoint_moseq import NoiseCalibrationResult  # noqa: E402
from annolid.gui.widgets.keypoint_moseq_dialog import (  # noqa: E402
    KeypointMoSeqStudioDialog,
)
from annolid.services.keypoint_moseq import (  # noqa: E402
    generate_keypoint_moseq_demo_dataset,
    run_keypoint_moseq_fit,
    run_keypoint_moseq_kappa_scan,
    run_keypoint_moseq_pca,
    setup_keypoint_moseq_project,
)


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_keypoint_moseq_studio_dialog_all_tabs_charts_and_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _ensure_qapp()

    demo = generate_keypoint_moseq_demo_dataset(
        tmp_path / "demo_gui", num_per_group=2, frames_per_recording=150, fps=30.0
    )
    bundle = setup_keypoint_moseq_project(
        tmp_path / "proj_gui", demo.specs, default_fps=30.0
    )
    pca = run_keypoint_moseq_pca(bundle)
    bundle.config.latent_dim = pca.recommended_latent_dim
    bundle.config.num_states = 8
    bundle.config.ar_iters = 8
    bundle.config.full_iters = 8
    kscan = run_keypoint_moseq_kappa_scan(
        bundle, pca, min_log10_kappa=1.0, max_log10_kappa=5.0, num_steps=3, scan_iters=6
    )
    bundle.config.kappa = kscan.recommended_kappa
    outcome = run_keypoint_moseq_fit(bundle, pca, model_name="gui_model")

    jumped: list[int] = []
    replayed: list[tuple[int, int]] = []
    owner = SimpleNamespace(
        fps=30.0,
        video_file=None,
        annotation_dir=str(tmp_path),
    )

    dlg = KeypointMoSeqStudioDialog(owner_window=owner)
    try:
        dlg.jumpToFrameRequested.connect(jumped.append)
        dlg.replayBoutRequested.connect(lambda a, b: replayed.append((a, b)))
        studio = dlg.studio

        assert studio.tabs.count() == 5
        studio.project_dir_edit.setText(str(tmp_path / "proj_gui"))
        studio._populate_recordings_table(demo.specs)
        assert studio.recordings_table.rowCount() == 4
        assert len(studio._collect_recording_specs()) == 4

        # Hydrate all 5 tabs through finished handlers (deterministic, no thread races)
        studio._on_worker_finished("align", bundle)
        assert studio.bodyparts_list.count() == 8
        assert len(studio._checked_bodyparts()) == 8

        studio._on_worker_finished("pca", pca)
        assert studio.latent_dim_spin.value() == pca.recommended_latent_dim

        studio._on_worker_finished("kappa_scan", kscan)
        assert studio.kappa_spin.value() == pytest.approx(kscan.recommended_kappa)

        studio._on_worker_finished("fit", outcome)
        assert studio.tabs.currentIndex() == 3
        assert studio.syllable_table.rowCount() >= 2
        assert studio.bouts_table.rowCount() >= 1
        assert studio.group_stats_table.rowCount() >= 2

        # Paint every native QPainter visualization widget to confirm zero paint errors
        dlg.show()
        for tab_idx in range(5):
            studio.tabs.setCurrentIndex(tab_idx)
            app.processEvents()
        for canvas in (
            studio.pca_canvas,
            studio.kappa_canvas,
            studio.usage_timeline_canvas,
            studio.trajectory_canvas,
            studio.grid_preview_canvas,
            studio.dendrogram_canvas,
            studio.transition_canvas,
        ):
            pix = canvas.grab()
            assert not pix.isNull()

        # Test interactive grid playback toggle and bout jump/replay signals
        assert studio.grid_preview_canvas.toggle_play() is True
        assert studio.grid_preview_canvas.toggle_play() is False

        studio._on_bout_double_clicked(0, 0)
        assert len(jumped) == 1
        assert len(replayed) == 1

        # Test inline naming + NBO auto-suggest + syllable merging
        studio._auto_name_syllables()
        first_name_item = studio.syllable_table.item(0, 1)
        assert first_name_item is not None
        first_name_item.setText("custom_groom")
        app.processEvents()
        top_syl = int(studio.syllable_table.item(0, 0).data(QtCore.Qt.UserRole))
        assert studio._results is not None
        assert studio._results.display_label(top_syl) == "custom_groom"
        # Auto-persisted syllable_info.json must reflect the inline rename
        info_path = Path(outcome.model_dir) / "syllable_info.json"
        assert info_path.is_file()
        persisted = json.loads(info_path.read_text(encoding="utf-8"))
        assert persisted["syllables"][str(top_syl)]["name"] == "custom_groom"
        assert studio.open_report_btn.isEnabled() is True

        # Test noise calibration result wiring into config builder
        cal = NoiseCalibrationResult(
            slope=-1.2,
            intercept=0.45,
            r_squared=0.96,
            suggested_conf_threshold=0.42,
            n_points=320,
        )
        studio._apply_noise_calibration_result(cal)
        ui_cfg = studio._build_config_from_ui()
        assert ui_cfg is not None
        assert ui_cfg.error_slope == pytest.approx(-1.2)
        assert ui_cfg.error_intercept == pytest.approx(0.45)
        assert ui_cfg.conf_threshold == pytest.approx(0.42)

        # Test reactive Tab 5 controls + dendrogram cut threshold & merge-below-cut
        studio.dend_metric_combo.setCurrentIndex(1)
        app.processEvents()
        assert studio._analysis is not None
        assert studio._analysis.dendrogram.metric == "euclidean"

        if studio._analysis.dendrogram.merges:
            min_merge_d = min(m.distance for m in studio._analysis.dendrogram.merges)
            cut_h = round(min_merge_d + 0.05, 2)
            studio.dend_cut_spin.setValue(cut_h)
            app.processEvents()
            assert studio.dendrogram_canvas._cut_threshold == pytest.approx(cut_h)
            before_cut_cnt = len(studio._results.all_syllables())
            studio._merge_below_dendrogram_cut()
            assert len(studio._results.all_syllables()) < before_cut_cnt

        if studio.syllable_table.rowCount() >= 2:
            before_cnt = len(studio._results.all_syllables())
            studio.syllable_table.selectRow(0)
            studio.syllable_table.item(1, 0).setSelected(True)
            studio._merge_selected_syllables()
            assert len(studio._results.all_syllables()) == before_cnt - 1

        # Re-aligning must clear stale PCA & Kappa state
        assert studio._pca is not None
        assert studio._kappa_report is not None
        studio._on_worker_finished("align", bundle)
        assert studio._pca is None
        assert studio._kappa_report is None
    finally:
        dlg.close()
        dlg.deleteLater()
        app.processEvents()


def test_pose_workbench_and_tooling_mixin_open_keypoint_moseq_studio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    app = _ensure_qapp()

    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.widgets.pose_workbench_dialog import PoseWorkbenchDialog

    opened_tabs: list[str] = []
    owner = SimpleNamespace(
        open_keypoint_moseq_studio=lambda **kw: opened_tabs.append(
            str(kw.get("initial_tab", "setup"))
        ),
        open_fastpose_studio=lambda **_kw: None,
    )
    wb = PoseWorkbenchDialog(owner_window=owner)
    try:
        wb.workbench.open_kpms_studio_btn.click()
        assert opened_tabs == ["setup"]
    finally:
        wb.close()
        wb.deleteLater()
        app.processEvents()

    # Verify ToolingDialogsMixin.open_keypoint_moseq_studio creates & wires dialog cleanly
    class _HostWindow(ToolingDialogsMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.fps = 30.0
            self.jumped: list[int] = []
            self.replayed: list[tuple[int, int]] = []

        def _jump_to_frame_from_log(self, frame: int) -> None:
            self.jumped.append(int(frame))

        def _replay_frame_range(self, start: int, end: int) -> None:
            self.replayed.append((int(start), int(end)))

    host = _HostWindow()
    try:
        host.open_keypoint_moseq_studio(initial_tab="pca")
        dlg = getattr(host, "_keypoint_moseq_dialog", None)
        assert dlg is not None
        assert dlg.studio.tabs.currentIndex() == 1
        dlg.jumpToFrameRequested.emit(42)
        dlg.replayBoutRequested.emit(10, 25)
        assert host.jumped == [42]
        assert host.replayed == [(10, 25)]
        dlg.close()
    finally:
        host.close()
        host.deleteLater()
        app.processEvents()
