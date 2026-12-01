from __future__ import annotations

import os
from pathlib import Path

import pytest
from qtpy import QtWidgets

from annolid.postprocessing import IdentityCorrection, IdentityGovernorResult
from annolid.gui.widgets.identity_governor_dialog import IdentityGovernorDialog


os.environ.setdefault("QT_QPA_PLATFORM", "minimal")

_QAPP = None


def _ensure_qapp():
    global _QAPP
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    _QAPP = app
    return _QAPP


def test_identity_governor_dialog_rejects_invalid_policy_json() -> None:
    _ensure_qapp()
    dialog = IdentityGovernorDialog(initial_annotation_dir=Path.cwd())
    dialog.policy_edit.setPlainText("{invalid-json")
    with pytest.raises(ValueError):
        dialog._parse_policy()


def test_identity_governor_dialog_preview_populates_results(
    tmp_path, monkeypatch
) -> None:
    _ensure_qapp()
    annotation_dir = tmp_path / "session"
    annotation_dir.mkdir()
    (annotation_dir / "session_000000000.json").write_text(
        '{"shapes":[{"label":"alpha","instance_label":"alpha","track_id":"1","points":[[0,0],[1,0],[1,1]]}]}',
        encoding="utf-8",
    )
    report_path = annotation_dir / "identity_governor_report.json"

    dialog = IdentityGovernorDialog(initial_annotation_dir=annotation_dir)
    dialog.annotation_dir_edit.setText(str(annotation_dir))
    dialog.report_path_edit.setText(str(report_path))
    dialog._insert_selected_template()

    seen: dict[str, object] = {}

    def _fake_run_identity_governor(**kwargs):
        seen.update(kwargs)
        return IdentityGovernorResult(
            annotation_dir=annotation_dir,
            dry_run=True,
            scanned_files=6,
            scanned_observations=24,
            proposed_corrections=(
                IdentityCorrection(
                    track_id="2",
                    frame_start=10,
                    frame_end=30,
                    observed_label="beta",
                    corrected_label="alpha",
                    rule_name="alpha_when_right",
                    rule_frame_start=20,
                    rule_frame_end=30,
                    observation_count=21,
                ),
            ),
            updated_files=0,
            updated_shapes=0,
            report_path=report_path,
        )

    monkeypatch.setattr(
        "annolid.gui.widgets.identity_governor_dialog.run_identity_governor",
        _fake_run_identity_governor,
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Ok,
    )

    dialog._run(apply_changes=False)

    assert seen["annotation_dir"] == annotation_dir
    assert seen["apply_changes"] is False
    assert dialog.corrections_table.rowCount() == 1
    assert "Corrections: 1" in dialog.summary_label.text()
    assert dialog.open_report_btn.isEnabled() is True


def test_identity_governor_dialog_temporal_mode_calls_repair(
    tmp_path, monkeypatch
) -> None:
    _ensure_qapp()
    annotation_dir = tmp_path / "session"
    annotation_dir.mkdir()
    (annotation_dir / "session_000000000.json").write_text(
        '{"shapes":[{"label":"mouse_1","shape_type":"polygon","points":[[0,0],[1,0],[1,1]]}]}',
        encoding="utf-8",
    )
    report_path = annotation_dir / "temporal_identity_repair_report.json"

    dialog = IdentityGovernorDialog(initial_annotation_dir=annotation_dir)
    dialog.mode_combo.setCurrentIndex(1)
    dialog.annotation_dir_edit.setText(str(annotation_dir))
    dialog.report_path_edit.setText(str(report_path))
    dialog.temporal_start_frame_spin.setValue(12)
    dialog.temporal_expected_count_spin.setValue(5)
    dialog.temporal_gap_spin.setValue(3)
    dialog.temporal_distance_spin.setValue(42.5)

    seen: dict[str, object] = {}

    def _fake_run_temporal_identity_repair(**kwargs):
        seen.update(kwargs)
        return IdentityGovernorResult(
            annotation_dir=annotation_dir,
            dry_run=True,
            scanned_files=1,
            scanned_observations=1,
            proposed_corrections=(),
            updated_files=0,
            updated_shapes=0,
            report_path=report_path,
        )

    monkeypatch.setattr(
        "annolid.gui.widgets.identity_governor_dialog.run_temporal_identity_repair",
        _fake_run_temporal_identity_repair,
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Ok,
    )

    dialog._run(apply_changes=False)

    assert seen["annotation_dir"] == annotation_dir
    assert seen["apply_changes"] is False
    assert seen["start_frame"] == 12
    assert seen["expected_instance_count"] == 5
    assert seen["max_gap_frames"] == 3
    assert seen["max_match_distance"] == 42.5


def test_identity_governor_dialog_snippets_insert_expected_payload() -> None:
    _ensure_qapp()
    dialog = IdentityGovernorDialog(initial_annotation_dir=Path.cwd())
    assert dialog.template_combo.count() >= 4

    dialog.template_combo.setCurrentIndex(2)  # 3-vole social assay
    dialog._insert_selected_template()
    payload = dialog._parse_policy()
    assert "rules" in payload
    assert len(payload["rules"]) >= 3
    assert "canonical_track_ids" in payload
    assert set(payload["canonical_track_ids"].keys()) >= {"rover", "stim_a", "stim_b"}

    dialog.template_combo.setCurrentIndex(3)  # Distance-only fallback
    dialog._insert_selected_template()
    payload = dialog._parse_policy()
    assert len(payload.get("rules", [])) == 2


def test_identity_governor_dialog_accepts_annotation_store_only_folder(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import AnnotationStore

    _ensure_qapp()
    session_dir = tmp_path / "ndjson_only"
    session_dir.mkdir()
    store = AnnotationStore(session_dir / "ndjson_only_annotations.ndjson")
    store.append_frame(
        {
            "frame": 0,
            "shapes": [
                {
                    "label": "mouse_1",
                    "shape_type": "polygon",
                    "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                }
            ],
        }
    )

    dialog = IdentityGovernorDialog(initial_annotation_dir=session_dir)
    dialog.mode_combo.setCurrentIndex(1)  # temporal mode
    validated = dialog._validated_inputs()
    assert validated is not None
    assert validated[0] == session_dir


def test_identity_governor_dialog_inspect_folder_and_auto_discovers_zones(
    tmp_path: Path,
) -> None:
    import json

    from annolid.postprocessing.zone_schema import build_zone_shape

    _ensure_qapp()
    session_dir = tmp_path / "inspect_gui"
    session_dir.mkdir()
    (session_dir / "inspect_gui_000000000.json").write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "alpha",
                        "shape_type": "polygon",
                        "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    zone_path = session_dir / "inspect_gui_zones.json"
    zone_path.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "left_zone", [[0, 0], [50, 50]], shape_type="rectangle"
                    )
                ]
            }
        ),
        encoding="utf-8",
    )

    dialog = IdentityGovernorDialog(initial_annotation_dir=session_dir)
    summary = dialog._inspect_current_folder(quiet=True)
    assert summary is not None
    assert summary.frame_count == 1
    assert dialog.zone_file_edit.text() == str(zone_path.resolve())
    assert "Frames: 1" in dialog.folder_info_label.text()
    assert "alpha" in dialog.folder_info_label.text()


def test_identity_governor_dialog_validates_policy_errors_and_warnings() -> None:
    _ensure_qapp()
    dialog = IdentityGovernorDialog(initial_annotation_dir=Path.cwd())

    # Empty rules must be rejected by _parse_policy.
    dialog.policy_edit.setPlainText('{"rules": []}')
    with pytest.raises(ValueError):
        dialog._parse_policy()

    # Unknown operator must be rejected.
    dialog.policy_edit.setPlainText(
        '{"rules":[{"name":"bad","assign_label":"a","conditions":[{"metric":"x","op":"ge","value":1}]}]}'
    )
    with pytest.raises(ValueError):
        dialog._parse_policy()

    # Default template references zones without a zone file -> valid with warning.
    dialog._insert_selected_template()
    dialog.zone_file_edit.setText("")
    report = dialog._validate_policy_ui(show_dialog=False)
    assert report.is_valid
    assert report.warnings
    assert "warning" in dialog.validation_label.text().lower()


def test_identity_governor_dialog_diagnostics_jump_signal_and_report_placeholder(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()
    annotation_dir = tmp_path / "diag_session"
    annotation_dir.mkdir()
    (annotation_dir / "diag_session_000000000.json").write_text(
        '{"shapes":[{"label":"alpha","shape_type":"polygon","points":[[0,0],[10,0],[10,10]]}]}',
        encoding="utf-8",
    )
    report_path = annotation_dir / "identity_governor_report.json"

    dialog = IdentityGovernorDialog(initial_annotation_dir=annotation_dir)
    # Leave report_path_edit blank so auto-default is used.
    assert dialog.report_path_edit.text() == ""

    jumped: list[int] = []
    dialog.jump_to_frame_requested.connect(jumped.append)

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Ok,
    )

    result = IdentityGovernorResult(
        annotation_dir=annotation_dir,
        dry_run=True,
        scanned_files=5,
        scanned_observations=10,
        proposed_corrections=(
            IdentityCorrection(
                track_id="2",
                frame_start=15,
                frame_end=25,
                observed_label="beta",
                corrected_label="alpha",
                rule_name="alpha_when_right",
                rule_frame_start=20,
                rule_frame_end=25,
                observation_count=11,
            ),
        ),
        updated_files=0,
        updated_shapes=0,
        report_path=report_path,
        warnings=("Zone warning example",),
        quality_events=(
            {"frame": 18, "issue": "duplicate_id_before_repair", "track_ids": ["1"]},
        ),
    )
    dialog._render_result(result)

    # Blank report_path_edit must NOT be overwritten so switching modes/folders uses fresh defaults.
    assert dialog.report_path_edit.text() == ""
    assert dialog.corrections_table.rowCount() == 1
    assert dialog.corrections_table.columnCount() == 9
    assert dialog.diagnostics_table.rowCount() == 2

    dialog._on_correction_row_activated(0, 0)
    dialog._on_diagnostic_row_activated(1, 0)
    assert jumped == [15, 18]


def test_identity_governor_dialog_async_start_run_emits_applied_signal(
    tmp_path: Path, monkeypatch
) -> None:
    app = _ensure_qapp()
    annotation_dir = tmp_path / "async_session"
    annotation_dir.mkdir()
    (annotation_dir / "async_session_000000000.json").write_text(
        '{"shapes":[{"label":"mouse_1","shape_type":"polygon","points":[[0,0],[10,0],[10,10]]}]}',
        encoding="utf-8",
    )
    report_path = annotation_dir / "temporal_identity_repair_report.json"

    dialog = IdentityGovernorDialog(initial_annotation_dir=annotation_dir)
    dialog.mode_combo.setCurrentIndex(1)

    applied_results: list[object] = []
    dialog.repair_applied.connect(applied_results.append)

    def _fake_temporal(**kwargs):
        return IdentityGovernorResult(
            annotation_dir=annotation_dir,
            dry_run=not kwargs.get("apply_changes", False),
            scanned_files=1,
            scanned_observations=1,
            proposed_corrections=(),
            updated_files=1,
            updated_shapes=1,
            report_path=report_path,
            mode="temporal",
        )

    monkeypatch.setattr(
        "annolid.gui.widgets.identity_governor_dialog.run_temporal_identity_repair",
        _fake_temporal,
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Yes,
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *_args, **_kwargs: QtWidgets.QMessageBox.Ok,
    )

    dialog._start_run(apply_changes=True)
    # Pump event loop until background QThread completes and cleans up.
    for _ in range(200):
        app.processEvents()
        if dialog._worker_thread is None:
            break
        import time

        time.sleep(0.01)

    assert dialog._worker_thread is None
    assert dialog.preview_btn.isEnabled() is True
    assert dialog.apply_btn.isEnabled() is True
    assert len(applied_results) == 1


def test_identity_governor_dialog_validate_reports_missing_and_corrupt_zone_file(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    dialog = IdentityGovernorDialog(initial_annotation_dir=tmp_path)
    dialog._insert_selected_template()

    dialog.zone_file_edit.setText(str(tmp_path / "missing_zones.json"))
    missing_report = dialog._validate_policy_ui(show_dialog=False)
    assert not missing_report.is_valid
    assert "not found" in dialog.validation_label.text().lower()

    corrupt_zone = tmp_path / "corrupt_zones.json"
    corrupt_zone.write_text("{bad json", encoding="utf-8")
    dialog.zone_file_edit.setText(str(corrupt_zone))
    corrupt_report = dialog._validate_policy_ui(show_dialog=False)
    assert not corrupt_report.is_valid
    assert "invalid zone json" in dialog.validation_label.text().lower()


def test_identity_governor_dialog_reject_guard_and_async_error_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    import threading
    import time

    app = _ensure_qapp()
    annotation_dir = tmp_path / "async_error"
    annotation_dir.mkdir()
    (annotation_dir / "async_error_000000000.json").write_text(
        '{"shapes":[{"label":"mouse_1","shape_type":"polygon","points":[[0,0],[10,0],[10,10]]}]}',
        encoding="utf-8",
    )

    dialog = IdentityGovernorDialog(initial_annotation_dir=annotation_dir)
    dialog.mode_combo.setCurrentIndex(1)  # temporal mode

    gate = threading.Event()
    started = threading.Event()
    info_messages: list[str] = []
    error_messages: list[str] = []

    def _blocking_failing_temporal(**_kwargs):
        started.set()
        gate.wait(timeout=2.0)
        raise RuntimeError("simulated worker boom")

    monkeypatch.setattr(
        "annolid.gui.widgets.identity_governor_dialog.run_temporal_identity_repair",
        _blocking_failing_temporal,
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _parent, title, text, *_a, **_kw: info_messages.append(
            f"{title}: {text}"
        ),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda _parent, title, text, *_a, **_kw: error_messages.append(
            f"{title}: {text}"
        ),
    )

    dialog._start_run(apply_changes=False)
    assert started.wait(timeout=2.0)
    assert dialog.close_btn.isEnabled() is False
    # Calling reject() while running must NOT close or destroy the dialog/thread.
    dialog.reject()
    assert any("Repair Running" in msg for msg in info_messages)

    gate.set()
    for _ in range(200):
        app.processEvents()
        if dialog._worker_thread is None:
            break
        time.sleep(0.01)

    assert dialog._worker_thread is None
    assert dialog.preview_btn.isEnabled() is True
    assert dialog.close_btn.isEnabled() is True
    # Temporal mode must stay in temporal UI state after cleanup (policy_edit stays disabled).
    assert dialog.policy_edit.isEnabled() is False
    assert any("simulated worker boom" in msg for msg in error_messages)
