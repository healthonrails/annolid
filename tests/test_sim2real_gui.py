from __future__ import annotations

import os
from pathlib import Path


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _get_qapp():
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_sim2real_studio_dialog_controls_and_state_sync(tmp_path: Path) -> None:
    _get_qapp()
    from annolid.gui.widgets.sim2real_dialog import Sim2RealStudioDialog
    from annolid.sim2real import (
        Sim2RealIterationRecord,
        Sim2RealWorkflowService,
        SimDatasetConfig,
        SimIterationAdjustment,
        SimIterationEvaluation,
        VideoEnvironmentProfile,
    )

    proj_dir = tmp_path / "gui_proj"
    svc = Sim2RealWorkflowService(proj_dir)
    state = svc.load_state()
    state.example_videos = [str(tmp_path / "demo.mp4")]
    state.profile = VideoEnvironmentProfile(
        example_videos=[str(tmp_path / "demo.mp4")],
        species="mouse",
        recommended_arena="circular_open_field",
        recommended_camera_view="top-close",
        recommended_lighting="calms_gray",
        recommended_coat_pair="c57_pair",
    ).to_dict()
    state.current_sim_config = SimDatasetConfig(
        species="mouse",
        arena="circular_open_field",
        camera_view="top-close",
        lighting="calms_gray",
        coat_pair="c57_pair",
        scenarios=["arena_explore", "social_huddle"],
        frames_per_scenario=16,
    ).to_dict()
    state.iterations = [
        Sim2RealIterationRecord(
            iteration=1,
            status="completed",
            dataset={"renderer": "threejs_two_mice_3d", "total_frames": 32},
            evaluation=SimIterationEvaluation(
                val_mask_map50=0.81,
                evaluated_frames=12,
                frames_with_detections=10,
                detection_coverage=0.8333,
                mean_confidence=0.76,
                temporal_iou_stability=0.72,
                sim2real_score=0.79,
            ).to_dict(),
            adjustment=SimIterationAdjustment(
                diagnosis=["Moderate coverage gap on edge frames."],
                recommendations=["Increase frames per scenario to 24."],
                suggested_sim_config=SimDatasetConfig(
                    species="mouse",
                    arena="circular_open_field",
                    frames_per_scenario=24,
                    seed=143,
                ).to_dict(),
                suggested_train_overrides={"epochs": 30, "imgsz": 768},
            ).to_dict(),
            best_weights_path=str(tmp_path / "best.pt"),
        ).to_dict()
    ]
    svc.save_state(state)

    dlg = Sim2RealStudioDialog(project_dir=proj_dir)
    try:
        assert dlg.tabs.count() == 5
        assert dlg.sim_species_combo.currentData() == "mouse"
        assert dlg.sim_arena_combo.currentData() == "circular_open_field"
        assert dlg.sim_lighting_combo.currentData() == "calms_gray"
        assert dlg.iter_table.rowCount() == 1
        assert "Increase frames per scenario to 24" in dlg.advisor_text.toPlainText()

        # Switch to FlyBody engine and verify camera/behavior options switch cleanly
        fly_idx = dlg.sim_species_combo.findData("fly")
        assert fly_idx >= 0
        dlg.sim_species_combo.setCurrentIndex(fly_idx)
        assert dlg.fly_count_spin.isEnabled() is True
        assert dlg.sim_coat_combo.isEnabled() is False
        cfg_fly = dlg.build_sim_config_from_ui()
        assert cfg_fly.species == "fly"
        assert cfg_fly.camera_view in {
            "walker/track1",
            "walker/track2",
            "walker/track3",
            "walker/hero",
            "walker/side",
            "walker/back",
            "top_camera",
        }

        # Apply advisor recommendations -> should update UI controls and switch back to Mouse config
        dlg._on_apply_recommendation_clicked()
        assert dlg.frames_per_scen_spin.value() == 24
        assert dlg.epochs_spin.value() == 30
        assert dlg.imgsz_spin.value() == 768

        # Generate report from UI button
        dlg._on_generate_report_clicked()
        assert (proj_dir / "reports" / "sim2real_report.md").is_file()
        assert (proj_dir / "reports" / "sim2real_report.html").is_file()
    finally:
        dlg.close()


def test_colab_dialog_has_sim2real_launcher_button(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _get_qapp()
    from annolid.colab.service import ColabWorkflowService
    from annolid.gui.widgets.colab_dialog import ColabStudioDialog

    dlg = ColabStudioDialog(
        service=ColabWorkflowService(home_dir=tmp_path / "colab_home"),
        auto_refresh_account=False,
    )
    try:
        assert hasattr(dlg, "header_sim2real_btn")
        assert "Sim-to-Real" in dlg.header_sim2real_btn.text()
    finally:
        dlg.close()


def test_sim2real_dialog_project_switch_report_containment_and_signin(
    tmp_path: Path, monkeypatch
) -> None:
    import time
    from qtpy import QtWidgets

    app = _get_qapp()
    from annolid.gui.widgets import sim2real_dialog as s2r_dlg_mod
    from annolid.gui.widgets.sim2real_dialog import Sim2RealStudioDialog
    from annolid.sim2real import (
        Sim2RealIterationRecord,
        Sim2RealWorkflowService,
        SimIterationEvaluation,
    )

    auth_calls: list[dict] = []
    login_calls: list[dict] = []

    class _FakeColabSvc:
        def auth_status(self, *, include_cli_version: bool = True):
            auth_calls.append({"include_cli_version": include_cli_version})
            return {"colab_cli": {"installed": False}, "oauth_colab": {"ready": False}}

        def login(self, **kwargs):
            login_calls.append(kwargs)
            return {"ok": True}

    outside_md = tmp_path / "secret.md"
    outside_md.write_text("# TOP SECRET OUTSIDE FILE", encoding="utf-8")
    outside_html = tmp_path / "secret.html"
    outside_html.write_text("<h1>SECRET</h1>", encoding="utf-8")

    proj_a = tmp_path / "proj_a"
    svc_a = Sim2RealWorkflowService(proj_a)
    state_a = svc_a.load_state()
    state_a.best_weights_path = str(proj_a / "best_a.pt")
    state_a.iterations = [
        Sim2RealIterationRecord(
            iteration=1,
            status="completed",
            evaluation=SimIterationEvaluation(sim2real_score=0.75).to_dict(),
        ).to_dict()
    ]
    state_a.report_paths = {
        "markdown": str(outside_md),
        "html": str(outside_html),
    }
    svc_a.save_state(state_a)

    proj_b = tmp_path / "proj_b"
    Sim2RealWorkflowService(proj_b).save_state(
        Sim2RealWorkflowService(proj_b).load_state()
    )

    opened_urls: list[str] = []
    monkeypatch.setattr(s2r_dlg_mod.webbrowser, "open", opened_urls.append)

    dlg = Sim2RealStudioDialog(project_dir=proj_a, colab_service=_FakeColabSvc())
    try:
        # 1. Quick auth badge check must pass include_cli_version=False (no UI subprocess freeze)
        assert auth_calls and auth_calls[0]["include_cli_version"] is False

        # 2. Outside markdown/html report paths must not be loaded or opened
        assert "TOP SECRET" not in dlg.report_browser.toPlainText()
        dlg._on_open_html_report()
        # Opening falls back to generating a report strictly inside proj_a (never outside_html)
        assert opened_urls
        assert str(outside_html.resolve()) not in opened_urls[0]

        # 3. Switching to proj_b must clear stale weights, iterations, advisor, and logs
        assert dlg.weights_edit.text() == str(proj_a / "best_a.pt")
        assert dlg.iter_table.rowCount() == 1
        dlg.live_log.appendPlainText("stale log from proj_a")
        dlg.load_project(proj_b)
        assert dlg.weights_edit.text() == ""
        assert dlg.iter_table.rowCount() == 0
        assert dlg.advisor_text.toPlainText() == ""
        assert dlg.live_log.toPlainText() == ""

        # 4. Colab Sign-In dialog uses valid ColabSignInDialog(reason=...) + selected_action()
        class _FakeSignInDlg:
            def __init__(
                self, *, reason, auth_status, allow_notebook_fallback=True, parent=None
            ):
                assert isinstance(reason, str) and reason
                assert isinstance(auth_status, dict)

            def exec_(self):
                return QtWidgets.QDialog.Accepted

            def selected_action(self):
                return "personal"

        monkeypatch.setattr(s2r_dlg_mod, "ColabSignInDialog", _FakeSignInDlg)
        dlg._on_colab_sign_in_clicked(reason="Sign in required")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and (
            dlg._worker is not None or not login_calls
        ):
            app.processEvents()
            time.sleep(0.01)
        assert len(login_calls) == 1
        assert login_calls[0]["method"] == "personal"
        assert login_calls[0]["install_cli_if_missing"] is True
        assert callable(login_calls[0]["auth_code_callback"])
    finally:
        dlg.close()


def test_colab_and_sim2real_dialog_do_not_import_core_agent_and_read_config(
    tmp_path: Path, monkeypatch
) -> None:
    import json
    import subprocess
    import sys

    # 1. Clean subprocess check: importing Colab, Sim2Real, and Sim2RealStudioDialog
    #    must not transitively import annolid.core.agent.
    probe_code = (
        "import os, sys; "
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'; "
        "import annolid.colab, annolid.sim2real; "
        "import annolid.gui.widgets.colab_dialog_widgets; "
        "import annolid.gui.widgets.sim2real_dialog; "
        "leaked = sorted(m for m in sys.modules if m == 'annolid.core.agent' or m.startswith('annolid.core.agent.')); "
        "assert not leaked, f'Unexpected core.agent imports: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # 2. Compatibility shim exposes the exact canonical GoogleOAuthHelper class
    from annolid.core.agent.tools.google_auth import (
        GoogleOAuthHelper as LegacyGoogleOAuthHelper,
    )
    from annolid.infrastructure.google_auth import (
        GoogleOAuthHelper as InfraGoogleOAuthHelper,
    )

    assert LegacyGoogleOAuthHelper is InfraGoogleOAuthHelper

    # 3. _load_configured_google_auth_paths parses camelCase and snake_case config.json
    from annolid.colab.auth import _load_configured_google_auth_paths

    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_path = tmp_path / ".annolid" / "config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(
            {
                "tools": {
                    "googleAuth": {
                        "credentialsFile": "~/custom_creds.json",
                        "tokenFile": "~/custom_token.json",
                        "allowInteractiveAuth": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    creds, token, allow = _load_configured_google_auth_paths()
    assert creds == "~/custom_creds.json"
    assert token == "~/custom_token.json"
    assert allow is True

    cfg_path.write_text(
        json.dumps(
            {
                "tools": {
                    "google_auth": {
                        "credentials_file": "~/snake_creds.json",
                        "token_file": "~/snake_token.json",
                        "allow_interactive_auth": False,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    creds2, token2, allow2 = _load_configured_google_auth_paths()
    assert creds2 == "~/snake_creds.json"
    assert token2 == "~/snake_token.json"
    assert allow2 is False
