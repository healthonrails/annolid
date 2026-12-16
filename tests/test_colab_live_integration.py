"""Opt-in live integration checks against real Google Colab / Google Drive endpoints.

Skipped by default so CI and offline runs stay deterministic.
Run manually once signed in via `annolid-run colab auth login`:

    ANNOLID_COLAB_LIVE_TESTS=1 pytest tests/test_colab_live_integration.py -v
"""

from __future__ import annotations

import os

import pytest

from annolid.colab.service import ColabWorkflowService

_LIVE_ENABLED = str(
    os.environ.get("ANNOLID_COLAB_LIVE_TESTS") or ""
).strip().lower() in {
    "1",
    "true",
    "yes",
}

pytestmark = pytest.mark.skipif(
    not _LIVE_ENABLED,
    reason="Opt-in live Colab/Drive test (set ANNOLID_COLAB_LIVE_TESTS=1 to run).",
)


def test_live_colab_doctor_probes():
    svc = ColabWorkflowService()
    report = svc.run_diagnostics(live=True)
    probes = report["live_probes"]
    any_succeeded = any(
        isinstance(info, dict) and info.get("ok") is True for info in probes.values()
    )
    assert any_succeeded, (
        "No live Colab/Drive probe succeeded. Sign in first with `annolid-run colab auth login`. "
        f"Details: {probes}"
    )


def test_live_colab_account_and_sessions():
    svc = ColabWorkflowService()
    status = svc.auth_status()
    if not status.get("cli_ready"):
        pytest.skip("google-colab-cli is not installed.")
    info = svc.get_account_info()
    assert info.get("signed_in") is True, f"Expected active Colab CLI sign-in: {info}"
    sessions = svc.list_sessions(backend="cli")
    assert isinstance(sessions, list)


def test_live_google_drive_roundtrip(tmp_path):
    """Self-cleaning Drive upload -> list -> download -> verify -> delete smoke test."""
    import uuid

    svc = ColabWorkflowService()
    report = svc.run_diagnostics(live=True)
    drive_probe = (report.get("live_probes") or {}).get("google_drive") or {}
    if drive_probe.get("ok") is not True:
        pytest.skip(
            "Google Drive OAuth is not active on this machine "
            "(run `annolid-run colab auth login --method drive` to enable live Drive round-trip)."
        )

    drive_tool = svc.auth.create_drive_tool(allow_interactive_auth=False)
    smoke_folder = "Annolid/colab/_live_smoke_test"
    payload = f"annolid-drive-live-smoke-{uuid.uuid4().hex}\n".encode("utf-8")
    local_src = tmp_path / f"smoke_{uuid.uuid4().hex[:8]}.txt"
    local_src.write_bytes(payload)
    local_dst = tmp_path / "downloaded.txt"

    uploaded_file_id = ""
    try:
        folder_id = drive_tool.ensure_folder_path_sync(smoke_folder)
        assert folder_id
        assert drive_tool.find_folder_path_sync(smoke_folder) == folder_id

        up = drive_tool.upload_local_file_sync(
            local_src,
            remote_folder_id=folder_id,
            overwrite_existing=True,
        )
        uploaded_file_id = str((up.get("file") or {}).get("id") or "")
        assert uploaded_file_id

        files = drive_tool.list_folder_files_sync(folder_id)
        assert any(str(f.get("id") or "") == uploaded_file_id for f in files)

        drive_tool.download_remote_file_sync(uploaded_file_id, local_dst)
        assert local_dst.read_bytes() == payload
    finally:
        if uploaded_file_id:
            drive_tool.delete_remote_file_sync(uploaded_file_id)
