"""Regression tests for checksummed annotation snapshots and UTF-8 write ratchet."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import stat
import sys
import zipfile

import pytest

from annolid.infrastructure import AnnotationStore
from annolid.services.annotation_ops import (
    SNAPSHOT_MANIFEST_NAME,
    create_annotation_snapshot,
    format_restore_result,
    format_snapshot_result,
    restore_annotation_snapshot,
)


def _load_ratchet_module():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "check_quality_ratchet.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_test_quality_ratchet_mod", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop(spec.name, None)


def _write_labelme_json(path: Path, label: str = "mouse_1") -> None:
    payload = {
        "version": "5.1.1",
        "flags": {},
        "shapes": [
            {
                "label": label,
                "points": [[10.0, 20.0], [30.0, 20.0], [30.0, 40.0]],
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            }
        ],
        "imagePath": f"{path.stem}.png",
        "imageData": None,
        "imageHeight": 100,
        "imageWidth": 100,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_sample_project(tmp_path: Path) -> Path:
    proj = tmp_path / "project"
    proj.mkdir()
    (proj / "project.annolid.json").write_text(
        json.dumps({"project": "demo", "behaviors": ["grooming"]}, indent=2),
        encoding="utf-8",
    )
    _write_labelme_json(proj / "frame_0001.json", label="müde_mouse")
    # Unrelated non-LabelMe json and sidecar index must be excluded.
    (proj / "notes.json").write_text(json.dumps({"note": "ignore"}), encoding="utf-8")
    (proj / "session_annotations.idx.json").write_text("{}", encoding="utf-8")

    store_path = proj / "nested" / "session_annotations.ndjson"
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore(store_path)
    store.put_frame(
        5,
        {
            "frame": 5,
            "imagePath": "frame_0005.png",
            "shapes": [
                {
                    "label": "mouse_2",
                    "points": [[1.0, 2.0], [5.0, 6.0]],
                    "shape_type": "rectangle",
                }
            ],
        },
    )

    outside = tmp_path / "secret_outside.json"
    _write_labelme_json(outside, label="secret_escape")
    try:
        (proj / "linked_escape.json").symlink_to(outside)
    except OSError:
        pass
    return proj


def test_snapshot_and_restore_dual_storage_roundtrip(tmp_path: Path) -> None:
    proj = _build_sample_project(tmp_path)
    archive = tmp_path / "backups" / "proj_snap.zip"

    dry = create_annotation_snapshot(proj, archive, dry_run=True)
    assert dry.dry_run is True
    assert not archive.exists()
    assert dry.file_count == 3
    assert dry.ndjson_count == 1
    assert dry.json_count == 1
    assert dry.manifest_count == 1
    assert {f.path for f in dry.files} == {
        "frame_0001.json",
        "nested/session_annotations.ndjson",
        "project.annolid.json",
    }
    assert "DRY-RUN" in format_snapshot_result(dry)

    snap = create_annotation_snapshot(proj, archive, dry_run=False)
    assert archive.is_file()
    assert snap.archive_bytes > 0
    assert snap.file_count == 3
    assert "SNAPSHOT" in format_snapshot_result(snap)

    with zipfile.ZipFile(archive, "r") as zf:
        assert SNAPSHOT_MANIFEST_NAME in zf.namelist()
        manifest = json.loads(zf.read(SNAPSHOT_MANIFEST_NAME).decode("utf-8"))
        assert manifest["file_count"] == 3
        assert "notes.json" not in zf.namelist()
        assert "linked_escape.json" not in zf.namelist()

    dest = tmp_path / "restored"
    dry_restore = restore_annotation_snapshot(archive, dest, dry_run=True)
    assert dry_restore.dry_run is True
    assert dry_restore.verified_checksums is True
    assert dry_restore.files_restored == 3
    assert not dest.exists()
    assert "DRY-RUN" in format_restore_result(dry_restore)

    restored = restore_annotation_snapshot(archive, dest, dry_run=False)
    assert restored.files_restored == 3
    assert restored.files_skipped == 0
    assert (dest / "frame_0001.json").read_bytes() == (
        proj / "frame_0001.json"
    ).read_bytes()
    assert (dest / "project.annolid.json").read_bytes() == (
        proj / "project.annolid.json"
    ).read_bytes()
    restored_store = AnnotationStore(dest / "nested" / "session_annotations.ndjson")
    rec = restored_store.get_frame(5)
    assert rec is not None
    assert rec["shapes"][0]["label"] == "mouse_2"


def test_restore_preserves_existing_seeds_and_backs_up_on_overwrite(
    tmp_path: Path,
) -> None:
    proj = _build_sample_project(tmp_path)
    archive = tmp_path / "snap.zip"
    create_annotation_snapshot(proj, archive)

    dest = tmp_path / "dest"
    restore_annotation_snapshot(archive, dest)

    # Modify both a manual seed JSON and the restored NDJSON store.
    _write_labelme_json(dest / "frame_0001.json", label="manual_edit")
    dest_store_path = dest / "nested" / "session_annotations.ndjson"
    dest_store = AnnotationStore(dest_store_path)
    dest_store.put_frame(
        5,
        {
            "frame": 5,
            "imagePath": "frame_0005.png",
            "shapes": [
                {"label": "mutated", "points": [[0.0, 0.0]], "shape_type": "point"}
            ],
        },
    )
    assert dest_store.get_frame(5)["shapes"][0]["label"] == "mutated"

    # Default overwrite=False keeps existing manual seeds intact.
    preserved = restore_annotation_snapshot(archive, dest, overwrite=False)
    assert preserved.files_restored == 0
    assert preserved.files_skipped == 3
    assert (
        json.loads((dest / "frame_0001.json").read_text(encoding="utf-8"))["shapes"][0][
            "label"
        ]
        == "manual_edit"
    )

    # overwrite=True creates .bak backups and invalidates AnnotationStore cache.
    overwritten = restore_annotation_snapshot(
        archive, dest, overwrite=True, backup=True
    )
    assert overwritten.files_restored == 3
    assert len(overwritten.backups_created) == 3
    for bak in overwritten.backups_created:
        assert Path(bak).is_file()
    assert (
        json.loads((dest / "frame_0001.json").read_text(encoding="utf-8"))["shapes"][0][
            "label"
        ]
        == "müde_mouse"
    )
    refreshed = AnnotationStore(dest_store_path).get_frame(5)
    assert refreshed is not None
    assert refreshed["shapes"][0]["label"] == "mouse_2"


def test_restore_rejects_checksum_mismatch_and_writes_nothing(tmp_path: Path) -> None:
    proj = _build_sample_project(tmp_path)
    archive = tmp_path / "good.zip"
    create_annotation_snapshot(proj, archive)

    corrupt = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(archive, "r") as zin, zipfile.ZipFile(corrupt, "w") as zout:
        for info in zin.infolist():
            raw = zin.read(info.filename)
            if info.filename == "frame_0001.json":
                raw = raw + b" "
            zout.writestr(info.filename, raw)

    dest = tmp_path / "dest_corrupt"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        restore_annotation_snapshot(corrupt, dest)
    assert not dest.exists()


@pytest.mark.parametrize(
    "bad_member",
    [
        "../escape.json",
        "/etc/passwd",
        "C:evil.json",
        "sub\\evil.json",
    ],
)
def test_restore_rejects_unsafe_zip_paths(tmp_path: Path, bad_member: str) -> None:
    archive = tmp_path / "evil.zip"
    manifest = {
        "schema_version": 1,
        "files": [
            {
                "path": bad_member,
                "kind": "labelme_json",
                "size_bytes": 2,
                "sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            }
        ],
    }
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(SNAPSHOT_MANIFEST_NAME, json.dumps(manifest))
        zf.writestr(bad_member, "{}")

    dest = tmp_path / "safe_dest"
    with pytest.raises(ValueError):
        restore_annotation_snapshot(archive, dest)
    assert not dest.exists()


def test_restore_rejects_symlink_zip_member(tmp_path: Path) -> None:
    archive = tmp_path / "symlink.zip"
    manifest = {"schema_version": 1, "files": []}
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(SNAPSHOT_MANIFEST_NAME, json.dumps(manifest))
        info = zipfile.ZipInfo("link.json")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(ValueError, match="symlink"):
        restore_annotation_snapshot(archive, tmp_path / "out")


def test_cli_snapshot_and_restore_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from annolid.engine import cli

    proj = _build_sample_project(tmp_path)
    archive = tmp_path / "cli_snap.zip"

    rc = cli.main(
        ["annotations", "snapshot", str(proj), "--output", str(archive), "--json"]
    )
    assert rc == 0
    snap_payload = json.loads(capsys.readouterr().out)
    assert snap_payload["file_count"] == 3
    assert archive.is_file()

    out_dir = tmp_path / "cli_restored"
    rc_dry = cli.main(
        [
            "annotations",
            "restore",
            str(archive),
            "--output",
            str(out_dir),
            "--dry-run",
            "--json",
        ]
    )
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True
    assert dry_payload["files_restored"] == 3
    assert not out_dir.exists()

    rc_real = cli.main(
        ["annotations", "restore", str(archive), "--output", str(out_dir), "--json"]
    )
    assert rc_real == 0
    real_payload = json.loads(capsys.readouterr().out)
    assert real_payload["files_restored"] == 3
    assert (out_dir / "frame_0001.json").is_file()

    # Non-existent archive fails cleanly with exit code 1.
    rc_err = cli.main(
        [
            "annotations",
            "restore",
            str(tmp_path / "missing.zip"),
            "--output",
            str(out_dir),
        ]
    )
    assert rc_err == 1


def test_agent_snapshot_and_restore_tools_and_sandbox(tmp_path: Path) -> None:
    from annolid.core.agent.tools import (
        AnnolidRestoreAnnotationsTool,
        AnnolidSnapshotAnnotationsTool,
    )

    workspace = tmp_path / "ws"
    workspace.mkdir()
    proj = workspace / "proj"
    proj.mkdir()
    _write_labelme_json(proj / "frame_0001.json", label="mouse_1")

    snap_tool = AnnolidSnapshotAnnotationsTool(allowed_dir=workspace)
    restore_tool = AnnolidRestoreAnnotationsTool(allowed_dir=workspace)

    # Reject escaping allowed_dir.
    outside_zip = tmp_path / "escape.zip"
    blocked = json.loads(
        asyncio.run(snap_tool.execute(source=str(proj), output=str(outside_zip)))
    )
    assert blocked["ok"] is False

    # Create snapshot inside workspace.
    archive = workspace / "backup.zip"
    created = json.loads(
        asyncio.run(snap_tool.execute(source=str(proj), output=str(archive)))
    )
    assert created["ok"] is True
    assert archive.is_file()

    # Restore defaults to dry_run=True for safety.
    restored_dir = workspace / "restored"
    preview = json.loads(
        asyncio.run(
            restore_tool.execute(archive=str(archive), output_dir=str(restored_dir))
        )
    )
    assert preview["ok"] is True
    assert preview["result"]["dry_run"] is True
    assert not restored_dir.exists()

    applied = json.loads(
        asyncio.run(
            restore_tool.execute(
                archive=str(archive),
                output_dir=str(restored_dir),
                dry_run=False,
            )
        )
    )
    assert applied["ok"] is True
    assert (restored_dir / "frame_0001.json").is_file()


def test_snapshot_and_restore_cooperative_cancel_leaves_no_partial_files(
    tmp_path: Path,
) -> None:
    proj = _build_sample_project(tmp_path)
    archive = tmp_path / "cancelled.zip"
    progress_calls: list[tuple[int, str]] = []

    res = create_annotation_snapshot(
        proj,
        archive,
        cancel_check=lambda: True,
        progress_cb=lambda pct, msg: progress_calls.append((pct, msg)),
    )
    assert res.archive_bytes == 0
    assert not archive.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    # Create a real snapshot, then cancel restore during verification.
    real_archive = tmp_path / "real.zip"
    create_annotation_snapshot(proj, real_archive)
    dest = tmp_path / "cancelled_restore"
    restore_res = restore_annotation_snapshot(
        real_archive,
        dest,
        cancel_check=lambda: True,
    )
    assert restore_res.files_restored == 0
    assert not dest.exists()


def test_snapshot_slash_command_parse_route_and_sandbox(tmp_path: Path) -> None:
    from annolid.core.agent.gui_backend import router as gui_router
    from annolid.core.agent.gui_backend.command_registry import (
        build_root_slash_completion_entries,
        parse_direct_slash_command,
    )
    from annolid.services.chat_project_health import run_chat_snapshot_slash_tool

    entries = {row["search"] for row in build_root_slash_completion_entries()}
    assert "/snapshot" in entries

    workspace = tmp_path / "ws"
    workspace.mkdir()
    proj = workspace / "proj"
    proj.mkdir()
    _write_labelme_json(proj / "frame_0001.json", label="mouse_1")
    archive = workspace / "snap.zip"
    dest = workspace / "restored"

    parsed_dry = parse_direct_slash_command(f"/snapshot {proj} output={archive}")
    assert parsed_dry == {
        "name": "snapshot_slash",
        "args": {
            "action": "create",
            "source": str(proj),
            "output": str(archive),
            "recursive": True,
            "overwrite": False,
            "dry_run": True,
        },
    }

    # Route dry-run create through direct GUI router.
    def handler(**kw):
        return run_chat_snapshot_slash_tool(
            **kw, default_source=proj, allowed_dir=workspace
        )

    msg_dry = asyncio.run(
        gui_router.execute_direct_gui_command(parsed_dry, snapshot_slash=handler)
    )
    assert "DRY-RUN" in str(msg_dry)
    assert not archive.exists()

    # Apply create.
    parsed_apply = parse_direct_slash_command(
        f"/snapshot {proj} output={archive} --apply"
    )
    assert parsed_apply["args"]["dry_run"] is False
    msg_apply = asyncio.run(
        gui_router.execute_direct_gui_command(parsed_apply, snapshot_slash=handler)
    )
    assert "SNAPSHOT" in str(msg_apply)
    assert archive.is_file()

    # Restore defaults to dry-run until --apply is passed.
    parsed_restore_dry = parse_direct_slash_command(
        f"/snapshot restore {archive} output={dest}"
    )
    assert parsed_restore_dry["args"]["action"] == "restore"
    assert parsed_restore_dry["args"]["dry_run"] is True
    msg_restore_dry = asyncio.run(
        gui_router.execute_direct_gui_command(
            parsed_restore_dry, snapshot_slash=handler
        )
    )
    assert "DRY-RUN" in str(msg_restore_dry)
    assert not dest.exists()

    parsed_restore_apply = parse_direct_slash_command(
        f"/snapshot restore {archive} output={dest} --apply"
    )
    msg_restore_apply = asyncio.run(
        gui_router.execute_direct_gui_command(
            parsed_restore_apply, snapshot_slash=handler
        )
    )
    assert "RESTORED" in str(msg_restore_apply)
    assert (dest / "frame_0001.json").is_file()

    # Reject escaping allowed_dir.
    outside_dest = tmp_path / "escape_dir"
    blocked = run_chat_snapshot_slash_tool(
        action="restore",
        source=str(archive),
        output=str(outside_dest),
        dry_run=False,
        allowed_dir=workspace,
    )
    assert blocked["ok"] is False
    assert not outside_dest.exists()


def test_gui_storage_tools_dialog_snapshot_and_restore_tab(tmp_path: Path) -> None:
    import time
    from qtpy import QtWidgets
    from annolid.gui.widgets.annotation_storage_tools_dialog import (
        AnnotationStorageToolsDialog,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _pump_until(predicate, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        app.processEvents()

    proj = _build_sample_project(tmp_path)
    archive = tmp_path / "gui_snap.zip"
    restored_dir = tmp_path / "gui_restored"

    dlg = AnnotationStorageToolsDialog(initial_path=proj, initial_tab=2)
    try:
        assert dlg.tabs.count() == 3
        assert dlg.tabs.currentIndex() == 2

        dlg.snap_output_edit.setText(str(archive))
        dlg.start_snapshot(dry_run=True)
        _pump_until(
            lambda: dlg.last_snapshot_result is not None and dlg._active_task_id is None
        )
        assert dlg.last_snapshot_result is not None
        assert dlg.last_snapshot_result.dry_run is True
        assert dlg.last_snapshot_result.file_count == 3
        assert not archive.exists()

        dlg.start_snapshot(dry_run=False)
        _pump_until(
            lambda: dlg.last_snapshot_result is not None
            and not dlg.last_snapshot_result.dry_run
            and dlg._active_task_id is None
        )
        assert dlg.last_snapshot_result is not None
        assert archive.is_file()
        assert dlg.restore_archive_edit.text() == str(archive)
        assert dlg.open_output_btn.isEnabled() is True

        dlg.restore_output_edit.setText(str(restored_dir))
        dlg.start_restore(dry_run=True)
        _pump_until(
            lambda: dlg.last_restore_result is not None and dlg._active_task_id is None
        )
        assert dlg.last_restore_result is not None
        assert dlg.last_restore_result.dry_run is True
        assert dlg.last_restore_result.verified_checksums is True
        assert not restored_dir.exists()

        dlg.start_restore(dry_run=False)
        _pump_until(
            lambda: dlg.last_restore_result is not None
            and not dlg.last_restore_result.dry_run
            and dlg._active_task_id is None
        )
        assert dlg.last_restore_result is not None
        assert dlg.last_restore_result.files_restored == 3
        assert (restored_dir / "frame_0001.json").is_file()
    finally:
        dlg.close()
        app.processEvents()


def test_quality_ratchet_enforces_utf8_on_text_writes(tmp_path: Path) -> None:
    ratchet = _load_ratchet_module()
    fake_repo = tmp_path / "repo"
    pkg = fake_repo / "annolid" / "sample"
    pkg.mkdir(parents=True)

    sample_file = pkg / "io_cases.py"
    sample_file.write_text(
        "\n".join(
            [
                "import io",
                "def bad_writes(path, zf, zarr_mod, Image):",
                '    with open(path, "w") as f:',
                '        f.write("a")',
                '    with open(path, mode="a+") as f:',
                '        f.write("b")',
                '    with io.open(path, "x") as f:',
                '        f.write("c")',
                '    with path.open("w") as f:',
                '        f.write("d")',
                '    with path.open(mode="a+") as f:',
                '        f.write("e")',
                '    with open(path, "w", encoding="utf-8") as f:',
                '        f.write("ok")',
                '    with path.open("w", encoding="utf-8") as f:',
                '        f.write("ok")',
                '    with open(path, "wb") as f:',
                '        f.write(b"ok")',
                '    with path.open("wb") as f:',
                '        f.write(b"ok")',
                '    with zf.open("member", "w") as f:',
                '        f.write(b"ok")',
                '    zarr_mod.open(path, mode="w")',
                "    Image.open(path)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _, violations = ratchet.run_quality_ratchet(fake_repo)
    enc_violations = [v for v in violations if v.rule == "text_write_missing_encoding"]
    assert len(enc_violations) == 5
    assert [v.line for v in enc_violations] == [3, 5, 7, 9, 11]

    # Verify the live repository itself has zero violations.
    repo_root = Path(__file__).resolve().parents[1]
    files_checked, repo_violations = ratchet.run_quality_ratchet(repo_root)
    assert files_checked > 1000
    assert repo_violations == []


def test_quality_ratchet_enforces_text_reads_and_security_rules(tmp_path: Path) -> None:
    ratchet = _load_ratchet_module()
    fake_repo = tmp_path / "repo"
    pkg = fake_repo / "annolid" / "sample"
    pkg.mkdir(parents=True)

    sample_file = pkg / "security_cases.py"
    sample_file.write_text(
        "\n".join(
            [
                "import io, os, pickle, requests, subprocess, urllib.request, yaml",
                "def checks(path, dialog, zf, url):",
                "    with open(path) as f:",
                "        f.read()",
                '    with open(path, "r") as f:',
                "        f.read()",
                '    with path.open("rt") as f:',
                "        f.read()",
                "    path.read_text()",
                '    path.write_text("hi")',
                "    yaml.load('a: 1')",
                "    os.system('echo hi')",
                "    subprocess.run(['echo'], shell=True, timeout=5)",
                "    zf.extractall('/tmp/out')",
                "    pickle.loads(b'x')",
                "    urllib.request.urlopen(url)",
                "    requests.get(url)",
                "    # Safe forms must produce zero violations:",
                "    dialog.open()",
                '    with open(path, "r", encoding="utf-8") as f:',
                "        f.read()",
                '    path.read_text(encoding="utf-8")',
                '    path.write_text("hi", encoding="utf-8")',
                "    yaml.safe_load('a: 1')",
                "    yaml.load('a: 1', Loader=yaml.SafeLoader)",
                "    urllib.request.urlopen(url, timeout=5)",
                "    requests.get(url, timeout=5)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _, violations = ratchet.run_quality_ratchet(fake_repo)
    rules_by_line = [(v.line, v.rule) for v in violations]
    assert rules_by_line == [
        (3, "text_read_missing_encoding"),
        (5, "text_read_missing_encoding"),
        (7, "text_read_missing_encoding"),
        (9, "text_read_missing_encoding"),
        (10, "text_write_missing_encoding"),
        (11, "unsafe_yaml_load"),
        (12, "unsafe_os_system"),
        (13, "subprocess_shell_true"),
        (14, "unsafe_extractall"),
        (15, "unsafe_pickle_load"),
        (16, "network_missing_timeout"),
        (17, "network_missing_timeout"),
    ]


def test_load_zone_json_preserves_utf8_labels(tmp_path: Path) -> None:
    from annolid.utils.shapes import load_zone_json

    zone_file = tmp_path / "zones.json"
    zone_file.write_text(
        json.dumps({"zones": [{"label": "käfig_nord"}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    loaded = load_zone_json(str(zone_file))
    assert loaded["zones"][0]["label"] == "käfig_nord"
