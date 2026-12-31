"""Deterministic unit, CLI, security, and GUI regression tests for Annolid's Pretrained Model Zoo."""

from __future__ import annotations

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import threading
import urllib.parse

import pytest

from annolid.domain.model_zoo import ModelZooArtifact, ModelZooEntry
from annolid.services import model_zoo
from annolid.utils import model_assets

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def isolated_models_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True, exist_ok=True)
    models_dir = tmp_path / "models"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("ANNOLID_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    monkeypatch.setattr("annolid.utils.model_assets.Path.home", lambda: fake_home)
    return models_dir


# ---------------------------------------------------------------------------
# 1. Built-in catalog & path resolution
# ---------------------------------------------------------------------------


def test_builtin_catalog_integrity_and_assets_exist() -> None:
    entries = model_zoo.load_builtin_catalog()
    assert len(entries) >= 10

    seen_ids: set[str] = set()
    for entry in entries:
        assert entry.id not in seen_ids
        seen_ids.add(entry.id)
        assert entry.name
        assert entry.paradigm
        assert entry.task
        assert entry.backend
        assert entry.artifacts, f"Entry {entry.id} must declare at least one artifact"
        for art in entry.artifacts:
            assert art.file_name
            parsed = urllib.parse.urlparse(art.url)
            assert parsed.scheme in {"http", "https"} and parsed.hostname
        if entry.preview_image:
            preview = model_zoo.resolve_preview_image_path(entry)
            assert preview is not None and preview.is_file(), (
                f"Missing preview image for {entry.id}: {entry.preview_image}"
            )
        if entry.docs_path:
            assert (REPO_ROOT / entry.docs_path).is_file(), (
                f"Missing docs_path for {entry.id}: {entry.docs_path}"
            )

    ids = {e.id for e in entries}
    assert "open_field_holeboard_mouse_maskrcnn" in ids
    assert "cutie_sam3_bodyparts_vos" in ids
    assert "cutie_base_mega_vos" in ids


def test_pretrained_models_dir_precedence_and_path_resolution(
    isolated_models_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert model_assets.pretrained_models_dir() == isolated_models_env

    explicit = tmp_path / "explicit_models"
    assert model_assets.pretrained_models_dir(explicit) == explicit

    monkeypatch.delenv("ANNOLID_MODELS_DIR", raising=False)
    assert model_assets.pretrained_models_dir() == (
        Path(os.environ["HOME"]) / ".annolid" / "models"
    )

    # Restore env and verify resolve_existing_model_path discovers weights in models_dir
    monkeypatch.setenv("ANNOLID_MODELS_DIR", str(isolated_models_env))
    weight = isolated_models_env / "custom_mouse.pt"
    weight.parent.mkdir(parents=True, exist_ok=True)
    weight.write_bytes(b"weights")

    resolved = model_assets.resolve_existing_model_path("custom_mouse.pt")
    assert resolved == weight


def test_discover_local_models_handles_cards_and_dropins_and_ignores_partials(
    isolated_models_env: Path,
) -> None:
    isolated_models_env.mkdir(parents=True, exist_ok=True)
    # Drop-in file directly in models dir
    dropin = isolated_models_env / "open_field_mouse_yolo11s-seg.pt"
    dropin.write_bytes(b"pt-bytes")

    # Partial and hidden files must be ignored
    (isolated_models_env / "downloading.pt.part").write_bytes(b"partial")
    (isolated_models_env / ".hidden.pt").write_bytes(b"hidden")

    # Structured card directory
    card_dir = isolated_models_env / "rat_epm_pose"
    card_dir.mkdir(parents=True, exist_ok=True)
    (card_dir / "best.pt").write_bytes(b"pose-bytes")
    (card_dir / "model_card.json").write_text(
        json.dumps(
            {
                "id": "rat_epm_pose",
                "name": "Rat Elevated Plus Maze Pose",
                "paradigm": "Elevated Plus Maze",
                "species": ["rat"],
                "task": "pose_estimation",
                "backend": "yolo",
                "classes": ["nose", "neck", "tail_base"],
            }
        ),
        encoding="utf-8",
    )

    statuses = model_zoo.list_zoo_models(
        models_dir=isolated_models_env, installed_only=True
    )
    by_id = {st.entry.id: st for st in statuses}

    assert "rat_epm_pose" in by_id
    assert by_id["rat_epm_pose"].installed is True
    assert by_id["rat_epm_pose"].entry.origin == "local_card"
    assert by_id["rat_epm_pose"].entry.species == ("rat",)
    assert by_id["rat_epm_pose"].entry.classes == ("nose", "neck", "tail_base")

    dropin_matches = [st for st in statuses if st.entry.origin == "local_dropin"]
    assert len(dropin_matches) == 1
    assert dropin_matches[0].entry.backend == "yolo"
    assert dropin_matches[0].entry.task == "instance_segmentation"
    assert dropin_matches[0].primary_weight_path == dropin.resolve()


# ---------------------------------------------------------------------------
# 2. Safe download, checksum verification, cancellation, and security checks
# ---------------------------------------------------------------------------


def _make_fake_urlopen(payload: bytes):
    class _Resp(io.BytesIO):
        def __init__(self, data: bytes) -> None:
            super().__init__(data)
            self.headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()
            return False

    def _fake_urlopen(req, timeout=120):
        _ = (req, timeout)
        return _Resp(payload)

    return _fake_urlopen


def test_download_zoo_model_verifies_sha256_writes_card_and_reuses_cache(
    isolated_models_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"verified-zoo-checkpoint-payload"
    digest = sha256(payload).hexdigest()
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "models": [
                    {
                        "id": "demo_open_field",
                        "name": "Demo Open Field",
                        "paradigm": "Open Field",
                        "species": ["mouse"],
                        "task": "instance_segmentation",
                        "backend": "yolo",
                        "artifacts": [
                            {
                                "file_name": "demo_mouse.pt",
                                "url": "https://example.invalid/demo_mouse.pt",
                                "sha256": digest,
                                "source_type": "http",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    calls = {"count": 0}
    fake_open = _make_fake_urlopen(payload)

    def _counting_open(req, timeout=120):
        calls["count"] += 1
        return fake_open(req, timeout=timeout)

    monkeypatch.setattr("urllib.request.urlopen", _counting_open)

    progress_events: list[tuple[int, int | None, str]] = []
    res1 = model_zoo.download_zoo_model(
        "demo_open_field",
        models_dir=isolated_models_env,
        catalog_path=catalog_path,
        progress_callback=lambda d, t, m: progress_events.append((d, t, m)),
    )
    assert res1.verified is True
    assert res1.reused_existing is False
    assert calls["count"] == 1
    assert len(res1.files) == 1
    assert res1.files[0].read_bytes() == payload
    assert progress_events
    assert (res1.target_dir / "model_card.json").is_file()

    # Second download without force reuses verified cached weight
    res2 = model_zoo.download_zoo_model(
        "demo_open_field",
        models_dir=isolated_models_env,
        catalog_path=catalog_path,
    )
    assert res2.reused_existing is True
    assert res2.verified is True
    assert calls["count"] == 1


def test_download_zoo_model_rejects_checksum_mismatch_and_cleans_up(
    isolated_models_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog_path = tmp_path / "catalog_bad.json"
    catalog_path.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "bad_digest",
                        "name": "Bad Digest",
                        "paradigm": "Open Field",
                        "task": "instance_segmentation",
                        "backend": "yolo",
                        "artifacts": [
                            {
                                "file_name": "bad.pt",
                                "url": "https://example.invalid/bad.pt",
                                "sha256": "0" * 64,
                                "source_type": "http",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("urllib.request.urlopen", _make_fake_urlopen(b"corrupt"))

    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        model_zoo.download_zoo_model(
            "bad_digest",
            models_dir=isolated_models_env,
            catalog_path=catalog_path,
        )
    assert not (isolated_models_env / "bad_digest" / "bad.pt").exists()
    assert not (isolated_models_env / "bad_digest" / "bad.pt.part").exists()


def test_download_zoo_model_respects_cancellation_and_rejects_unsafe_paths(
    isolated_models_env: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        model_zoo.sanitize_entry_id("../escape")

    entry = ModelZooEntry(
        id="unsafe_test",
        name="Unsafe",
        paradigm="Test",
        task="instance_segmentation",
        backend="yolo",
        artifacts=(
            ModelZooArtifact(
                file_name="../../evil.pt",
                url="https://example.invalid/evil.pt",
            ),
        ),
    )
    catalog_path = tmp_path / "unsafe.json"
    catalog_path.write_text(json.dumps({"models": [entry.to_dict()]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe model filename"):
        model_zoo.download_zoo_model(
            "unsafe_test",
            models_dir=isolated_models_env,
            catalog_path=catalog_path,
        )

    # Pre-set stop_event aborts before downloading
    valid_catalog = tmp_path / "cancel.json"
    valid_catalog.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "cancel_me",
                        "name": "Cancel Me",
                        "paradigm": "Test",
                        "task": "instance_segmentation",
                        "backend": "yolo",
                        "artifacts": [
                            {
                                "file_name": "ok.pt",
                                "url": "https://example.invalid/ok.pt",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    stop = threading.Event()
    stop.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        model_zoo.download_zoo_model(
            "cancel_me",
            models_dir=isolated_models_env,
            stop_event=stop,
            catalog_path=valid_catalog,
        )


# ---------------------------------------------------------------------------
# 3. Install, export shareable bundle, remove, and CLI end-to-end
# ---------------------------------------------------------------------------


def test_install_export_and_remove_workflow_extracts_classes_from_yolo_run(
    isolated_models_env: Path, tmp_path: Path
) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = dataset_dir / "data.yaml"
    data_yaml.write_text(
        "names:\n  0: mouse\n  1: object\n  2: wall\n  3: corner\n",
        encoding="utf-8",
    )

    run_dir = tmp_path / "runs" / "yolo" / "open_field_run"
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)
    weight_file = run_dir / "weights" / "best.pt"
    weight_file.write_bytes(b"trained-yolo-open-field-weights")
    (run_dir / "args.yaml").write_text(
        f"data: {data_yaml}\ntask: segment\n", encoding="utf-8"
    )
    preview = tmp_path / "sample_frame.png"
    preview.write_bytes(b"\x89PNG\r\n\x1a\nfake-png")

    # Install directly from the training run directory
    installed = model_zoo.install_local_model(
        run_dir,
        entry_id="lab_open_field_mouse",
        name="Lab Open-Field Mouse YOLO11s-seg",
        paradigm="Open Field & Object Investigation",
        species="mouse",
        camera_view="top-down",
        preview_image=preview,
        models_dir=isolated_models_env,
    )
    assert installed.installed is True
    assert installed.entry.classes == ("mouse", "object", "wall", "corner")
    assert (
        installed.primary_weight_path
        == (isolated_models_env / "lab_open_field_mouse" / "best.pt").resolve()
    )
    assert (isolated_models_env / "lab_open_field_mouse" / "preview.png").is_file()

    # Export shareable bundle
    bundle_dir = tmp_path / "shareable_bundle"
    exported = model_zoo.export_model_bundle(
        run_dir,
        bundle_dir,
        entry_id="lab_open_field_mouse",
        name="Lab Open-Field Mouse YOLO11s-seg",
        paradigm="Open Field & Object Investigation",
        species="mouse",
        preview_image=preview,
    )
    assert Path(exported["model_card"]).is_file()
    assert Path(exported["readme"]).is_file()
    assert Path(exported["weight_path"]).is_file()
    card = json.loads(Path(exported["model_card"]).read_text(encoding="utf-8"))
    assert card["classes"] == ["mouse", "object", "wall", "corner"]
    assert (
        card["artifacts"][0]["sha256"] == sha256(weight_file.read_bytes()).hexdigest()
    )

    # Remove installed entry
    removed = model_zoo.remove_local_model(
        "lab_open_field_mouse", models_dir=isolated_models_env
    )
    assert removed["entry_id"] == "lab_open_field_mouse"
    assert not (isolated_models_env / "lab_open_field_mouse").exists()


def test_annolid_run_model_zoo_cli_subcommands(
    isolated_models_env: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from annolid.engine.cli import main as cli_main

    # Root help includes model-zoo
    assert cli_main(["--help"]) == 0
    assert "model-zoo" in capsys.readouterr().out

    # dir --create --json
    assert cli_main(["model-zoo", "dir", "--create", "--json"]) == 0
    dir_out = json.loads(capsys.readouterr().out)
    assert Path(dir_out["models_dir"]) == isolated_models_env
    assert isolated_models_env.is_dir()

    # list filtered by species & paradigm
    assert (
        cli_main(
            [
                "model-zoo",
                "list",
                "--species",
                "mouse",
                "--paradigm",
                "open field",
                "--json",
            ]
        )
        == 0
    )
    rows = json.loads(capsys.readouterr().out)
    assert any(r["id"] == "open_field_holeboard_mouse_maskrcnn" for r in rows)

    # info
    assert cli_main(["model-zoo", "info", "cutie_sam3_bodyparts_vos", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["id"] == "cutie_sam3_bodyparts_vos"
    assert "commands" in info

    # install -> list --installed -> export -> remove
    weight = tmp_path / "mouse_custom_yolo11s-seg.pt"
    weight.write_bytes(b"cli-yolo-weights")
    assert (
        cli_main(
            [
                "model-zoo",
                "install",
                str(weight),
                "--id",
                "cli_mouse_seg",
                "--name",
                "CLI Mouse Seg",
                "--paradigm",
                "Open Field",
                "--classes",
                "mouse,arena",
                "--json",
            ]
        )
        == 0
    )
    inst_payload = json.loads(capsys.readouterr().out)
    assert inst_payload["id"] == "cli_mouse_seg"
    assert inst_payload["installed"] is True

    bundle_out = tmp_path / "cli_bundle"
    assert (
        cli_main(
            [
                "model-zoo",
                "export",
                str(weight),
                "--output",
                str(bundle_out),
                "--name",
                "CLI Mouse Seg",
                "--no-weights",
                "--json",
            ]
        )
        == 0
    )
    exp_payload = json.loads(capsys.readouterr().out)
    assert exp_payload["weight_path"] is None
    assert Path(exp_payload["model_card"]).is_file()
    assert Path(exp_payload["readme"]).is_file()

    assert cli_main(["model-zoo", "remove", "cli_mouse_seg", "--json"]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert not (isolated_models_env / "cli_mouse_seg").exists()

    # Unknown id exits non-zero
    assert cli_main(["model-zoo", "info", "does_not_exist"]) == 1


# ---------------------------------------------------------------------------
# 4. GUI dialog and discovery integration (headless offscreen Qt)
# ---------------------------------------------------------------------------


def test_model_zoo_dialog_filters_and_emits_actions(
    isolated_models_env: Path, tmp_path: Path
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    from annolid.gui.widgets.model_zoo_dialog import ModelZooDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    weight = tmp_path / "open_field_yolo11s-seg.pt"
    weight.write_bytes(b"gui-test-weights")
    model_zoo.install_local_model(
        weight,
        entry_id="gui_open_field_yolo",
        name="GUI Open-Field Mouse YOLO",
        paradigm="Open Field & Object Investigation",
        species="mouse",
        backend="yolo",
        classes="mouse,object",
        models_dir=isolated_models_env,
    )

    dlg = ModelZooDialog(models_dir=isolated_models_env)
    try:
        assert dlg.tree.topLevelItemCount() >= 2

        # Filter to installed only (exercises PySide6-safe isChecked())
        dlg.installed_only_cb.setChecked(True)
        dlg._apply_filters(select_id="gui_open_field_yolo")
        assert dlg._selected_entry_id() == "gui_open_field_yolo"
        assert dlg.use_toolbar_btn.isEnabled() is True
        assert dlg.run_inference_btn.isEnabled() is True
        assert dlg.finetune_btn.isEnabled() is True
        assert dlg.remove_local_btn.isEnabled() is True

        use_events: list[tuple[str, str]] = []
        infer_events: list[str] = []
        ft_events: list[tuple[str, str]] = []
        dlg.useModelRequested.connect(lambda p, n: use_events.append((p, n)))
        dlg.runInferenceRequested.connect(lambda p: infer_events.append(p))
        dlg.fineTuneRequested.connect(lambda p, b: ft_events.append((p, b)))

        dlg.use_toolbar_btn.click()
        dlg.run_inference_btn.click()
        dlg.finetune_btn.click()

        expected_path = str(
            (isolated_models_env / "gui_open_field_yolo" / weight.name).resolve()
        )
        assert use_events == [(expected_path, "GUI Open-Field Mouse YOLO")]
        assert infer_events == [expected_path]
        assert ft_events == [(expected_path, "yolo")]
    finally:
        dlg.close()


def test_gui_model_manager_and_wizards_discover_installed_model_zoo(
    isolated_models_env: Path, tmp_path: Path
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtCore, QtWidgets

    from annolid.gui.model_manager import AIModelManager, RECOMMENDED_AI_MODEL_NAMES
    from annolid.gui.widgets.inference_wizard import InferenceWizard
    from annolid.gui.widgets.training_wizard import TrainingWizard

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    yolo_weight = tmp_path / "open_field_mouse.pt"
    yolo_weight.write_bytes(b"yolo-zoo-ckpt")
    installed = model_zoo.install_local_model(
        yolo_weight,
        entry_id="zoo_mouse_yolo",
        name="Zoo Mouse YOLO",
        paradigm="Open Field",
        species="mouse",
        backend="yolo",
        models_dir=isolated_models_env,
    )
    installed_path = str(installed.primary_weight_path)

    # 1. AIModelManager puts installed Model Zoo entries in catalog & custom_model_names
    #    without bloating the compact top-level toolbar dropdown.
    settings = QtCore.QSettings(
        str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat
    )
    parent = QtWidgets.QWidget()
    combo = QtWidgets.QComboBox(parent)
    mgr = AIModelManager(
        parent=parent,
        combo=combo,
        settings=settings,
        base_config={"ai": {"default": "Cutie"}},
        canvas_getter=lambda: None,
    )
    mgr.initialize()
    visible = [combo.itemText(i) for i in range(combo.count())]
    assert len(visible) <= len(RECOMMENDED_AI_MODEL_NAMES) + 2
    assert "Model Zoo: Zoo Mouse YOLO" in mgr.custom_model_names
    catalog_entries = mgr._catalog_entries()
    assert any(
        name == "Model Zoo: Zoo Mouse YOLO" and group == "Pretrained Model Zoo"
        for name, group, _cfg in catalog_entries
    )

    # 2. TrainingWizard prefill from Model Zoo selects checkpoint & small_dataset preset
    tw = TrainingWizard(
        initial_weights=installed_path,
        initial_backend="yolo",
    )
    try:
        assert tw.select_backend_page.get_backend() == "yolo"
        assert (
            tw.configure_params_page.yolo_weights_combo.currentData() == installed_path
        )
        assert (
            tw.configure_params_page.yolo_train_preset_combo.currentData()
            == "small_dataset"
        )
    finally:
        tw.close()

    # 3. TrainingWizard maps detectron2 -> maskrcnn
    tw_d2 = TrainingWizard(initial_backend="detectron2")
    try:
        assert tw_d2.select_backend_page.get_backend() == "maskrcnn"
    finally:
        tw_d2.close()

    # 4. InferenceWizard includes Model Zoo YOLO weights in quick-pick and auto-selects Detectron2 for .pth
    d2_weight = tmp_path / "model_final.pth"
    d2_weight.write_bytes(b"d2-weights")
    iw = InferenceWizard(model_path=str(d2_weight))
    try:
        assert iw.select_model_page.get_model_type() == "detectron2"
        quick_values = [
            str(iw.select_model_page.yolo_quick_combo.itemData(i) or "")
            for i in range(iw.select_model_page.yolo_quick_combo.count())
        ]
        assert installed_path in quick_values
    finally:
        iw.close()


def test_model_zoo_modules_import_cleanly_without_optional_extras() -> None:
    import subprocess
    import sys
    import textwrap

    probe = textwrap.dedent(
        """
        import importlib, importlib.abc, sys

        BLOCKED = {
            "torch", "torchvision", "ultralytics", "pandas", "matplotlib",
            "scipy", "sklearn", "gdown", "onnxruntime", "huggingface_hub",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in BLOCKED:
                    raise ModuleNotFoundError(fullname, name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        for mod in (
            "annolid.domain.model_zoo",
            "annolid.services.model_zoo",
            "annolid.services.model_zoo_cli",
            "annolid.gui.widgets.model_zoo_dialog",
        ):
            importlib.import_module(mod)
        print("MODEL_ZOO_LEAN_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "MODEL_ZOO_LEAN_OK" in proc.stdout


def test_list_zoo_models_tolerates_unreadable_probe_paths(
    isolated_models_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_is_file = Path.is_file

    def _flaky_is_file(self: Path) -> bool:
        if "downloads" in self.parts:
            raise PermissionError(f"Operation not permitted: {self}")
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", _flaky_is_file)
    statuses = model_zoo.list_zoo_models(models_dir=isolated_models_env)
    assert len(statuses) >= 10


def test_dreamlite2_onnx_model_zoo_discovery_and_local_path_download(
    isolated_models_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.image_editing.dreamlite2.onnx_export import (
        is_complete_dreamlite2_onnx_dir,
    )

    # 1. Pre-existing onnx_hub bundle under models_dir/dreamlite2-mobile-onnx-int8
    #    is detected by Model Zoo (including .json/.jinja declared artifacts).
    hub_dir = isolated_models_env / "dreamlite2-mobile-onnx-int8"
    (hub_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
    (hub_dir / "onnx_manifest.json").write_text(
        json.dumps({"variant": "mobile", "precision": "int8"}), encoding="utf-8"
    )
    for rel in (
        "vae_encoder.onnx",
        "vae_decoder.onnx",
        "transformer_down.onnx",
        "transformer_core.onnx",
        "text_encoder.onnx",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/chat_template.jinja",
    ):
        (hub_dir / rel).write_bytes(b"stub")

    status = model_zoo.get_zoo_model(
        "dreamlite2_mobile_onnx_int8", models_dir=isolated_models_env
    )
    assert status.installed is True
    assert status.missing_files == ()
    assert len(status.local_paths) == 9

    # 2. Fresh Model Zoo download writes clean local_path layout usable by DreamLite2 ONNX.
    import shutil

    shutil.rmtree(hub_dir)
    manifest_bytes = json.dumps({"variant": "mobile", "precision": "int8"}).encode(
        "utf-8"
    )

    def _fake_open(req, timeout=120):
        url = getattr(req, "full_url", str(req))
        payload = manifest_bytes if url.endswith("onnx_manifest.json") else b"onnx-stub"
        return _make_fake_urlopen(payload)(req, timeout=timeout)

    monkeypatch.setattr("urllib.request.urlopen", _fake_open)
    res = model_zoo.download_zoo_model(
        "dreamlite2_mobile_onnx_int8",
        models_dir=isolated_models_env,
        verify_checksum=False,
    )
    assert is_complete_dreamlite2_onnx_dir(res.target_dir, variant="mobile")
    assert (res.target_dir / "tokenizer" / "tokenizer.json").is_file()
    assert (res.target_dir / "tokenizer" / "chat_template.jinja").is_file()
    post_status = model_zoo.get_zoo_model(
        "dreamlite2_mobile_onnx_int8", models_dir=isolated_models_env
    )
    assert post_status.installed is True
