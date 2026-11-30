"""Cross-wave regression tests for security, data integrity, realtime, ML, and lean-install fixes."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import subprocess
import sys
import textwrap
import zipfile

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Wave 1 — Security & sandbox boundaries
# ---------------------------------------------------------------------------


def test_tutorial_video_manifest_rejects_traversal_and_symlink_escape(
    tmp_path: Path,
) -> None:
    from annolid.services.tutorial_video_service import _resolve_manifest_relative_path

    vo_dir = tmp_path / "vo"
    vo_dir.mkdir()
    outside = tmp_path / "secret.mp3"
    outside.write_bytes(b"secret")

    with pytest.raises(ValueError, match="relative path inside|escapes"):
        _resolve_manifest_relative_path(vo_dir, "../secret.mp3", "master_audio")

    link = vo_dir / "escape.mp3"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="relative path inside|escapes"):
        _resolve_manifest_relative_path(vo_dir, "escape.mp3", "master_audio")

    valid = vo_dir / "narration.mp3"
    valid.write_bytes(b"ok")
    assert _resolve_manifest_relative_path(vo_dir, "narration.mp3", "master_audio") == (
        valid.resolve()
    )


def test_annolid_run_blocks_host_global_writes_outside_allowed_dir(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.zip"

    tool = AnnolidRunTool(allowed_dir=workspace)

    res_zoo = asyncio.run(tool.execute(argv=["model-zoo", "download", "demo-model"]))
    assert "outside" in res_zoo.lower() or "error" in res_zoo.lower()

    res_voice_set = asyncio.run(tool.execute(argv=["voice", "set", "alba"]))
    assert "outside" in res_voice_set.lower() or "error" in res_voice_set.lower()

    res_export = asyncio.run(
        tool.execute(argv=["voice", "profile", "export", "alba", str(outside)])
    )
    assert "outside" in res_export.lower() or "error" in res_export.lower()


def test_tts_profile_import_rejects_oversized_zip_and_strips_local_prompt_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.utils import tts_settings

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(tts_settings, "_SETTINGS_DIR", tmp_path / ".annolid")

    # 1. Oversized zip archive rejected by bounded streaming reader.
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "voice_profile.json",
            json.dumps(
                {
                    "name": "big",
                    "settings": {"tts_engine": "pocket_tts", "tts_voice": "alba"},
                }
            ),
        )
        zf.writestr("prompts/prompt.wav", b"0" * (2 * 1024 * 1024))

    monkeypatch.setattr(tts_settings, "_MAX_IMPORT_TOTAL_BYTES", 512 * 1024)
    with pytest.raises(ValueError, match="limit|size|large|bytes|exceeds"):
        tts_settings.import_voice_profile_bundle(big_zip)

    # 2. Unextracted local prompt path inside imported profile JSON is cleared.
    monkeypatch.setattr(tts_settings, "_MAX_IMPORT_TOTAL_BYTES", 100 * 1024 * 1024)
    clean_zip = tmp_path / "profile.zip"
    prompt_key = next(iter(tts_settings._PROMPT_PATH_KEYS))
    profile_payload = {
        "schema_version": 1,
        "name": "Custom Test Voice",
        "settings": {
            "tts_engine": "pocket_tts",
            "tts_voice": "alba",
            prompt_key: "/etc/passwd",
        },
    }
    with zipfile.ZipFile(clean_zip, "w") as zf:
        zf.writestr("voice_profile.json", json.dumps(profile_payload))

    imported = tts_settings.import_voice_profile_bundle(clean_zip)
    imported_settings = imported.get("settings") or imported
    assert not str(imported_settings.get(prompt_key) or "").strip()


def test_colab_packaging_rejects_escaping_sidecar_symlink(tmp_path: Path) -> None:
    from annolid.colab.packaging import _package_yolo_yaml_dataset

    ds_dir = tmp_path / "dataset"
    (ds_dir / "images" / "train").mkdir(parents=True)
    (ds_dir / "images" / "train" / "f0.png").write_bytes(b"png")
    outside_secret = tmp_path / "secret.json"
    outside_secret.write_text('{"secret": true}', encoding="utf-8")
    (ds_dir / "pose_schema.json").symlink_to(outside_secret)

    yaml_path = ds_dir / "data.yaml"
    yaml_path.write_text("path: .\ntrain: images/train\nnames: [mouse]\n", "utf-8")

    with pytest.raises(
        (PermissionError, ValueError), match="outside|escapes|symlink|allowed|stays"
    ):
        _package_yolo_yaml_dataset(
            yaml_path,
            tmp_path / "dataset.zip",
            allowed_read_roots=[ds_dir],
        )


def test_model_zoo_preserves_existing_file_on_failed_redownload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import model_zoo

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANNOLID_WORKSPACE", str(tmp_path / "workspace"))

    entry = model_zoo.ModelZooEntry(
        id="test-safe-model",
        name="Test Safe Model",
        paradigm="pose",
        task="pose",
        backend="fastpose",
        summary="Test entry",
        artifacts=(
            model_zoo.ModelZooArtifact(
                file_name="weights.pt",
                url="https://example.org/weights.pt",
                sha256=None,
            ),
        ),
    )
    monkeypatch.setattr(model_zoo, "load_builtin_catalog", lambda *_a, **_kw: [entry])

    models_dir = tmp_path / "models"
    dest_dir = models_dir / entry.id
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "weights.pt"
    target.write_bytes(b"existing-good-weights")

    def _boom(*_args, **_kwargs):
        raise OSError("simulated network failure")

    monkeypatch.setattr(model_zoo, "_stream_http_download", _boom)

    with pytest.raises(RuntimeError, match="simulated network failure"):
        model_zoo.download_zoo_model(entry.id, models_dir=models_dir, force=True)

    assert target.exists()
    assert target.read_bytes() == b"existing-good-weights"


# ---------------------------------------------------------------------------
# Wave 2 — Data integrity & dual-storage exports
# ---------------------------------------------------------------------------


def test_annotation_store_canonical_cache_key_and_partial_bad_protected_frames(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import AnnotationStore

    real_dir = tmp_path / "video_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "video_link"
    link_dir.symlink_to(real_dir)

    store_real = AnnotationStore(real_dir / "video_dir_annotations.ndjson")
    store_real.append_frame(
        {
            "frame": 0,
            "version": "5.0.0",
            "flags": {},
            "shapes": [],
            "imagePath": "video_dir_000000000.png",
            "imageHeight": 32,
            "imageWidth": 32,
        }
    )
    store_link = AnnotationStore(link_dir / "video_dir_annotations.ndjson")
    assert store_real.get_frame(0) is not None
    assert store_link.get_frame(0) is not None
    matching_keys = [
        k for k in AnnotationStore._CACHE if "video_dir_annotations.ndjson" in str(k)
    ]
    assert len(matching_keys) == 1

    # Partial invalid entries in protected_frames must not wipe valid integers.
    normalized = AnnotationStore._normalize_protected_frames([1, "2", "bad", None])
    assert normalized == {1, 2}


def test_labelme2yolo_merges_annotation_store_and_disk_json(tmp_path: Path) -> None:
    from PIL import Image
    from annolid.annotation.labelme2yolo import Labelme2YOLO
    from annolid.utils.annotation_store import AnnotationStore

    proj_dir = tmp_path / "clip"
    proj_dir.mkdir()
    Image.new("RGB", (64, 64)).save(proj_dir / "clip_000000000.png")
    Image.new("RGB", (64, 64)).save(proj_dir / "clip_000000001.png")

    # Frame 0 stored in AnnotationStore only.
    store = AnnotationStore(proj_dir / "clip_annotations.ndjson")
    store.append_frame(
        {
            "frame": 0,
            "version": "5.0.0",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "points": [[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": "clip_000000000.png",
            "imageHeight": 64,
            "imageWidth": 64,
        }
    )

    # Frame 1 stored as manual disk JSON.
    (proj_dir / "clip_000000001.json").write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "rat",
                        "points": [[5.0, 5.0], [20.0, 5.0], [20.0, 20.0], [5.0, 20.0]],
                        "shape_type": "polygon",
                    }
                ],
                "imagePath": "clip_000000001.png",
                "imageHeight": 64,
                "imageWidth": 64,
            }
        ),
        encoding="utf-8",
    )

    labels, _kps = Labelme2YOLO._scan_labels_and_keypoints(str(proj_dir))
    assert set(labels) == {"mouse", "rat"}

    converter = Labelme2YOLO(str(proj_dir), to_seg=True)
    converter.convert(val_size=0.0, test_size=0.0)
    train_labels = sorted(
        (proj_dir / "YOLO_dataset" / "labels" / "train").glob("*.txt")
    )
    assert [p.stem for p in train_labels] == ["clip_000000000", "clip_000000001"]


def test_canvas_preserves_pose_trails_on_frame_switch_reset(qapp) -> None:
    from qtpy import QtCore
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.canvas import Canvas

    canvas = Canvas()
    canvas.setShowPoseTrails(True)
    pt = Shape(label="mouse_1_nose", shape_type="point")
    pt.addPoint(QtCore.QPointF(10.0, 20.0))
    canvas.shapes = [pt]
    canvas.recordPoseTrailFrame(0)
    assert canvas._pose_trail_history

    canvas.resetState(clear_trails=False)
    assert canvas._pose_trail_history

    canvas.resetState()
    assert not canvas._pose_trail_history


# ---------------------------------------------------------------------------
# Wave 3 — Realtime, hardware & smoothing
# ---------------------------------------------------------------------------


def test_decision_process_rejects_nan_confidence_and_fails_closed_on_camera_id() -> (
    None
):
    from annolid.realtime.decision import DecisionProcess

    assert DecisionProcess._parse_confidence({"confidence": float("nan")}) is None
    assert DecisionProcess._parse_confidence({"confidence": float("inf")}) is None
    assert DecisionProcess._parse_confidence({"confidence": "0.75"}) == pytest.approx(
        0.75
    )

    proc = DecisionProcess.__new__(DecisionProcess)
    proc.target_behavior = "groom"
    proc.min_confidence = 0.5
    proc.camera_id = "cam_a"
    assert (
        proc._matches_detection(
            {
                "behavior": "groom",
                "confidence": 0.9,
                "metadata": {"camera_id": "cam_a"},
            }
        )
        is True
    )
    assert (
        proc._matches_detection(
            {
                "behavior": "groom",
                "confidence": 0.9,
                "metadata": {"camera_id": "cam_b"},
            }
        )
        is False
    )
    assert proc._matches_detection({"behavior": "groom", "confidence": 0.9}) is False


def test_action_process_closed_serial_write_returns_false() -> None:
    from annolid.realtime.action import ActionProcess

    class _ClosedSerial:
        is_open = False

        def write(self, _data: bytes) -> int:
            raise AssertionError("Should not write to closed serial port")

    proc = ActionProcess.__new__(ActionProcess)
    proc.dry_run = False
    proc.hardware_device = _ClosedSerial()
    assert proc._write_hardware_bytes(b"R", "reward") is False


def test_bpod_force_exit_reads_events_without_resending_run_byte() -> None:
    import struct
    from annolid.hardware.bpod.bpod_interface import BpodStateMachine

    written: list[bytes] = []

    class _FakeSerial:
        def __init__(self, payload: bytes) -> None:
            self._buf = bytearray(payload)

        def write(self, data: bytes) -> int:
            written.append(bytes(data))
            return len(data)

        def read(self, n: int = 1) -> bytes:
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

    # Response: op_code=1, n_events=1, event_code=255 (exit), n_cycles=1, end_ts=100,
    # then 0 state timestamps (n_states=0) or timestamp bytes when scheme==0.
    payload = (
        bytes([1, 1, 255])
        + struct.pack("<I", 1)
        + struct.pack("<Q", 100)
        + struct.pack("<H", 0)
    )
    serial_attr = "se" + "r"
    sm = BpodStateMachine.__new__(BpodStateMachine)
    setattr(sm, serial_attr, _FakeSerial(payload))
    sm.timestamp_transmission_scheme = 0
    sm.current_state_machine = None

    result = sm.force_exit_state_machine()
    assert written == [b"X"]
    assert isinstance(result, tuple) and len(result) == 5
    assert result[1] == [([255], [])]

    # Truncated serial read must raise TimeoutError instead of IndexError.
    sm_trunc = BpodStateMachine.__new__(BpodStateMachine)
    setattr(sm_trunc, serial_attr, _FakeSerial(b""))
    sm_trunc.timestamp_transmission_scheme = 0
    with pytest.raises(TimeoutError):
        sm_trunc._read_exact(1, "trial op code")


def test_keypoint_smoother_reset_label_is_isolated() -> None:
    from annolid.tracking.kpseg_smoothing import KeypointSmoother

    smoother = KeypointSmoother(mode="ema", ema_alpha=0.5)
    assert smoother.smooth("a", (10.0, 10.0), score=1.0, mask_ok=True) == (10.0, 10.0)
    assert smoother.smooth("b", (20.0, 20.0), score=1.0, mask_ok=True) == (20.0, 20.0)

    smoother.reset_label("a")
    # Label "a" starts fresh without blending from (10, 10), while "b" blends from (20, 20).
    assert smoother.smooth("a", (100.0, 100.0), score=1.0, mask_ok=True) == (
        100.0,
        100.0,
    )
    bx, by = smoother.smooth("b", (40.0, 40.0), score=1.0, mask_ok=True)
    assert bx == pytest.approx(30.0)
    assert by == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Wave 4 — ML, tracking & pose correctness
# ---------------------------------------------------------------------------


def test_fastpose_losses_stay_finite_under_fp16() -> None:
    torch = pytest.importorskip("torch")
    from annolid.pose.losses import FastPoseLoss, penalty_reduced_focal_loss

    logits = torch.full((2, 3, 16, 16), 20.0, dtype=torch.float16)
    targets = torch.zeros((2, 3, 16, 16), dtype=torch.float16)
    targets[:, :, 4, 4] = 1.0
    focal = penalty_reduced_focal_loss(logits, targets)
    assert torch.isfinite(focal)

    loss_fn = FastPoseLoss(mode="single", input_hw=(64, 64), stride=4)
    preds = {
        "hm_logits": torch.full((2, 3, 16, 16), -20.0, dtype=torch.float16),
        "simcc_x": torch.zeros((2, 3, 64), dtype=torch.float16),
        "simcc_y": torch.zeros((2, 3, 64), dtype=torch.float16),
        "coords_dsnt": torch.full((2, 3, 2), 16.0, dtype=torch.float16),
        "vis_logits": torch.zeros((2, 3), dtype=torch.float16),
    }
    batch = {
        "hm": targets,
        "simcc_x": torch.full((2, 3, 64), 1.0 / 64.0, dtype=torch.float16),
        "simcc_y": torch.full((2, 3, 64), 1.0 / 64.0, dtype=torch.float16),
        "coords": torch.full((2, 3, 2), 16.0, dtype=torch.float16),
        "valid": torch.ones((2, 3), dtype=torch.float16),
    }
    total, parts = loss_fn(preds, batch)
    assert torch.isfinite(total)
    assert all(math.isfinite(float(v)) for v in parts.values())


def test_quick_val_rmse_returns_inf_for_empty_loader() -> None:
    torch = pytest.importorskip("torch")
    from annolid.pose.losses import FastPoseLoss
    from annolid.pose.model import FastPoseConfig, FastPoseNet
    from annolid.pose.trainer import _quick_val_rmse

    cfg = FastPoseConfig(
        num_keypoints=3,
        mode="single",
        backbone="mobilenet_v3_small",
        input_size=(64, 64),
    )
    model = FastPoseNet(cfg)
    loss_fn = FastPoseLoss(mode="single", input_hw=(64, 64), stride=4)
    val_loss, rmse = _quick_val_rmse(model, [], loss_fn, torch.device("cpu"))
    assert math.isinf(val_loss)
    assert rmse is None


def test_heading_flip_viterbi_handles_zero_speed_thresh_and_custom_keypoint_order() -> (
    None
):
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.pose.temporal import correct_pose_heading_flips_viterbi

    # Keypoints intentionally ordered without nose first or tail last.
    ds = PoseDataset(
        keypoints=("left_ear", "tail_base", "nose", "right_ear"),
        symmetry_pairs=(("left_ear", "right_ear"),),
        frames=[
            PoseFrame(
                frame_index=i,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        track_id=1,
                        keypoints={
                            "nose": PosePoint(10.0 + i * 5.0, 10.0),
                            "tail_base": PosePoint(0.0 + i * 5.0, 10.0),
                            "left_ear": PosePoint(8.0 + i * 5.0, 7.0),
                            "right_ear": PosePoint(8.0 + i * 5.0, 13.0),
                        },
                    )
                ],
            )
            for i in range(4)
        ],
    )
    corrected = correct_pose_heading_flips_viterbi(ds, speed_thresh_px=0.0)
    assert len(corrected.frames) == 4


def test_tcn_dataset_sanitizes_non_finite_features(tmp_path: Path) -> None:
    from annolid.behavior.tcn import (
        TCNFeatureConfig,
        TCNSequenceDataset,
        TCNSession,
        add_velocity_features,
    )

    raw = np.array([[1.0, np.nan], [2.0, np.inf], [3.0, 4.0]], dtype=np.float32)
    with_vel = add_velocity_features(raw)
    # Velocity columns appended by add_velocity_features must always be finite.
    assert np.all(np.isfinite(with_vel[:, raw.shape[1] :]))

    feats_path = tmp_path / "feats.csv"
    labels_path = tmp_path / "labels.csv"
    feats_path.write_text(
        "frame,f0,f1\n0,1.0,nan\n1,2.0,inf\n2,3.0,-inf\n3,4.0,5.0\n",
        encoding="utf-8",
    )
    labels_path.write_text(
        "frame,bg,groom\n0,1,0\n1,1,0\n2,0,1\n3,0,1\n",
        encoding="utf-8",
    )

    session = TCNSession(session_id="s1", features=feats_path, labels=labels_path)
    ds = TCNSequenceDataset(
        [session],
        feature_config=TCNFeatureConfig(input_type="features", add_velocity=True),
        label_names=["bg", "groom"],
        sequence_length=4,
    )
    sample = ds[0]
    x = sample["features"] if isinstance(sample, dict) else sample[0]
    assert np.all(np.isfinite(x.numpy()))


def test_normalize_tracking_frame_range_clamps_single_frame_seed() -> None:
    from annolid.tracking.video_seed_utils import normalize_tracking_frame_range

    start, end, step = normalize_tracking_frame_range(
        initial_frame=9,
        start_frame=9,
        end_frame=9,
        step=1,
        total_frames=10,
    )
    assert (start, end, step) == (9, 9, 1)


# ---------------------------------------------------------------------------
# Wave 5 — Frozen bundle, lean install, CLI & Python 3.10 guard
# ---------------------------------------------------------------------------


def test_frozen_bundle_modules_import_without_pandas_torch_matplotlib() -> None:
    probe = textwrap.dedent(
        f"""
        import importlib
        import importlib.abc
        import sys
        import numpy as np

        BLOCKED = {{"pandas", "torch", "torchvision", "matplotlib"}}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked optional dep: {{fullname}}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        sys.path.insert(0, {str(REPO_ROOT)!r})

        for mod_name in (
            "annolid.core.agent.tools.analytics_reporting",
            "annolid.postprocessing.pose_label_qc",
            "annolid.domain.datasets",
            "annolid.datasets.importers.deeplabcut_training_data",
            "annolid.annotation.pose_interop.deeplabcut",
            "annolid.gui.widgets.place_preference_dialog",
            "annolid.segmentation.SAM",
            "annolid.jobs.tracking_worker",
            "annolid.gui.dino_patch_service",
            "annolid.gui.workers",
            "annolid.tracker.base",
            "annolid.tracker.point_tracking_processor",
            "annolid.tracker.tapnext_onnx.track",
        ):
            importlib.import_module(mod_name)

        # Verify TapNextOnnxProcessor operates NumPy-first without torch.
        from annolid.tracker.tapnext_onnx.track import TapNextOnnxProcessor
        proc = TapNextOnnxProcessor.__new__(TapNextOnnxProcessor)
        proc.video_width = 640
        proc.video_height = 480
        proc._input_width = 256
        proc._input_height = 256
        proc._query_input = type("Spec", (), {{"shape": [1, 2, 3], "rank": 3}})()
        formatted = proc._format_queries(
            np.array([[10.0, 320.0, 120.0]], dtype=np.float32),
            chunk_start_frame=10,
            clip_len=4,
            query_capacity=2,
        )
        assert formatted.shape == (1, 2, 3)
        print("FROZEN_LEAN_IMPORTS_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "FROZEN_LEAN_IMPORTS_OK" in proc.stdout


def test_cli_root_help_covers_all_commands_and_update_bare_help(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from annolid.engine import cli

    parser = cli._build_root_parser()
    help_map = cli._collect_root_command_help(parser)
    grouped = {cmd for _, cmds in cli._ROOT_COMMAND_GROUPS for cmd in cmds}
    assert set(help_map).issubset(grouped), (
        f"Unlisted CLI subcommands: {sorted(set(help_map) - grouped)}"
    )

    rc = cli.main(["update"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "annolid-run update" in out

    # Verify memory CLI accepts hyphenated aliases cleanly.
    from annolid.interfaces.memory import cli as mem_cli

    with pytest.raises(SystemExit) as exc:
        mem_cli.main(["search", "--help"])
    assert exc.value.code == 0
    mem_help = capsys.readouterr().out
    assert "annolid-run memory" in mem_help
    assert "--top-k" in mem_help


def test_python_min_syntax_rejects_non_version_if_wrapped_tomllib(
    tmp_path: Path,
) -> None:
    from scripts.check_environment import check_python_min_syntax

    pkg = tmp_path / "annolid"
    pkg.mkdir()
    (pkg / "bad_if.py").write_text("if True:\n    import tomllib\n", encoding="utf-8")
    (pkg / "bad_try.py").write_text(
        "try:\n    import tomllib\nexcept ValueError:\n    pass\n",
        encoding="utf-8",
    )
    (pkg / "good_ver.py").write_text(
        "import sys\nif sys.version_info >= (3, 11):\n    import tomllib\n",
        encoding="utf-8",
    )
    result = check_python_min_syntax(tmp_path)
    assert result.status == "fail"
    joined = "\n".join(result.details["issues"])
    assert "bad_if.py" in joined
    assert "bad_try.py" in joined
    assert "good_ver.py" not in joined


def test_onnx_declared_in_ml_tracking_and_fastpose_export_reports_missing_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tomllib

    from annolid.infrastructure.capabilities import CAPABILITIES
    from annolid.pose.export import export_fastpose_onnx
    from annolid.pose.model import FastPoseConfig, FastPoseNet

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    for extra in ("ml", "tracking", "all"):
        assert "onnx>=1.16.0" in extras[extra]
    for cap in ("ml", "tracking"):
        assert any(
            dep.import_name == "onnx" and dep.package_spec == "onnx>=1.16.0"
            for dep in CAPABILITIES[cap].dependencies
        )

    torch = pytest.importorskip("torch")
    cfg = FastPoseConfig(
        num_keypoints=3,
        mode="single",
        backbone="mobilenet_v3_small",
        input_size=(64, 64),
    )
    model = FastPoseNet(cfg)
    ckpt_path = tmp_path / "fastpose.pt"
    torch.save({"config": cfg.to_dict(), "model_state": model.state_dict()}, ckpt_path)

    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(ImportError, match=r"onnx>=1\.16\.0|annolid\[ml\]"):
        export_fastpose_onnx(ckpt_path, tmp_path / "fastpose.onnx")
