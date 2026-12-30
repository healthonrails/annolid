"""Regression & feature tests for Wave 11 hardening and flagship usability features."""

from __future__ import annotations

import asyncio
import csv
import json
import os
from pathlib import Path
import pickle
import re
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 1. Security & Integrity Hardening
# ---------------------------------------------------------------------------


def test_safe_torch_load_blocks_del_descriptors_blocked_modules_and_nonglobal_newobj() -> (
    None
):
    from annolid.utils import safe_torch_load as stl

    for mod in ("logging", "sqlite3", "tarfile", "zipfile"):
        assert mod in stl._BLOCKED_PICKLE_ROOT_MODULES
        with pytest.raises(pickle.UnpicklingError, match="Blocked dangerous pickle"):
            stl._assert_safe_pickle_reference(mod, "Thing")

    class _WithDel:
        def __del__(self) -> None:
            pass

    with pytest.raises(pickle.UnpicklingError, match="__del__"):
        stl._assert_inert_data_class(_WithDel, "pkg._WithDel")

    class _EvilDescriptor:
        def __get__(self, obj, owner=None):
            return None

        def __set__(self, obj, value):
            pass

    class _WithDescriptor:
        x = _EvilDescriptor()

    with pytest.raises(pickle.UnpicklingError, match="custom data descriptor"):
        stl._assert_inert_data_class(_WithDescriptor, "pkg._WithDescriptor")

    # Crafted pickle stream using NEWOBJ on a non-global stack item (None + empty tuple).
    bad_newobj = b"\x80\x04N)\x81."  # PROTO 4, NONE, EMPTY_TUPLE, NEWOBJ, STOP
    with pytest.raises(pickle.UnpicklingError, match="NEWOBJ"):
        stl._inspect_pickle_bytes_for_inert_classes(bad_newobj, set())


def test_safe_torch_load_roundtrip_zip_and_legacy_nonzip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from annolid.utils.safe_torch_load import safe_torch_load

    payload = {"w": torch.tensor([1.0, 2.0, 3.0])}
    zip_ckpt = tmp_path / "model_zip.pt"
    legacy_ckpt = tmp_path / "model_legacy.pt"
    torch.save(payload, zip_ckpt, _use_new_zipfile_serialization=True)
    torch.save(payload, legacy_ckpt, _use_new_zipfile_serialization=False)

    loaded_zip = safe_torch_load(zip_ckpt, map_location="cpu", trust_checkpoint=True)
    loaded_legacy = safe_torch_load(
        legacy_ckpt, map_location="cpu", trust_checkpoint=True
    )
    assert torch.allclose(loaded_zip["w"], payload["w"])
    assert torch.allclose(loaded_legacy["w"], payload["w"])


def test_box_multipart_filename_sanitizes_header_injection(tmp_path: Path) -> None:
    from annolid.utils.box import build_multipart_upload_body

    src = tmp_path / "sample.txt"
    src.write_bytes(b"hello")
    _content_type, body = build_multipart_upload_body(
        source_path=src,
        attributes={
            "name": 'evil"\r\nX-Injected: true\\bad.txt',
            "parent": {"id": "0"},
        },
    )
    decoded = body.decode("utf-8", errors="replace")
    disp_lines = [
        ln
        for ln in decoded.splitlines()
        if ln.startswith("Content-Disposition:") and "filename=" in ln
    ]
    assert len(disp_lines) == 1
    assert disp_lines[0].count('"') == 4  # name="file"; filename="..."
    assert "\r\nX-Injected:" not in decoded


def test_git_tool_blocks_blame_s_and_file_scheme_remotes(tmp_path: Path) -> None:
    from annolid.core.agent.tools.git import GitCliTool

    tool = GitCliTool(allowed_dir=tmp_path)

    res_blame = asyncio.run(
        tool.execute(
            args=["blame", "-S", "/etc/passwd", "README.md"],
            repo_path=str(tmp_path),
        )
    )
    assert "error" in res_blame.lower() or "blocked" in res_blame.lower()

    res_blame_long = asyncio.run(
        tool.execute(
            args=["blame", "--contents=/etc/passwd", "README.md"],
            repo_path=str(tmp_path),
        )
    )
    assert "error" in res_blame_long.lower() or "blocked" in res_blame_long.lower()

    res_clone = asyncio.run(
        tool.execute(
            args=["clone", "file:///etc/passwd", str(tmp_path / "out")],
            repo_path=str(tmp_path),
            allow_mutation=True,
        )
    )
    assert "error" in res_clone.lower() or "blocked" in res_clone.lower()

    res_fetch = asyncio.run(
        tool.execute(
            args=["fetch", "file:///tmp/repo"],
            repo_path=str(tmp_path),
            allow_mutation=True,
        )
    )
    assert "error" in res_fetch.lower() or "blocked" in res_fetch.lower()


def test_session_manager_bounds_long_filenames_and_sets_private_perms(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.session_manager import AgentSessionManager

    sessions_dir = tmp_path / "sessions"
    mgr = AgentSessionManager(sessions_dir=sessions_dir)
    long_key = "channel:" + ("a" * 500)
    session = mgr.get_or_create(long_key)
    session.add_message({"role": "user", "content": "hello"})
    mgr.save(session)

    files = list(sessions_dir.glob("*.jsonl"))
    assert len(files) == 1
    assert len(files[0].name) <= 100
    if os.name != "nt":
        assert (sessions_dir.stat().st_mode & 0o777) == 0o700
        assert (files[0].stat().st_mode & 0o777) == 0o600


def test_policy_classifies_skill_install_messaging_and_mutating_cron_as_destructive() -> (
    None
):
    from annolid.core.agent.tools.policy import classify_destructive_tool_call

    assert (
        classify_destructive_tool_call("clawhub_install_skill", {"slug": "x"})
        is not None
    )
    assert classify_destructive_tool_call("email", {"to": "a@b.com"}) is not None
    assert classify_destructive_tool_call("message", {"text": "hi"}) is not None
    assert classify_destructive_tool_call("cron", {"action": "add"}) is not None
    assert (
        classify_destructive_tool_call("automation_schedule", {"action": "remove"})
        is not None
    )
    # Read-only cron listing stays non-destructive.
    assert classify_destructive_tool_call("cron", {"action": "list"}) is None


def test_colab_stream_download_enforces_max_bytes_and_cleans_part(
    tmp_path: Path, monkeypatch
) -> None:
    import annolid.colab.api_backend as api_mod
    from annolid.colab.api_backend import ColabApiBackend
    from annolid.colab.models import ColabRuntimeInfo

    class _FakeResp:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        def read(self, _n: int) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    backend = ColabApiBackend.__new__(ColabApiBackend)
    backend._MAX_RETRIES = 0
    backend._STREAM_DOWNLOAD_CHUNK_BYTES = 64
    backend._MAX_STREAM_DOWNLOAD_BYTES = 150
    backend._TRANSIENT_HTTP_CODES = frozenset()
    runtime = ColabRuntimeInfo(
        backend="api",
        name="rt-1",
        proxy_url="http://127.0.0.1:8888",
        proxy_token="tok",
    )
    monkeypatch.setattr(backend, "refresh_runtime_connection", lambda rt, **_kw: rt)
    monkeypatch.setattr(
        api_mod,
        "safe_urlopen",
        lambda *_a, **_kw: _FakeResp([b"x" * 100, b"y" * 100]),
    )

    dst = tmp_path / "artifact.bin"
    with pytest.raises(RuntimeError, match="exceeded max size"):
        backend._stream_download_binary(runtime, "artifact.bin", dst)
    assert not dst.exists()
    assert list(tmp_path.glob("*.part")) == []


def test_colab_safe_extract_zip_snippet_enforces_zip_bomb_limits(
    tmp_path: Path,
) -> None:
    from annolid.colab.runner_snippets import SNIPPET_SAFE_EXTRACT_ZIP

    ns: dict[str, object] = {"Path": Path, "zipfile": zipfile, "os": os}
    exec(compile(SNIPPET_SAFE_EXTRACT_ZIP, "<snippet>", "exec"), ns)
    safe_extract = ns["safe_extract_zip"]

    zpath = tmp_path / "many.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(12):
            zf.writestr(f"f_{i}.txt", "hello world " * 5)

    with pytest.raises(ValueError, match="entry limit|too many"):
        safe_extract(zpath, tmp_path / "out_entries", max_entries=5)

    with pytest.raises(ValueError, match="size limit|exceed"):
        safe_extract(zpath, tmp_path / "out_bytes", max_total_bytes=100)


# ---------------------------------------------------------------------------
# 2. IO, Interop, Behavior & GUI Hardening
# ---------------------------------------------------------------------------


def test_coco2labelme_bbox_fallback_nan_keypoints_and_retr_external() -> None:
    from annolid.annotation.coco2labelme import (
        _build_shapes_for_image,
        _keypoint_shapes,
        _segmentation_polygons,
    )
    from annolid.annotation.labelme2coco import _shape_point

    # NaN/Inf rejected in labelme2coco._shape_point
    assert _shape_point({"points": [[float("nan"), 1.0]]}) is None
    assert _shape_point({"points": [[1.0, float("inf")]]}) is None
    assert _shape_point({"points": [[2.5, 3.5]]}) == (2.5, 3.5)

    # NaN/Inf keypoints rejected in coco2labelme._keypoint_shapes
    kp_shapes = _keypoint_shapes(
        [float("nan"), 5.0, 2, 10.0, float("inf"), 2, 12.0, 14.0, 2],
        keypoint_names=["nose", "ear", "tail"],
        group_id=1,
    )
    assert [s["label"] for s in kp_shapes] == ["tail"]

    # include_polygons=False + include_bbox_when_missing=True must still emit rectangle!
    anns = [
        {
            "category_id": 1,
            "segmentation": [[10, 10, 40, 10, 40, 40, 10, 40]],
            "bbox": [10.0, 10.0, 30.0, 30.0],
        }
    ]
    shapes = _build_shapes_for_image(
        image_id=1,
        anns_by_image={1: anns},
        categories_by_id={1: {"name": "mouse"}},
        include_polygons=False,
        include_bbox_when_missing=True,
        include_keypoints=False,
    )
    assert len(shapes) == 1
    assert shapes[0]["shape_type"] == "rectangle"

    # Uncompressed RLE with a hollow donut -> RETR_EXTERNAL should yield 1 outer contour, not 2.
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:35, 5:35] = 1
    mask[14:26, 14:26] = 0
    flat = mask.T.ravel()
    counts: list[int] = []
    cur = 0
    run = 0
    for v in flat:
        if int(v) == cur:
            run += 1
        else:
            counts.append(run)
            cur = int(v)
            run = 1
    counts.append(run)
    polys = _segmentation_polygons({"size": [40, 40], "counts": counts})
    assert len(polys) == 1


def test_labelme_coco_csv_separates_same_class_distinct_tracking_ids(
    tmp_path: Path,
) -> None:
    from annolid.annotation.pose_interop.labelme_coco_csv import (
        read_pose_from_tracking_csv,
    )

    csv_path = tmp_path / "tracking.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "frame_number",
                "instance_name",
                "tracking_id",
                "cx",
                "cy",
                "class_score",
            ]
        )
        w.writerow([0, "mouse", 1, 10.0, 20.0, 0.95])
        w.writerow([0, "mouse", 2, 100.0, 120.0, 0.90])

    ds = read_pose_from_tracking_csv(csv_path)
    assert len(ds.frames) == 1
    assert len(ds.frames[0].instances) == 2
    tids = sorted(
        int(inst.track_id)
        for inst in ds.frames[0].instances
        if inst.track_id is not None
    )
    assert tids == [1, 2]


def test_nwb_rate_and_uint16_edges_and_slash_sanitization(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    import types
    from annolid.annotation.pose_interop import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_interop.nwb_movement import (
        export_pose_to_nwb,
        import_pose_and_intervals_from_nwb,
    )

    captured_skeletons: list[dict] = []
    captured_series: list[dict] = []

    class _FakeSkeleton:
        def __init__(self, *, name, nodes, edges):
            self.name = name
            self.nodes = nodes
            self.edges = edges
            captured_skeletons.append({"name": name, "nodes": nodes, "edges": edges})

    class _FakePoseSeries:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            captured_series.append(kw)

    class _FakePoseEstimation:
        def __init__(self, **kw):
            self.name = kw.get("name", "PoseEstimation")
            self.skeleton = kw.get("skeleton")
            self.pose_estimation_series = {
                s.name: s for s in kw.get("pose_estimation_series", [])
            }

    class _FakeMod:
        def __init__(self, name="behavior", description=""):
            self.name = name
            self.data_interfaces = {}

        def add(self, obj):
            self.data_interfaces[obj.name] = obj

    class _FakeNWBFile:
        def __init__(self, **kw):
            self.identifier = kw.get("identifier", "id")
            self.session_description = kw.get("session_description", "")
            self.processing = {}

        def create_processing_module(self, *, name, description=""):
            m = _FakeMod(name=name, description=description)
            self.processing[name] = m
            return m

    class _FakeIO:
        def __init__(self, path, mode="r", **_kw):
            self._path = Path(path)
            self._mode = mode

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def write(self, nwbfile):
            self._path.write_text("nwb", encoding="utf-8")

        def read(self):
            # Build a synthetic NWBFile whose PoseEstimationSeries uses starting_time + rate (timestamps=None)
            nf = _FakeNWBFile(identifier="rate_test")
            mod = nf.create_processing_module(name="behavior")

            class PoseEstimation:
                pass

            pe = PoseEstimation()
            pe.name = "PoseEstimation_mouse0"
            pe.skeleton = SimpleNamespace(
                nodes=["nose"], edges=np.zeros((0, 2), dtype=np.uint8)
            )
            pe.pose_estimation_series = {
                "nose": SimpleNamespace(
                    data=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
                    confidence=np.array([0.9, 0.8, 0.95]),
                    timestamps=None,
                    starting_time=10.0,
                    rate=25.0,
                    unit="pixels",
                )
            }
            mod.add(pe)
            return nf

    fake_ndx = types.ModuleType("ndx_pose")
    fake_ndx.PoseEstimation = _FakePoseEstimation  # type: ignore[attr-defined]
    fake_ndx.PoseEstimationSeries = _FakePoseSeries  # type: ignore[attr-defined]
    fake_ndx.Skeleton = _FakeSkeleton  # type: ignore[attr-defined]
    fake_pynwb = types.ModuleType("pynwb")
    fake_pynwb.NWBFile = _FakeNWBFile  # type: ignore[attr-defined]
    fake_pynwb.NWBHDF5IO = _FakeIO  # type: ignore[attr-defined]
    fake_pynwb.TimeSeries = object  # type: ignore[attr-defined]
    fake_epoch = types.ModuleType("pynwb.epoch")
    fake_epoch.TimeIntervals = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ndx_pose", fake_ndx)
    monkeypatch.setitem(sys.modules, "pynwb", fake_pynwb)
    monkeypatch.setitem(sys.modules, "pynwb.epoch", fake_epoch)

    # 1. Export >255 keypoints with '/' in names -> uint16 edges & sanitized HDF5 names
    nodes = [f"kp/{i}" for i in range(260)]
    ds_big = PoseDataset(
        keypoints=nodes,
        edges=[(nodes[0], nodes[259])],
        instances=["mouse/A"],
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse/A",
                        keypoints={
                            nodes[0]: PosePoint(x=1.0, y=2.0, score=1.0),
                            nodes[259]: PosePoint(x=5.0, y=6.0, score=1.0),
                        },
                    )
                ],
            )
        ],
    )
    out_nwb = tmp_path / "big.nwb"
    export_pose_to_nwb(ds_big, out_nwb)
    assert len(captured_skeletons) == 1
    assert captured_skeletons[0]["edges"].dtype == np.uint16
    assert captured_skeletons[0]["edges"].tolist() == [[0, 259]]
    assert "/" not in captured_skeletons[0]["name"]
    assert all("/" not in n for n in captured_skeletons[0]["nodes"])
    assert all("/" not in s["name"] for s in captured_series)

    # 2. Import with starting_time + rate when timestamps is None
    imported_ds, _intervals = import_pose_and_intervals_from_nwb(out_nwb)
    assert len(imported_ds.frames) == 3
    times = imported_ds.metadata.get("time_s") or []
    assert len(times) == 3
    assert times[0] == pytest.approx(10.0)
    assert times[1] == pytest.approx(10.04)


def test_tcn_masks_untrained_ignore_index_during_prediction(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from annolid.behavior.tcn import (
        BehaviorTCN,
        TCNFeatureConfig,
        TCNModelConfig,
        TCNSequenceDataset,
        TCNSession,
        TCNTrainingConfig,
        predict_tcn,
        train_tcn,
    )

    rng = np.random.default_rng(7)
    n_frames = 32
    feats = rng.normal(size=(n_frames, 4)).astype(np.float32)
    # Only labels "groom" (idx 1) and "rear" (idx 2) are labeled; idx 0 is background/ignore.
    feat_csv = tmp_path / "feat.csv"
    lbl_csv = tmp_path / "labels.csv"
    with feat_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "f0", "f1", "f2", "f3"])
        for i in range(n_frames):
            w.writerow([i, *feats[i].tolist()])
    with lbl_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "background", "groom", "rear"])
        for i in range(n_frames):
            if i < 4:
                w.writerow([i, 1, 0, 0])  # background (class 0 -> ignored)
            elif i % 2 == 0:
                w.writerow([i, 0, 1, 0])
            else:
                w.writerow([i, 0, 0, 1])

    sess = TCNSession(session_id="s0", features=feat_csv, labels=lbl_csv)
    ds = TCNSequenceDataset(
        [sess],
        feature_config=TCNFeatureConfig(),
        label_names=["background", "groom", "rear"],
        sequence_length=32,
    )
    model = BehaviorTCN(
        input_dim=ds.input_dim,
        num_classes=len(ds.label_names),
        config=TCNModelConfig(hidden_dim=8, num_blocks=1, kernel_size=3, dropout=0.0),
    )
    train_tcn(
        model,
        ds,
        config=TCNTrainingConfig(
            epochs=2, batch_size=2, sequence_length=32, device="cpu"
        ),
        ignore_index=0,
    )
    assert getattr(model, "_trained_ignore_index", None) == 0

    # Force a massive positive bias on channel 0 to verify predict_tcn masks it out.
    with torch.no_grad():
        model.classifier.bias[0] = 1e4
    out = predict_tcn(model, ds, device="cpu")
    preds = out["predictions"]["s0"]
    scores = out["scores"]["s0"]
    assert not np.any(preds == 0)
    assert float(np.max(scores[:, 0])) < 1e-6


def test_pose_evaluation_svg_scales_with_max_of_rmse_and_p90() -> None:
    from annolid.postprocessing.pose_evaluation import (
        PerKeypointEvalMetrics,
        PoseEvaluationReport,
        _render_per_keypoint_svg,
    )

    rep = PoseEvaluationReport(
        gt_source="gt.json",
        pred_source="pred.json",
        keypoints=["nose"],
        pcutoff=0.3,
        frames_gt=10,
        frames_evaluated=10,
        gt_instances_total=10,
        pred_instances_total=10,
        matched_instances_total=10,
        gt_keypoints_total=10,
        matched_keypoints_total=10,
        pcutoff_keypoints_total=10,
        rmse_px=25.0,
        rmse_pcutoff_px=25.0,
        mae_px=4.0,
        mae_pcutoff_px=4.0,
        std_error_px=5.0,
        p50_px=2.0,
        p75_px=3.0,
        p90_px=5.0,
        p95_px=20.0,
        max_error_px=30.0,
        mean_oks=0.8,
        oks_map=0.8,
        oks_ap50=0.9,
        oks_ap75=0.8,
        oks_ar=0.85,
        keypoint_precision=1.0,
        keypoint_recall=1.0,
        keypoint_f1=1.0,
        instance_precision=1.0,
        instance_recall=1.0,
        instance_f1=1.0,
        swap_pairs_total=0,
        swap_pairs_swapped=0,
        swap_rate=0.0,
        pck_px={"5": 0.8},
        pck_norm={"0.05": 0.8},
        per_keypoint=[
            PerKeypointEvalMetrics(
                keypoint="nose",
                gt_count=10,
                matched_count=10,
                pcutoff_count=10,
                recall=1.0,
                rmse_px=25.0,  # outlier drives RMSE >> P90
                rmse_pcutoff_px=25.0,
                mae_px=4.0,
                p50_px=2.0,
                p75_px=3.0,
                p90_px=5.0,
                p95_px=20.0,
            )
        ],
        worst_frames=[],
    )
    svg = _render_per_keypoint_svg(rep)
    assert "<svg" in svg
    widths = [float(w) for w in re.findall(r'width="([0-9.]+)"', svg)]
    assert max(widths) <= 720.0


def test_studio_dialogs_controller_reports_open_failure_to_status_bar(caplog) -> None:
    from annolid.gui.controllers.studio_dialogs_controller import (
        StudioDialogsController,
    )

    shown: list[tuple[str, int]] = []

    class _FakeStatusBar:
        def showMessage(self, msg: str, timeout: int = 0) -> None:
            shown.append((msg, timeout))

    win = SimpleNamespace(statusBar=lambda: _FakeStatusBar())
    ctrl = StudioDialogsController(win)
    with caplog.at_level("WARNING"):
        ctrl._report_open_failure("Demo Studio", RuntimeError("missing widget"))
    assert shown and "Demo Studio" in shown[0][0]
    assert "missing widget" in shown[0][0]


# ---------------------------------------------------------------------------
# 3. Flagship New Features (Power, Assay Cohort, Diagnostics, Recovery, Palette)
# ---------------------------------------------------------------------------


def test_power_analysis_all_tests_modes_and_monotonicity() -> None:
    from annolid.behavior.power import (
        compute_power_analysis,
        format_power_analysis_markdown,
    )

    # Classic textbook two-sample t-test: d=0.8, alpha=0.05 two-sided, power=0.80 -> n ~ 26/group
    r_ss = compute_power_analysis(
        test_type="two_sample_t",
        mode="sample_size",
        effect_size=0.8,
        power=0.80,
        alpha=0.05,
    )
    assert 24 <= r_ss.n_per_group <= 28
    assert r_ss.total_n == 2 * r_ss.n_per_group
    assert r_ss.achieved_power >= 0.80
    assert "A priori power analysis" in r_ss.arrive_justification

    # Larger effect size requires strictly smaller n
    r_large = compute_power_analysis(
        test_type="two_sample_t",
        mode="sample_size",
        effect_size=1.2,
        power=0.80,
    )
    assert r_large.n_per_group < r_ss.n_per_group

    # Post-hoc power & sensitivity modes
    r_pow = compute_power_analysis(
        test_type="paired_t", mode="power", effect_size=0.6, n_per_group=25
    )
    assert 0.5 < r_pow.achieved_power < 1.0
    assert r_pow.total_n == 25

    r_sens = compute_power_analysis(
        test_type="one_way_anova",
        mode="sensitivity",
        n_per_group=15,
        num_groups=3,
        power=0.80,
    )
    assert r_sens.effect_size > 0.0
    assert r_sens.total_n == 45

    r_lr = compute_power_analysis(
        test_type="logrank",
        mode="sample_size",
        effect_size=2.0,
        event_fraction=0.75,
        power=0.80,
    )
    assert r_lr.n_per_group >= 10
    assert r_lr.event_fraction == pytest.approx(0.75)

    md = format_power_analysis_markdown(r_ss)
    assert "## ARRIVE 2.0 Sample-Size Justification" in md
    assert "| n / group | Achieved Power |" in md


def test_assay_cohort_end_to_end_and_offline_html_bundle(tmp_path: Path) -> None:
    from annolid.behavior.assay_cohort import (
        analyze_assay_cohort,
        load_assay_cohort_manifest,
        write_assay_cohort_bundle,
    )

    manifest_rows = []
    group_specs = [("Control", 10.0), ("LowDose", 16.0), ("HighDose", 25.0)]
    for gname, base_val in group_specs:
        for idx in range(4):
            sid = f"{gname}_{idx}"
            art = tmp_path / f"{sid}_zone.json"
            art.write_text(
                json.dumps(
                    {
                        "summary": {
                            "center_time_s": base_val + idx * 0.5,
                            "total_distance_cm": 120.0 + base_val * 2.0 + idx,
                        }
                    }
                ),
                encoding="utf-8",
            )
            manifest_rows.append(
                {
                    "session_id": sid,
                    "subject_id": sid,
                    "group": gname,
                    "path": str(art),
                    "cage": f"cage_{gname}_{idx // 2}",
                }
            )

    manifest_csv = tmp_path / "cohort.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["session_id", "subject_id", "group", "path", "cage"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    sessions = load_assay_cohort_manifest(manifest_csv)
    assert len(sessions) == 12
    report = analyze_assay_cohort(sessions, title="Open Field Dose-Response")
    assert report.groups == ("Control", "LowDose", "HighDose")
    assert len(report.comparisons) >= 2
    assert any("cage" in w.lower() for w in report.warnings)
    c0 = report.comparisons[0]
    assert c0.parametric_test == "one_way_anova"
    assert c0.p_parametric < 0.01
    assert len(c0.tukey_posthoc) == 3
    assert len(c0.dunn_posthoc) == 3

    written = write_assay_cohort_bundle(report, tmp_path / "bundle")
    html_text = Path(written["html"]).read_text(encoding="utf-8")
    assert "Open Field Dose-Response" in html_text
    assert "<svg" in html_text
    # Zero external CDN links or remote scripts (only XML namespace URI is expected)
    assert "<script src=" not in html_text
    assert "<link rel=" not in html_text
    assert "https://" not in html_text
    assert Path(written["json"]).is_file()
    assert Path(written["markdown"]).is_file()
    assert Path(written["comparisons_csv"]).is_file()


def test_diagnostics_secret_redaction_bundle_and_faulthandler(tmp_path: Path) -> None:
    from annolid.services.diagnostics import (
        collect_diagnostics_report,
        enable_crash_faulthandler,
        export_diagnostics_bundle,
        redact_secrets_in_object,
        redact_secrets_in_text,
    )

    fake_openai = "sk-" + "proj-" + "0" * 22
    fake_bearer = "tok_" + "dummy_secret_value"
    fake_ghp = "ghp_" + "a" * 36
    fake_aws = "AKIA" + "0" * 16
    sample = (
        f"OPENAI_API_KEY={fake_openai} "
        f"Authorization: Bearer {fake_bearer} "
        "https://alice:hunter2@proxy.local:8080/api "
        f"{fake_ghp} "
        f"{fake_aws}"
    )
    redacted = redact_secrets_in_text(sample)
    for leaked in (
        fake_openai,
        fake_bearer,
        "hunter2",
        fake_ghp,
        fake_aws,
    ):
        assert leaked not in redacted

    obj = redact_secrets_in_object(
        {"api_key": "secret-val", "nested": {"model": "gemini", "access_token": "tok"}}
    )
    assert obj["api_key"] == "[REDACTED]"
    assert obj["nested"]["access_token"] == "[REDACTED]"
    assert obj["nested"]["model"] == "gemini"

    cfg_root = tmp_path / "cfg"
    logs_root = tmp_path / "logs"
    cfg_root.mkdir()
    logs_root.mkdir()
    fake_cfg_key = "sk-" + "0" * 24
    (cfg_root / "llm_settings.json").write_text(
        json.dumps({"openai_api_key": fake_cfg_key, "provider": "openai"}),
        encoding="utf-8",
    )
    (logs_root / "annolid.log").write_text(
        "INFO started\nDEBUG header Bearer verysecrettoken1234\n",
        encoding="utf-8",
    )

    report = collect_diagnostics_report(config_root=cfg_root, logs_root=logs_root)
    assert "_error" not in report["capabilities"]
    assert len(report["capabilities"]) > 0
    assert report["configs"]["llm_settings"]["openai_api_key"] == "[REDACTED]"
    assert "verysecrettoken1234" not in json.dumps(report["recent_logs"])

    zip_path = export_diagnostics_bundle(
        tmp_path / "support.zip", config_root=cfg_root, logs_root=logs_root
    )
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert {"diagnostics_report.json", "summary.txt", "recent_logs.txt"} <= names
        raw_dump = zf.read("diagnostics_report.json").decode("utf-8")
        assert "sk-1234567890abcdef123456" not in raw_dump
        assert "verysecrettoken1234" not in zf.read("recent_logs.txt").decode("utf-8")

    crash_log = enable_crash_faulthandler(log_dir=tmp_path / "crashes")
    assert crash_log is not None
    assert crash_log.exists()


def test_crash_recovery_journal_lifecycle(tmp_path: Path) -> None:
    from annolid.services.crash_recovery import CrashRecoveryJournal

    journal = CrashRecoveryJournal(recovery_dir=tmp_path / "recovery")
    target = tmp_path / "frame_0001.json"
    target.write_text('{"shapes": []}', encoding="utf-8")

    time.sleep(0.02)
    draft_path = journal.save_draft(
        target, {"shapes": [{"label": "mouse", "points": [[1, 2]]}]}
    )
    assert draft_path.is_file()
    found = journal.get_recoverable_draft(target)
    assert found is not None
    assert found.payload["shapes"][0]["label"] == "mouse"
    assert len(journal.list_recoverable_drafts()) == 1

    # Explicitly saving a newer target file on disk invalidates the older draft
    future = time.time() + 10.0
    os.utime(target, (future, future))
    assert journal.get_recoverable_draft(target) is None

    assert journal.discard_draft(target) is True
    assert journal.discard_draft(target) is False

    bad_draft = journal.recovery_dir / "draft_corrupt.json"
    bad_draft.write_text("{not valid json", encoding="utf-8")
    assert journal.prune_expired_drafts(max_age_hours=24.0) == 1
    assert not bad_draft.exists()


def test_command_palette_collects_filters_and_triggers_actions() -> None:
    from qtpy import QtGui, QtWidgets

    from annolid.gui.widgets.command_palette_dialog import (
        CommandPaletteDialog,
        clean_mnemonic_text,
        collect_window_menu_actions,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    assert (
        clean_mnemonic_text("Analysis && &Reporting Studio")
        == "Analysis & Reporting Studio"
    )

    win = QtWidgets.QMainWindow()
    triggered: list[str] = []

    analysis_menu = win.menuBar().addMenu("&Analysis")
    act_kpms = QtWidgets.QAction("Keypoint-&MoSeq Studio…", win)
    act_kpms.setShortcut(QtGui.QKeySequence("Ctrl+Shift+M"))
    act_kpms.setStatusTip("Unsupervised behavioral syllable discovery")
    act_kpms.triggered.connect(lambda: triggered.append("kpms"))
    analysis_menu.addAction(act_kpms)

    sub = analysis_menu.addMenu("&Pose")
    act_eval = QtWidgets.QAction("Pose &Evaluation", win)
    act_eval.triggered.connect(lambda: triggered.append("pose_eval"))
    sub.addAction(act_eval)

    entries = collect_window_menu_actions(win)
    assert len(entries) == 2
    assert entries[1].category == "Analysis › Pose"

    dlg = CommandPaletteDialog(win)
    dlg.search_edit.setText("moseq")
    assert dlg.results_list.count() == 1
    assert dlg.execute_selected() is True
    assert triggered == ["kpms"]

    dlg2 = CommandPaletteDialog(win)
    dlg2.search_edit.setText("pevl")
    assert dlg2.results_list.count() >= 1
    dlg.close()
    dlg2.close()
    win.close()


def test_cli_power_assay_cohort_and_diagnostics_commands(
    tmp_path: Path, capsys
) -> None:
    from annolid.engine.cli import main as cli_main

    # 1. power-analysis CLI
    out_json = tmp_path / "power.json"
    rc = cli_main(
        [
            "power-analysis",
            "--test",
            "two_sample_t",
            "--effect-size",
            "0.8",
            "--power",
            "0.8",
            "--json",
            "-o",
            str(out_json),
        ]
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert 24 <= parsed["n_per_group"] <= 28
    assert out_json.is_file()

    # 2. assay-cohort CLI
    manifest = tmp_path / "m.csv"
    manifest.write_text(
        "session_id,group,speed_cm_s,center_s\n"
        "s1,WT,10.0,30.0\n"
        "s2,WT,11.0,32.0\n"
        "s3,WT,10.5,31.0\n"
        "s4,KO,20.0,12.0\n"
        "s5,KO,21.0,11.0\n"
        "s6,KO,19.5,13.0\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "cohort_out"
    rc2 = cli_main(["assay-cohort", str(manifest), "-o", str(out_dir), "--json"])
    assert rc2 == 0
    parsed2 = json.loads(capsys.readouterr().out)
    assert parsed2["groups"] == ["WT", "KO"]
    assert Path(parsed2["written_files"]["html"]).is_file()

    # 3. diagnostics CLI
    bundle_zip = tmp_path / "diag.zip"
    rc3 = cli_main(["diagnostics", "--bundle", str(bundle_zip), "--no-logs", "--json"])
    assert rc3 == 0
    parsed3 = json.loads(capsys.readouterr().out)
    assert parsed3["schema"] == "annolid_diagnostics/v1"
    assert bundle_zip.is_file()


def test_persistence_mixin_shadow_recovery_draft_and_discard(tmp_path: Path) -> None:
    from qtpy import QtCore

    from annolid.gui.mixins.persistence_lifecycle_mixin import PersistenceLifecycleMixin
    from annolid.gui.shape import Shape
    from annolid.services.crash_recovery import CrashRecoveryJournal

    class _Item:
        def __init__(self, shp: Shape) -> None:
            self._shp = shp

        def shape(self) -> Shape:
            return self._shp

    class _Host(PersistenceLifecycleMixin):
        def __init__(self) -> None:
            self.dirty = True
            self.filename = str(tmp_path / "frame_00001.png")
            self.frame_number = 1
            shp = Shape(label="mouse", shape_type="rectangle")
            shp.points = [QtCore.QPointF(1.0, 2.0), QtCore.QPointF(10.0, 20.0)]
            self.labelList = [_Item(shp)]
            self._crash_recovery_journal = CrashRecoveryJournal(
                recovery_dir=tmp_path / "recovery"
            )

        def _getLabelFile(self, fn: str) -> str:
            return str(Path(fn).with_suffix(".json"))

    host = _Host()
    draft_path = host._capture_recovery_draft()
    assert draft_path is not None and draft_path.is_file()
    recovered = host._crash_recovery_journal.get_recoverable_draft(
        tmp_path / "frame_00001.json"
    )
    assert recovered is not None
    assert recovered.payload["shapes"][0]["label"] == "mouse"

    assert host._discard_recovery_draft() is True
    assert (
        host._crash_recovery_journal.get_recoverable_draft(
            tmp_path / "frame_00001.json"
        )
        is None
    )


def test_threejs_page_blocks_file_scheme_and_untrusted_annolid_ipc() -> None:
    from annolid.gui.widgets.threejs_viewer import _classify_threejs_navigation

    # Untrusted remote origin cannot invoke annolid:// IPC
    assert _classify_threejs_navigation(
        "annolid://flybody-live/start?behavior=walk",
        "https://evil.example/page.html",
    ) == ("block", ())

    # Direct file:// navigation is blocked regardless of origin
    assert _classify_threejs_navigation(
        "file:///etc/passwd",
        "http://127.0.0.1:8123/threejs/flybody.html",
    ) == ("block", ())

    # Trusted loopback origin CAN dispatch annolid:// IPC
    assert _classify_threejs_navigation(
        "annolid://flybody-live/start?behavior=groom",
        "http://127.0.0.1:8123/threejs/flybody.html",
    ) == ("flybody", ("start", "groom"))

    assert _classify_threejs_navigation(
        "annolid://brain3d-select/?region_id=CA1",
        "http://localhost:8123/threejs/brain.html",
    ) == ("brain3d", ("CA1",))

    # Normal HTTP loopback navigation stays allowed
    assert _classify_threejs_navigation(
        "http://127.0.0.1:8123/threejs/two_mice.html",
        "http://127.0.0.1:8123/threejs/index.html",
    ) == ("allow", ())
