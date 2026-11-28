from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qtpy import QtGui, QtWidgets

from annolid.gui.brain_3d_model import (
    Brain3DConfig,
    build_brain_3d_model,
    export_brain_model_mesh,
    export_brain_model_mesh_obj,
    export_brain_model_mesh_ply,
    export_brain_model_mesh_stl,
    save_brain_model_sidecar,
)
from annolid.gui.threejs_examples import generate_threejs_example
from annolid.gui.widgets import threejs_viewer_server as srv
from annolid.gui.widgets.sam3d_manager import Sam3DManager, _sanitize_filename_token
from annolid.gui.widgets.threejs_manager import ThreeJsManager
from annolid.gui.widgets.threejs_viewer import ThreeJsViewerWidget
from annolid.three_d.geometry_io import (
    compute_point_cloud_stats,
    compute_triangle_normals,
    downsample_point_cloud,
    filter_finite_points,
    normalize_rgb_uint8,
    read_delimited_point_cloud,
    read_ply,
    read_stl_mesh,
    write_binary_stl,
    write_ply_mesh,
    write_ply_point_cloud,
    write_point_cloud_csv,
)
from annolid.three_d.sam3d_backend import (
    Sam3DBackend,
    Sam3DConfig,
    _sanitize_sam3d_basename,
)

_QAPP = None


def _ensure_qapp():
    global _QAPP
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    _QAPP = app
    return _QAPP


# ---------------------------------------------------------------------------
# STL I/O tests
# ---------------------------------------------------------------------------


def test_binary_stl_roundtrip_normals_solid_header_and_nan_filtering(
    tmp_path: Path,
) -> None:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [np.nan, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 4],  # references NaN vertex -> dropped
            [0, 1, 99],  # out-of-bounds -> dropped
        ],
        dtype=np.int32,
    )
    stl_path = write_binary_stl(
        tmp_path / "mesh.stl",
        vertices,
        faces,
        header_text="solid should_not_confuse_ascii_parsers",
    )
    raw = stl_path.read_bytes()
    assert not raw[:5].lower().startswith(b"solid")
    assert len(raw) == 84 + 2 * 50

    mesh_dedup = read_stl_mesh(stl_path, deduplicate_vertices=True)
    assert mesh_dedup.faces.shape == (2, 3)
    assert mesh_dedup.vertices.shape == (4, 3)
    assert mesh_dedup.normals is not None
    assert mesh_dedup.normals.shape == (2, 3)
    norms = np.linalg.norm(mesh_dedup.normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    mesh_raw = read_stl_mesh(stl_path, deduplicate_vertices=False)
    assert mesh_raw.vertices.shape == (6, 3)
    assert mesh_raw.faces.shape == (2, 3)


def test_ascii_stl_reader_parses_quads_and_recomputes_zero_normals(
    tmp_path: Path,
) -> None:
    ascii_stl = tmp_path / "quad.stl"
    ascii_stl.write_text(
        "\n".join(
            [
                "solid quad_mesh",
                "  facet normal 0 0 0",
                "    outer loop",
                "      vertex 0 0 0",
                "      vertex 2 0 0",
                "      vertex 2 2 0",
                "      vertex 0 2 0",
                "    endloop",
                "  endfacet",
                "endsolid quad_mesh",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mesh = read_stl_mesh(ascii_stl)
    assert mesh.faces.shape == (2, 3)
    assert mesh.vertices.shape == (4, 3)
    assert mesh.normals is not None
    assert np.allclose(mesh.normals, [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], atol=1e-5)


# ---------------------------------------------------------------------------
# PLY I/O tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("binary", [True, False])
def test_ply_point_cloud_roundtrip_with_colors_intensity_and_nan_filter(
    tmp_path: Path, binary: bool
) -> None:
    points = np.array(
        [
            [1.0, 2.0, 3.0],
            [np.nan, 0.0, 0.0],
            [-4.5, 0.25, 8.0],
            [np.inf, 1.0, 2.0],
        ],
        dtype=np.float32,
    )
    colors_float = np.array(
        [
            [1.0, 0.5, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.5],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    intensity = np.array([10.5, 1.0, np.nan, 2.0], dtype=np.float32)

    out = write_ply_point_cloud(
        tmp_path / ("cloud_bin.ply" if binary else "cloud_ascii.ply"),
        points,
        colors=colors_float,
        intensity=intensity,
        binary=binary,
        comment="unit test cloud",
    )
    cloud, faces = read_ply(out)
    assert faces is None
    assert cloud.points.shape == (2, 3)
    assert np.allclose(cloud.points[0], [1.0, 2.0, 3.0], atol=1e-4)
    assert np.allclose(cloud.points[1], [-4.5, 0.25, 8.0], atol=1e-4)
    assert cloud.colors is not None
    assert cloud.colors.dtype == np.uint8
    assert cloud.colors[0].tolist() == [255, 128, 0]
    assert cloud.colors[1].tolist() == [0, 255, 128]
    assert cloud.intensity is not None
    assert np.allclose(cloud.intensity, [10.5, 0.0], atol=1e-4)


def test_read_ply_supports_big_endian_mixed_types_and_crlf_header(
    tmp_path: Path,
) -> None:
    header = (
        "ply\r\n"
        "format binary_big_endian 1.0\r\n"
        "element vertex 2\r\n"
        "property double x\r\n"
        "property double y\r\n"
        "property double z\r\n"
        "property uchar red\r\n"
        "property uchar green\r\n"
        "property uchar blue\r\n"
        "property float intensity\r\n"
        "end_header\r\n"
    ).encode("ascii")
    body = struct.pack(">dddBBBf", 1.25, -2.5, 3.75, 10, 20, 30, 0.9) + struct.pack(
        ">dddBBBf", 4.0, 5.0, 6.0, 200, 150, 100, 0.25
    )
    ply_path = tmp_path / "big_endian.ply"
    ply_path.write_bytes(header + body)

    cloud, faces = read_ply(ply_path)
    assert faces is None
    assert cloud.points.shape == (2, 3)
    assert np.allclose(cloud.points[0], [1.25, -2.5, 3.75], atol=1e-5)
    assert cloud.colors is not None
    assert cloud.colors.tolist() == [[10, 20, 30], [200, 150, 100]]
    assert cloud.intensity is not None
    assert np.allclose(cloud.intensity, [0.9, 0.25], atol=1e-5)


@pytest.mark.parametrize("binary", [True, False])
def test_ply_mesh_roundtrip_preserves_faces_and_vertex_colors(
    tmp_path: Path, binary: bool
) -> None:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    colors = np.array(
        [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
        ],
        dtype=np.uint8,
    )
    out = write_ply_mesh(
        tmp_path / ("mesh_bin.ply" if binary else "mesh_ascii.ply"),
        vertices,
        faces,
        colors=colors,
        binary=binary,
    )
    cloud, loaded_faces = read_ply(out)
    assert loaded_faces is not None
    assert loaded_faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert np.allclose(cloud.points, vertices, atol=1e-5)
    assert cloud.colors is not None
    assert cloud.colors.tolist() == colors.tolist()


def test_read_ply_rejects_truncated_binary_payload(tmp_path: Path) -> None:
    ply_path = tmp_path / "truncated.ply"
    ply_path.write_bytes(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 10\n"
        b"property float x\nproperty float y\nproperty float z\nend_header\n"
        + b"\x00"
        * 12
    )
    with pytest.raises(ValueError, match="Truncated binary PLY"):
        read_ply(ply_path)


# ---------------------------------------------------------------------------
# Delimited CSV/XYZ, downsampling, and stats tests
# ---------------------------------------------------------------------------


def test_csv_point_cloud_roundtrip_handles_quoted_regions_colors_and_nans(
    tmp_path: Path,
) -> None:
    points = np.array(
        [
            [0.1, 0.2, 0.3],
            [np.nan, 0.5, 0.6],
            [1.0, 2.0, 3.0],
        ],
        dtype=np.float32,
    )
    intensity = np.array([4.5, 0.0, 9.25], dtype=np.float32)
    colors = np.array([[10, 20, 30], [0, 0, 0], [200, 100, 50]], dtype=np.uint8)
    regions = ['Left, "Motor" Cortex', "dropped", "Right Hippocampus"]

    csv_path = write_point_cloud_csv(
        tmp_path / "depth_cloud.csv",
        points,
        intensity=intensity,
        colors=colors,
        region_labels=regions,
    )
    cloud = read_delimited_point_cloud(csv_path)
    assert cloud.points.shape == (2, 3)
    assert np.allclose(cloud.points[0], [0.1, 0.2, 0.3], atol=1e-5)
    assert np.allclose(cloud.points[1], [1.0, 2.0, 3.0], atol=1e-5)
    assert cloud.colors is not None
    assert cloud.colors.tolist() == [[10, 20, 30], [200, 100, 50]]
    assert cloud.intensity is not None
    assert np.allclose(cloud.intensity, [4.5, 9.25], atol=1e-5)
    assert cloud.regions == ['Left, "Motor" Cortex', "Right Hippocampus"]


def test_xyz_whitespace_reader_parses_headerless_xyzrgb_and_comments(
    tmp_path: Path,
) -> None:
    xyz_path = tmp_path / "scan.xyz"
    xyz_path.write_text(
        "# comment line\n"
        "0.0 1.0 2.0 1.0 0.0 0.5\n"
        "3.0 4.0 5.0 0.0 1.0 0.0\n"
        "nan 0.0 0.0 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    cloud = read_delimited_point_cloud(xyz_path)
    assert cloud.points.shape == (2, 3)
    assert cloud.colors is not None
    assert cloud.colors.tolist() == [[255, 0, 128], [0, 255, 0]]


def test_downsample_point_cloud_voxel_and_stride_and_stats() -> None:
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.2, 0.2],  # same 1.0 voxel as first point
            [10.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [np.nan, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    colors = np.array(
        [
            [0, 100, 200],
            [100, 200, 200],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 0],
        ],
        dtype=np.uint8,
    )
    stats = compute_point_cloud_stats(points)
    assert stats["total_count"] == 5
    assert stats["finite_count"] == 4
    assert stats["non_finite_count"] == 1
    assert stats["bbox_min"] == [0.0, 0.0, 0.0]
    assert np.allclose(stats["bbox_max"], [20.0, 0.2, 0.2], atol=1e-5)
    assert stats["max_extent"] == 20.0

    voxel = downsample_point_cloud(points, voxel_size=1.0, colors=colors)
    assert voxel.points.shape == (3, 3)
    assert voxel.colors is not None
    assert np.allclose(voxel.points[0], [0.1, 0.1, 0.1], atol=1e-5)
    assert voxel.colors[0].tolist() == [50, 150, 200]

    capped = downsample_point_cloud(points, max_points=2, colors=colors)
    assert capped.points.shape == (2, 3)
    assert capped.colors is not None and capped.colors.shape == (2, 3)

    # Helpers sanity
    assert normalize_rgb_uint8(
        np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    ).tolist() == [[0, 128, 255]]
    clean = filter_finite_points(points)
    assert clean.points.shape == (4, 3)
    assert compute_triangle_normals(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        np.array([[0, 1, 2]], dtype=np.int32),
    ).tolist() == [[0.0, 0.0, 1.0]]


# ---------------------------------------------------------------------------
# Brain3D STL export, smoothing, and Three.js example tests
# ---------------------------------------------------------------------------


def test_brain_3d_stl_export_smoothing_and_atomic_writes(tmp_path: Path) -> None:
    pages = [
        {
            "page_index": 0,
            "shapes": [
                {
                    "label": "hippocampus",
                    "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "description": "",
                    "visible": True,
                }
            ],
        },
        {
            "page_index": 1,
            "shapes": [
                {
                    "label": "hippocampus",
                    "points": [[4, 2], [14, 2], [14, 12], [4, 12]],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "description": "",
                    "visible": True,
                }
            ],
        },
        {
            "page_index": 2,
            "shapes": [
                {
                    "label": "hippocampus",
                    "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "description": "",
                    "visible": True,
                }
            ],
        },
    ]
    model = build_brain_3d_model(pages, Brain3DConfig(point_count=8))

    raw_mesh = export_brain_model_mesh(model, smoothing=None)
    smooth_mesh = export_brain_model_mesh(model, smoothing=0.5)
    region_key = next(iter(raw_mesh.regions.keys()))
    assert len(raw_mesh.regions[region_key]["faces"]) == len(
        smooth_mesh.regions[region_key]["faces"]
    )
    assert (
        raw_mesh.regions[region_key]["vertices"]
        != smooth_mesh.regions[region_key]["vertices"]
    )

    stl_path = export_brain_model_mesh_stl(model, tmp_path / "brain.stl", smoothing=0.3)
    assert stl_path.exists()
    assert model.mesh_cache_metadata["format"] == "stl"
    loaded_stl = read_stl_mesh(stl_path)
    assert loaded_stl.faces.shape[0] == len(raw_mesh.regions[region_key]["faces"])

    ply_path = export_brain_model_mesh_ply(model, tmp_path / "brain.ply")
    obj_path, obj_map = export_brain_model_mesh_obj(model, tmp_path / "brain.obj")
    sidecar_path = save_brain_model_sidecar(model, tmp_path / "brain.sidecar.json")
    assert ply_path.exists() and obj_path.exists() and sidecar_path.exists()
    assert obj_map
    assert not list(tmp_path.glob("*.tmp"))


def test_threejs_generated_examples_roundtrip_with_colors_and_stl(
    tmp_path: Path,
) -> None:
    stl_path = generate_threejs_example("torus_knot_stl", tmp_path)
    stl_mesh = read_stl_mesh(stl_path)
    assert stl_mesh.faces.shape[0] > 500
    assert stl_mesh.vertices.shape[0] > 200
    assert np.all(np.isfinite(stl_mesh.vertices))

    csv_path = generate_threejs_example("helix_points_csv", tmp_path)
    csv_cloud = read_delimited_point_cloud(csv_path)
    assert csv_cloud.points.shape[0] == 2400
    assert csv_cloud.colors is not None
    assert csv_cloud.colors.shape == (2400, 3)

    ply_path = generate_threejs_example("sphere_points_ply", tmp_path)
    ply_cloud, ply_faces = read_ply(ply_path)
    assert ply_faces is None
    assert ply_cloud.points.shape[0] == 80 * 140
    assert ply_cloud.colors is not None
    assert ply_cloud.colors.shape == (80 * 140, 3)


# ---------------------------------------------------------------------------
# SAM 3D sanitization and concurrency guard tests
# ---------------------------------------------------------------------------


def test_sam3d_basename_sanitization_and_atomic_sidecar(
    tmp_path: Path, monkeypatch
) -> None:
    assert _sanitize_sam3d_basename("../escape/dir:name*?") == "dir_name"
    assert (
        _sanitize_filename_token("mouse/head:1", fallback="instance") == "mouse_head_1"
    )
    assert _sanitize_filename_token("///", fallback="instance") == "instance"

    class _FakeGS:
        def save_ply(self, target: str) -> None:
            Path(target).write_bytes(b"ply\nformat ascii 1.0\nend_header\n")

    backend = Sam3DBackend(Sam3DConfig(repo_path=tmp_path))
    monkeypatch.setattr(
        backend,
        "_load_inference",
        lambda: (lambda _img, _mask, seed=None: {"gs": _FakeGS()}),
    )

    out_dir = tmp_path / "sam3d_out"
    res = backend.run_single(
        np.zeros((8, 8, 3), dtype=np.uint8),
        np.ones((8, 8), dtype=bool),
        output_dir=out_dir,
        basename="../../evil/mouse:1",
    )
    assert res.ply_path.parent.resolve() == out_dir.resolve()
    assert res.sidecar_path.parent.resolve() == out_dir.resolve()
    assert res.ply_path.exists()
    assert json.loads(res.sidecar_path.read_text(encoding="utf-8"))["ply_path"] == str(
        res.ply_path
    )


def test_sam3d_manager_blocks_concurrent_launch(monkeypatch) -> None:
    _ensure_qapp()

    class _FakeThread:
        def isRunning(self) -> bool:  # noqa: N802
            return True

    parent = QtWidgets.QWidget()
    parent.video_file = "dummy.mp4"
    parent.tr = lambda s: s
    manager = Sam3DManager(parent)
    manager._sam3d_worker_thread = _FakeThread()  # type: ignore[assignment]

    info_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _w, title, text: info_calls.append((title, text)),
    )
    manager.run_sam3d_reconstruction()
    assert len(info_calls) == 1
    assert "busy" in info_calls[0][0].lower()


# ---------------------------------------------------------------------------
# Three.js HTTP server Range request & viewer/manager tests
# ---------------------------------------------------------------------------


def _run_handler(
    path: str,
    *,
    headers: dict[str, str] | None = None,
    send_body: bool = True,
) -> tuple[int, dict[str, str], bytes]:
    handler = srv._ThreeJsRequestHandler.__new__(srv._ThreeJsRequestHandler)
    handler.path = path
    handler.headers = headers or {}
    handler.server = SimpleNamespace(server_port=8765)
    handler.wfile = io.BytesIO()
    status = {"code": 0}
    resp_headers: dict[str, str] = {}

    def _send_response(code: int, _msg=None):
        status["code"] = int(code)

    def _send_header(key: str, value: str):
        resp_headers[key] = value

    def _send_error(code: int, _msg=None):
        status["code"] = int(code)

    handler.send_response = _send_response
    handler.send_header = _send_header
    handler.end_headers = lambda: None
    handler.send_error = _send_error
    handler._serve(send_body=send_body)
    return status["code"], resp_headers, handler.wfile.getvalue()


def test_threejs_server_supports_byte_range_requests(tmp_path: Path) -> None:
    assert srv._parse_byte_range(None, 100) is None
    assert srv._parse_byte_range("bytes=0-9", 100) == (0, 9)
    assert srv._parse_byte_range("bytes=90-", 100) == (90, 99)
    assert srv._parse_byte_range("bytes=-10", 100) == (90, 99)
    assert srv._parse_byte_range("bytes=100-120", 100) == "invalid"
    assert srv._parse_byte_range("bytes=20-10", 100) == "invalid"

    stl_file = tmp_path / "sample.stl"
    payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    stl_file.write_bytes(payload)

    token = "range_test_token"
    saved_tokens = dict(srv._THREEJS_HTTP_TOKENS)
    saved_times = dict(srv._THREEJS_HTTP_TOKEN_CREATED_AT)
    try:
        srv._THREEJS_HTTP_TOKENS[token] = stl_file
        srv._THREEJS_HTTP_TOKEN_CREATED_AT[token] = 1e18

        code, headers, body = _run_handler(f"/model/{token}/sample.stl")
        assert code == 200
        assert headers.get("Accept-Ranges") == "bytes"
        assert body == payload

        code, headers, body = _run_handler(
            f"/model/{token}/sample.stl", headers={"Range": "bytes=10-19"}
        )
        assert code == 206
        assert headers.get("Content-Range") == f"bytes 10-19/{len(payload)}"
        assert headers.get("Content-Length") == "10"
        assert body == b"ABCDEFGHIJ"

        code, headers, body = _run_handler(
            f"/model/{token}/sample.stl",
            headers={"Range": "bytes=-6"},
            send_body=False,
        )
        assert code == 206
        assert headers.get("Content-Length") == "6"
        assert body == b""

        code, headers, _ = _run_handler(
            f"/model/{token}/sample.stl", headers={"Range": "bytes=999-1000"}
        )
        assert code == 416
        assert headers.get("Content-Range") == f"bytes */{len(payload)}"
    finally:
        srv._THREEJS_HTTP_TOKENS.clear()
        srv._THREEJS_HTTP_TOKENS.update(saved_tokens)
        srv._THREEJS_HTTP_TOKEN_CREATED_AT.clear()
        srv._THREEJS_HTTP_TOKEN_CREATED_AT.update(saved_times)


def test_threejs_viewer_update_simulation_forwards_asset_roots_and_escapes_js(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()
    payload_file = tmp_path / "sim.json"
    payload_file.write_text(
        '{"kind":"annolid-simulation-v1","frames":[]}', encoding="utf-8"
    )
    mesh_dir = tmp_path / "meshes"
    mesh_dir.mkdir()

    class _FakePage:
        def __init__(self, ready: bool) -> None:
            self.ready = ready
            self.scripts: list[str] = []

        def runJavaScript(self, script: str, callback=None) -> None:  # noqa: N802
            self.scripts.append(script)
            if callback is not None:
                callback(self.ready)

    class _FakeWebView:
        def __init__(self, ready: bool) -> None:
            self._page = _FakePage(ready)

        def page(self):
            return self._page

    widget = ThreeJsViewerWidget.__new__(ThreeJsViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    widget._current_path = None
    widget._web_profile = None

    # 1) Fallback path when viewer JS is not ready must forward asset_roots.
    widget._web_view = _FakeWebView(ready=False)
    fallback_calls: list[dict] = []
    monkeypatch.setattr(
        widget,
        "load_simulation_payload",
        lambda path, *, title, asset_roots=None: fallback_calls.append(
            {"path": path, "title": title, "asset_roots": asset_roots}
        ),
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.threejs_viewer._register_threejs_http_model",
        lambda path, asset_roots=None: "http://127.0.0.1:9999/model/tok/sim.json",
    )
    widget.update_simulation_payload(
        payload_file,
        title="Test</script>Title",
        asset_roots={"atlas_meshes": mesh_dir},
    )
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["asset_roots"] == {"atlas_meshes": mesh_dir}

    # 2) Ready path uses _js_literal escaping (no raw </script>).
    widget._web_view = _FakeWebView(ready=True)
    widget.update_simulation_payload(
        payload_file,
        title="Test</script>Title",
        asset_roots={"atlas_meshes": mesh_dir},
    )
    js_calls = widget._web_view.page().scripts
    assert any("\\u003c/script\\u003e" in code for code in js_calls)

    # 3) update_realtime_data uses _js_literal escaping.
    widget.update_realtime_data(
        QtGui.QImage(),
        [{"behavior": "</script>", "confidence": 0.9}],
    )
    assert any(
        "\\u003c/script\\u003e" in code for code in widget._web_view.page().scripts
    )

    # 4) Inspection toolbar buttons are present in generated HTML.
    html = widget._build_viewer_html(
        title="test.stl",
        model_url="http://127.0.0.1:9999/model/tok/test.stl",
        model_ext=".stl",
        status_text="Loading",
        hints_text="Hints",
    )
    assert 'id="btnToggleWireframe"' in html
    assert 'id="btnPointSizeDown"' in html
    assert 'id="btnPointSizeUp"' in html


def test_threejs_manager_cache_hashes_prevent_same_name_directory_collisions(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()
    win = QtWidgets.QWidget()
    manager = ThreeJsManager(win, QtWidgets.QStackedWidget(win))

    dir_a = tmp_path / "dataset_a"
    dir_b = tmp_path / "dataset_b"
    dir_a.mkdir()
    dir_b.mkdir()
    zarr_a = dir_a / "volume.zarr"
    zarr_b = dir_b / "volume.zarr"
    zarr_a.mkdir()
    zarr_b.mkdir()

    monkeypatch.setattr(
        manager,
        "_build_zarr_simulation_payload",
        lambda path: {
            "kind": "annolid-simulation-v1",
            "metadata": {"source_path": str(path)},
            "frames": [],
        },
    )

    out_a = manager._resolve_zarr_simulation_payload(zarr_a)
    out_b = manager._resolve_zarr_simulation_payload(zarr_b)
    assert out_a != out_b
    assert json.loads(out_a.read_text(encoding="utf-8"))["metadata"][
        "source_path"
    ] == str(zarr_a)
    assert json.loads(out_b.read_text(encoding="utf-8"))["metadata"][
        "source_path"
    ] == str(zarr_b)


def test_threejs_viewer_js_has_hardened_point_cloud_stl_ply_and_cleanup_contracts() -> (
    None
):
    repo_root = Path(__file__).resolve().parents[1]
    js_source = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.js"
    ).read_text(encoding="utf-8")

    # Binary GS-PLY header & type-aware parser (CRLF-safe, bounds-safe, endianness-aware)
    assert "const parsePlyHeaderMetadata = (buffer) =>" in js_source
    assert (
        "const readPlyScalar = (dataView, byteOffset, propType, littleEndian) =>"
        in js_source
    )
    assert "buffer.byteLength - header.bodyOffset" in js_source

    # Vertex color support & DoubleSide for STL and PLY
    assert "const normalizeVertexColors = (geometry) =>" in js_source
    assert "const sanitizeGeometryPositions = (geometry) =>" in js_source
    assert "const computeAdaptivePointSize = (geometry, pointCount = 0) =>" in js_source
    assert "vertexColors: hasVertexColors" in js_source
    assert "side: THREE.DoubleSide" in js_source

    # Quoted CSV + RGB/intensity delimited point cloud parser
    assert "const splitDelimitedLine = (line, isCsv) =>" in js_source
    assert "const sampleScalarRampRgb = (tRaw) =>" in js_source

    # Helper-excluded bounding box, recursive disposal, ResizeObserver, wireframe & point size controls
    assert "const computeContentBounds = (targetObj) =>" in js_source
    assert "const disposeMaterialResources = (mat) =>" in js_source
    assert "rootNode.traverse((node) =>" in js_source
    assert "new ResizeObserver(" in js_source
    assert "btnToggleWireframe" in js_source
    assert "adjustPointCloudSize" in js_source
    assert 'window.removeEventListener("resize", onLayoutResize);' in js_source


def test_depth_write_point_cloud_csv_filters_non_finite_and_handles_region_mismatch(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    from annolid.depth.run import _write_point_cloud_csv

    pts = np.array([[1.0, 2.0, 3.0], [np.nan, 0.0, 0.0]], dtype=np.float32)
    intensity = np.array([[3.0], [np.inf]], dtype=np.float32)
    colors = np.array([[255, 10, 20], [0, 0, 0]], dtype=np.uint8)

    out_ok = tmp_path / "depth_ok.csv"
    _write_point_cloud_csv(
        out_ok,
        pts,
        intensity,
        colors=colors,
        region_labels=np.array(["Cortex A, Left", "dropped"], dtype=object),
    )
    cloud = read_delimited_point_cloud(out_ok)
    assert cloud.points.shape == (1, 3)
    assert cloud.regions == ["Cortex A, Left"]
    assert cloud.colors is not None and cloud.colors.tolist() == [[255, 10, 20]]

    # Mismatched region label count logs a warning and still writes valid CSV.
    out_mismatch = tmp_path / "depth_mismatch.csv"
    _write_point_cloud_csv(
        out_mismatch,
        pts,
        intensity,
        colors=colors,
        region_labels=np.array(["only_one"], dtype=object),
    )
    cloud_m = read_delimited_point_cloud(out_mismatch)
    assert cloud_m.points.shape == (1, 3)
    assert cloud_m.regions is None


def test_read_stl_mesh_rejects_truncated_binary_stl(tmp_path: Path) -> None:
    bad_stl = tmp_path / "truncated.stl"
    header = b"Annolid binary STL".ljust(80, b"\x00")
    bad_stl.write_bytes(header + struct.pack("<I", 10) + b"\x00" * 36)
    with pytest.raises(ValueError, match="Truncated or malformed binary STL"):
        read_stl_mesh(bad_stl)


def test_brain_3d_smoothing_preserves_anatomical_section_extent() -> None:
    pages = [
        {
            "page_index": 0,
            "shapes": [
                {
                    "label": "cortex",
                    "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "description": "",
                    "visible": True,
                }
            ],
        },
        {
            "page_index": 1,
            "shapes": [
                {
                    "label": "cortex",
                    "points": [[5, 3], [15, 3], [15, 13], [5, 13]],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "description": "",
                    "visible": True,
                }
            ],
        },
        {
            "page_index": 2,
            "shapes": [
                {
                    "label": "cortex",
                    "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "description": "",
                    "visible": True,
                }
            ],
        },
    ]
    model = build_brain_3d_model(pages, Brain3DConfig(point_count=8))
    raw_mesh = export_brain_model_mesh(model, smoothing=None)
    smooth_mesh = export_brain_model_mesh(model, smoothing=0.6)
    key = next(iter(raw_mesh.regions.keys()))
    raw_secs = [v[0] for v in raw_mesh.regions[key]["vertices"]]
    smooth_secs = [v[0] for v in smooth_mesh.regions[key]["vertices"]]
    assert min(smooth_secs) == pytest.approx(min(raw_secs), abs=1e-6)
    assert max(smooth_secs) == pytest.approx(max(raw_secs), abs=1e-6)


def test_offline_threejs_loaders_asset_server_and_aliases() -> None:
    from annolid.core.agent.gui_backend.commands import _THREEJS_EXAMPLE_ALIASES
    from annolid.gui.widgets.ai_chat_viewer_mixin import AIChatViewerCitationsMixin

    assert "annolid_3d_loaders.js" in srv._THREEJS_ALLOWED_ASSETS
    code, headers, body = _run_handler("/threejs/annolid_3d_loaders.js")
    assert code == 200
    assert headers.get("Content-Type") == "application/javascript"
    assert b"export function parseSTLBuffer" in body
    assert b"export function parsePLYBuffer" in body
    assert b"export function parseOBJText" in body
    assert b"export function parseGLBBuffer" in body

    assert _THREEJS_EXAMPLE_ALIASES["torus_knot_stl"] == "torus_knot_stl"
    assert _THREEJS_EXAMPLE_ALIASES["stl"] == "torus_knot_stl"
    assert (
        AIChatViewerCitationsMixin._normalize_threejs_example_input("stl")
        == "torus_knot_stl"
    )
    assert (
        AIChatViewerCitationsMixin._normalize_threejs_example_input("torus knot")
        == "torus_knot_stl"
    )

    repo_root = Path(__file__).resolve().parents[1]
    viewer_js = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.js"
    ).read_text(encoding="utf-8")
    assert '"./three.module.min.js"' in viewer_js
    assert '"./three_orbit_controls.min.js"' in viewer_js
    assert '"./annolid_3d_loaders.js"' in viewer_js
    assert "importWithTimeout(" in viewer_js
    assert "parseGLBBuffer(buffer, THREE)" in viewer_js

    worker_js = (
        repo_root / "annolid" / "gui" / "assets" / "threejs" / "parser.worker.js"
    ).read_text(encoding="utf-8")
    assert "function _buildOfflinePapaFallback()" in worker_js
    assert "self.Papa = _buildOfflinePapaFallback();" in worker_js


def test_offline_js_3d_parsers_execute_on_stl_ply_obj_and_glb(tmp_path: Path) -> None:
    import shutil
    import subprocess

    jsc = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
    if not Path(jsc).is_file():
        jsc = shutil.which("jsc") or ""
    if not jsc:
        pytest.skip("JavaScriptCore (jsc) is not available on this platform.")

    repo_root = Path(__file__).resolve().parents[1]
    loaders_js = (
        repo_root / "annolid" / "gui" / "assets" / "threejs" / "annolid_3d_loaders.js"
    )
    rat_glb = repo_root / "annolid" / "gui" / "assets" / "threejs" / "rat_v2_skin.glb"

    # Generate real Python STL & PLY fixtures to test cross-language round-trip in JS.
    stl_path = generate_threejs_example("torus_knot_stl", tmp_path)
    ply_path = write_ply_point_cloud(
        tmp_path / "cloud.ply",
        np.array([[1.0, 2.0, 3.0], [-4.0, 5.5, 6.0]], dtype=np.float32),
        colors=np.array([[255, 0, 128], [0, 255, 64]], dtype=np.uint8),
        binary=True,
    )
    # Build a 1-triangle colored binary STL (VisCAM bit 15 set).
    colored_stl = tmp_path / "colored.stl"
    attr_red = 0x8000 | (31 << 10)  # pure red in 5-5-5 RGB
    colored_stl.write_bytes(
        b"Annolid color STL".ljust(80, b"\x00")
        + struct.pack("<I", 1)
        + struct.pack(
            "<12fH",
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            attr_red,
        )
    )
    trunc_stl = tmp_path / "trunc.stl"
    trunc_stl.write_bytes(
        b"Annolid bad STL".ljust(80, b"\x00") + struct.pack("<I", 5) + b"\x00" * 16
    )

    # Convert ES module `export function` to plain function declarations for JSC Function eval.
    module_src = loaders_js.read_text(encoding="utf-8").replace(
        "export function ", "function "
    )
    harness_path = tmp_path / "run_js_parsers.js"
    harness_path.write_text(
        module_src
        + "\n"
        + f"""
const stlBytes = read({json.dumps(str(stl_path))}, "binary");
const stlParsed = parseSTLBuffer(stlBytes);
if (stlParsed.positions.length < 900) throw new Error("STL too small: " + stlParsed.positions.length);

const colorStlParsed = parseSTLBuffer(read({json.dumps(str(colored_stl))}, "binary"));
if (!colorStlParsed.hasColors || !colorStlParsed.colors) throw new Error("Colored STL colors missing");
if (Math.abs(colorStlParsed.colors[0] - 1.0) > 1e-4 || colorStlParsed.colors[1] > 1e-4) {{
  throw new Error("Unexpected STL facet RGB: " + colorStlParsed.colors.slice(0, 3));
}}

let truncCaught = false;
try {{
  parseSTLBuffer(read({json.dumps(str(trunc_stl))}, "binary"));
}} catch (err) {{
  truncCaught = String(err.message).includes("Truncated");
}}
if (!truncCaught) throw new Error("Expected truncated STL error");

const plyParsed = parsePLYBuffer(read({json.dumps(str(ply_path))}, "binary"));
if (plyParsed.positions.length !== 6) throw new Error("PLY vertex count mismatch");
if (!plyParsed.colors || Math.abs(plyParsed.colors[0] - 1.0) > 1e-4 || Math.abs(plyParsed.colors[4] - 1.0) > 1e-4) {{
  throw new Error("PLY color mismatch");
}}

const mtls = parseMTLText("newmtl wing\\nKd 0.8 0.6 0.4\\nd 0.4\\n");
if (!mtls.wing || Math.abs(mtls.wing.opacity - 0.4) > 1e-5) throw new Error("MTL parse failed");

const objGroups = parseOBJText("o region_a\\nusemtl wing\\nv 0 0 0\\nv 1 0 0\\nv 1 1 0\\nv 0 1 0\\nf 1 2 3 4\\n");
if (objGroups.length !== 1 || objGroups[0].name !== "region_a" || objGroups[0].positions.length !== 18) {{
  throw new Error("OBJ parse failed");
}}

const stubTHREE = {{
  DoubleSide: 2,
  Color: class {{ constructor(r,g,b) {{ this.r=r; this.g=g; this.b=b; }} }},
  Vector3: class {{ set(x,y,z){{this.x=x;this.y=y;this.z=z;}} }},
  Quaternion: class {{ set(x,y,z,w){{this.x=x;this.y=y;this.z=z;this.w=w;}} }},
  Matrix4: class {{ fromArray(){{return this;}} decompose(){{}} }},
  BufferAttribute: class {{ constructor(arr, itemSize){{this.array=arr; this.itemSize=itemSize; this.count=arr.length/itemSize;}} }},
  BufferGeometry: class {{
    constructor(){{this.attributes={{}}; this.index=null;}}
    setAttribute(k,v){{this.attributes[k]=v;}}
    getAttribute(k){{return this.attributes[k];}}
    setIndex(v){{this.index=v;}}
    computeVertexNormals(){{}}
  }},
  MeshStandardMaterial: class {{ constructor(p){{Object.assign(this,p);}} }},
  PointsMaterial: class {{ constructor(p){{Object.assign(this,p);}} }},
  Mesh: class {{ constructor(g,m){{this.geometry=g; this.material=m; this.isMesh=true;}} }},
  Points: class {{ constructor(g,m){{this.geometry=g; this.material=m; this.isPoints=true;}} }},
  Group: class {{
    constructor(){{this.children=[]; this.position=new stubTHREE.Vector3(); this.quaternion=new stubTHREE.Quaternion(); this.scale=new stubTHREE.Vector3();}}
    add(c){{this.children.push(c);}}
    traverse(fn){{fn(this); for(const c of this.children){{if(c.traverse) c.traverse(fn); else fn(c);}}}}
  }},
}};
const glbRoot = parseGLBBuffer(read({json.dumps(str(rat_glb))}, "binary"), stubTHREE);
let glbVerts = 0;
glbRoot.traverse((n) => {{
  if (n.isMesh && n.geometry && n.geometry.attributes.position) {{
    glbVerts += n.geometry.attributes.position.count;
  }}
}});
if (glbVerts < 1000) throw new Error("Expected Rat v2 GLB vertices > 1000, got " + glbVerts);
print("OFFLINE_3D_PARSERS_OK verts=" + glbVerts);
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [jsc, str(harness_path)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"JSC failed: {proc.stdout}\n{proc.stderr}"
    assert "OFFLINE_3D_PARSERS_OK" in proc.stdout
