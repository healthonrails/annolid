from annolid.gui.threejs_support import supports_threejs_canvas
from pathlib import Path


def test_supports_threejs_canvas_known_extensions():
    assert supports_threejs_canvas("model.stl")
    assert supports_threejs_canvas("mesh.obj")
    assert supports_threejs_canvas("cloud.ply")
    assert supports_threejs_canvas("avatar.glb")
    assert supports_threejs_canvas("scene.gltf")
    assert supports_threejs_canvas("points.csv")
    assert supports_threejs_canvas("points.xyz")
    assert supports_threejs_canvas("panorama.jpg")
    assert supports_threejs_canvas("panorama.jpeg")
    assert supports_threejs_canvas("panorama.png")
    assert supports_threejs_canvas("panorama.webp")
    assert supports_threejs_canvas("atlas_interleaved_30um_image.zarr")
    assert supports_threejs_canvas("volume.tif")
    assert supports_threejs_canvas("volume.tiff")


def test_supports_threejs_canvas_rejects_unknown_extensions():
    assert not supports_threejs_canvas("volume.nii.gz")
    assert not supports_threejs_canvas("anything")


def test_flybody_part_loader_accepts_parts_without_explicit_type():
    repo_root = Path(__file__).resolve().parents[1]
    js_path = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.js"
    )
    source = js_path.read_text(encoding="utf-8")

    assert 'if (part && (!part.type || part.type === "obj"))' in source


def test_simulation_loader_preserves_world_coordinates_and_exposes_flybody_controls():
    repo_root = Path(__file__).resolve().parents[1]
    js_path = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.js"
    )
    source = js_path.read_text(encoding="utf-8")

    assert "addLoadedObject(simulationRoot)" not in source
    assert "annolid://flybody-live/" in source
    assert "annolidThreeFlybodyControls" in source
    assert '["forage_walk", "forage"' in source
    assert '["backward_walk", "backward"' in source
    assert '["grooming", "groom"' in source
    assert '["escape_takeoff", "escape"' in source
    assert "simulationBodyPartsRoot.rotation.set(-Math.PI / 2, 0, 0);" in source
    assert "Brain Circuit:" in source
    assert "LIF Spikes:" in source


def test_simulation_loader_reuses_flybody_mesh_between_motion_updates():
    repo_root = Path(__file__).resolve().parents[1]
    js_path = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.js"
    )
    source = js_path.read_text(encoding="utf-8")

    assert 'let simulationMeshKey = "";' in source
    assert 'let simulationEnvironmentKey = "";' in source
    assert "const shouldReloadMesh = nextMeshKey !== simulationMeshKey;" in source
    assert (
        "const shouldReloadEnvironment = nextEnvironmentKey !== simulationEnvironmentKey;"
        in source
    )
    assert "simulationMeshKey = nextMeshKey;" in source
    assert "simulationEnvironmentKey = nextEnvironmentKey;" in source


def test_flybody_controls_snap_under_toolbar_and_are_draggable():
    repo_root = Path(__file__).resolve().parents[1]
    js_path = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.js"
    )
    css_path = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.css"
    )
    js_source = js_path.read_text(encoding="utf-8")
    css_source = css_path.read_text(encoding="utf-8")

    assert "positionFlybodyControls" in js_source
    assert "Drag to move FlyBody controls" in js_source
    assert "cursor: move;" in css_source
    assert "touch-action: none;" in css_source


def test_threejs_viewer_supports_360_equirectangular_images():
    repo_root = Path(__file__).resolve().parents[1]
    js_path = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.js"
    )
    source = js_path.read_text(encoding="utf-8")

    assert "isPanoramaImageExt" in source
    assert "SphereGeometry(500, 64, 40)" in source
    assert "Loaded 360 panorama" in source


def test_threejs_viewer_supports_zarr_gaussian_splat_render_mode():
    repo_root = Path(__file__).resolve().parents[1]
    js_path = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.js"
    )
    source = js_path.read_text(encoding="utf-8")

    assert "gaussian_splatting" in source
    assert "renderZarrGaussianSplatPoints" in source
    assert "THREE.AdditiveBlending" in source
    assert "annolidThreeVolumePanel" in source
    assert "getVolumeRenderDefaults" in source
    assert "decodeVolumeGrid" in source
    assert "Data3DTexture" in source
    assert "renderVolumePanel" in source
    assert "volumeHistogramCanvas" in source
    assert "loadPersistedVolumeState" in source
    assert "window.localStorage" in source
    assert "isVolumePointVisible" in source
    assert "volumeClipAxis" in source
    assert "nissl_sections" in source
    assert "myelin_sections" in source
    assert "section_ink" in source
    assert "getZarrSectionTexture" in source
    assert "applyVolumeSceneStyle" in source
    assert "renderVolumeSlabPlane" in source
    assert "renderVolumeRaymarch" in source
    assert 'adapter === "tiff-volume"' in source
    assert 'adapter === "zarr-volume" || adapter === "tiff-volume"' in source
    assert "fitCameraToVolumeSlab" in source
    assert "volume_grid_base64" in source
    assert "volumeHistologyDefaults" in source
    assert "histology_defaults" in source
    assert "napari_reference" in source
    assert "Napari Reference" in source
    assert 'value="raymarch"' in source
    assert "volumeSectionEmphasis" in source
    assert "resolveAutoSectionEmphasis" in source
    assert "volumeRaymarchSteps" in source
    assert "volumeRaymarchGradientOpacity" in source
    assert "volumeRaymarchShading" in source
    assert "volumeQuickPresetCinematic" in source
    assert "requestVolumeRender" in source
    assert "WebGPURenderer" in source
    assert "data-threejs-renderer" in source
    assert "updateAdaptiveRaymarchQuality" in source
    assert "adaptiveRaymarchFactor" in source
    assert "u_useGradientOpacity" in source
    assert "u_useShading" in source
    assert "interleaved_detected" in source
    assert "volumeFocusSlab" in source
    assert "getVolumeOverlayLayers" in source
    assert "metadata.volume_layers" in source
    assert "getVolumeLayerEntries" in source
    assert "rebuildVolumeLayerUI" in source
    assert "volumeLayerState" in source
    assert "atlasRegionState" in source
    assert "getAtlasRegionEntries" in source
    assert "three-atlas-search" in source
    assert "updateAtlasMeshOverlay" in source
    assert "atlasMeshRoot" in source
    assert "getAtlasDisplayRgba" in source
    assert "sampleAtlasRegionFromVolumeIntersection" in source
    assert "showAtlasRegionTooltip" in source
    assert "annolidThreeAtlasHover" in source
    assert "labelBoundaryStrength" in source
    assert "surfaceWeight" in source
    assert "syncAtlasMeshOverlays" in source
    assert "buildAtlasMeshGuideVolumeState" in source
    assert "meshVisible: false" in source
    assert "nextState.opacity = Math.min" not in source
    assert "getAtlasMeshCropTransform" in source
    assert "transformAtlasMeshToCroppedVolume" in source
    assert "atlas_mesh_coordinate_space" in source
    assert "atlas_zyx_um" in source
    assert "computeVertexNormals" in source
    assert "flatShading = false" in source
    assert "setAllAtlasMeshesVisible" in source
    assert "Show Meshes" in source
    assert "Hide Meshes" in source
    assert "updateAtlasMeshDebugState" in source
    assert "__annolidThreeAtlasMeshDebug" in source
    assert "threejsAtlasMeshDebug" in source
    assert "currentState.meshVisible !== true" in source
    assert (
        'mesh.renderOrder = isLabelVolume || layerRole === "annotation" ? 20 : 10'
        in source
    )
    assert "depthTest: !isLabelVolume" in source
    assert "applyVolumeOrientationToGroup" in source
    assert 'orientation === "asr"' in source
    assert "createVolumeLayerGroup(layerMetadata" in source
    assert "renderVolumeLayer" in source
    assert "trackActiveMaterial: true" in source
    assert "trackActiveMaterial: false" in source
    css_source = (
        repo_root
        / "annolid"
        / "gui"
        / "assets"
        / "threejs"
        / "annolid_threejs_viewer.css"
    ).read_text(encoding="utf-8")
    assert "cursor: move;" in css_source
    assert ".three-volume-card" in css_source
    assert ".three-volume-quick-presets" in css_source
    assert "three-layer-row" in css_source
    assert "three-layer-action" in css_source
    assert "three-atlas-region-row" in css_source
    assert "three-atlas-mesh-action" in css_source
    assert "#annolidThreeAtlasHover" in css_source
    assert ".three-atlas-hover-acronym" in css_source


def test_threejs_navigation_classification_blocks_ssrf_and_unsafe_schemes():
    from annolid.gui.widgets.threejs_viewer import _classify_threejs_navigation

    # Trusted loopback and annolid:// IPC remain allowed/routed.
    assert _classify_threejs_navigation("http://127.0.0.1:8123/threejs/x.html", "") == (
        "allow",
        (),
    )
    assert _classify_threejs_navigation(
        "annolid://flybody-live/start?behavior=grooming",
        "http://127.0.0.1:8123/",
    ) == ("flybody", ("start", "grooming"))
    assert _classify_threejs_navigation(
        "annolid://brain3d-select?region_id=315",
        "http://127.0.0.1:8123/",
    ) == ("brain3d", ("315",))

    # Untrusted origin for annolid:// IPC is blocked.
    assert _classify_threejs_navigation(
        "annolid://flybody-live/start?behavior=grooming",
        "https://evil.example/",
    ) == ("block", ())

    # Unsafe schemes, null bytes, cloud metadata, and remote->loopback are blocked.
    for target, current in [
        ("file:///etc/passwd", "http://127.0.0.1:8123/"),
        ("javascript:alert(1)", "http://127.0.0.1:8123/"),
        ("data:text/html,<script>alert(1)</script>", "http://127.0.0.1:8123/"),
        ("http://169.254.169.254/latest/meta-data/", "http://127.0.0.1:8123/"),
        ("http://127.0.0.1:8123/model/tok/a.glb", "https://evil.example/"),
        ("http://127.0.0.1:8123/\x00bad", "http://127.0.0.1:8123/"),
    ]:
        assert _classify_threejs_navigation(target, current) == ("block", ())


def test_threejs_viewer_local_importmap_token_lifecycle_and_safe_callbacks(
    tmp_path: Path, monkeypatch
):
    import pytest
    from qtpy import QtCore, QtGui, QtWidgets
    from annolid.gui.widgets.threejs_viewer import ThreeJsViewerWidget

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    stl_a = tmp_path / "a.stl"
    stl_b = tmp_path / "b.stl"
    sim_a = tmp_path / "sim.json"
    stl_a.write_bytes(b"solid a\nendsolid a\n")
    stl_b.write_bytes(b"solid b\nendsolid b\n")
    sim_a.write_text('{"kind":"annolid-simulation-v1","frames":[]}', encoding="utf-8")

    class _RecordingPage:
        def __init__(self) -> None:
            self.scripts: list[str] = []
            self.pending_callbacks: list = []

        def runJavaScript(self, script: str, callback=None) -> None:  # noqa: N802
            self.scripts.append(script)
            if callback is not None:
                self.pending_callbacks.append(callback)

    class _RecordingWebView:
        def __init__(self) -> None:
            self._page = _RecordingPage()
            self.html_calls: list[tuple[str, str]] = []
            self.url_calls: list[str] = []

        def page(self):
            return self._page

        def setHtml(self, html_doc: str, base_url=None) -> None:  # noqa: N802
            self.html_calls.append(
                (html_doc, base_url.toString() if base_url is not None else "")
            )

        def setUrl(self, qurl: QtCore.QUrl) -> None:  # noqa: N802
            self.url_calls.append(qurl.toString())

    widget = ThreeJsViewerWidget.__new__(ThreeJsViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    widget._web_view = _RecordingWebView()
    widget._web_profile = None
    widget._url_request_interceptor = None
    widget._current_path = None
    widget._active_model_url = None
    widget._load_generation = 0
    widget._closing = False
    widget._realtime_frame_inflight = False
    widget._realtime_frame_sent_at = 0.0

    unregistered: list[str] = []
    counter = {"n": 0}

    def _fake_register(path: Path, asset_roots=None) -> str:
        del asset_roots
        counter["n"] += 1
        return f"http://127.0.0.1:9999/model/tok{counter['n']}/{path.name}"

    monkeypatch.setattr(
        "annolid.gui.widgets.threejs_viewer._ensure_threejs_http_server",
        lambda: "http://127.0.0.1:9999",
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.threejs_viewer._register_threejs_http_model",
        _fake_register,
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.threejs_viewer._unregister_threejs_http_model",
        unregistered.append,
    )

    # Local-first importmap points bare "three" to bundled local module.
    widget.load_model(stl_a)
    html_doc, _base = widget._web_view.html_calls[-1]
    assert "./threejs/three.module.min.js" in html_doc

    # Reloading another model unregisters the previous token.
    widget.load_model(stl_b)
    assert unregistered == ["http://127.0.0.1:9999/model/tok1/a.stl"]

    # load_url rejects unsafe targets and accepts loopback.
    with pytest.raises(ValueError, match="Blocked unsafe URL"):
        widget.load_url("file:///etc/passwd")
    with pytest.raises(ValueError, match="Blocked unsafe URL"):
        widget.load_url("http://169.254.169.254/latest/meta-data/")
    widget.load_url("http://127.0.0.1:9999/threejs/two_mice.html")
    assert (
        widget._web_view.url_calls[-1] == "http://127.0.0.1:9999/threejs/two_mice.html"
    )
    assert unregistered[-1] == "http://127.0.0.1:9999/model/tok2/b.stl"

    # Real-time JPEG frames drop intermediate frames while one is in flight.
    img = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor("red"))
    before_scripts = len(widget._web_view.page().scripts)
    widget.update_realtime_data(img, [{"behavior": "walk", "confidence": 0.9}])
    widget.update_realtime_data(img, [{"behavior": "walk", "confidence": 0.95}])
    assert len(widget._web_view.page().scripts) == before_scripts + 1
    # Completing the JS callback unlocks the next frame.
    widget._web_view.page().pending_callbacks.pop()(None)
    widget.update_realtime_data(img, [{"behavior": "groom", "confidence": 0.8}])
    assert len(widget._web_view.page().scripts) == before_scripts + 2

    # Stale async update_simulation_payload callback after clear/close is ignored safely.
    widget.update_simulation_payload(sim_a, title="Live")
    stale_cb = widget._web_view.page().pending_callbacks.pop()
    scripts_before_clear = len(widget._web_view.page().scripts)
    widget.clear_model()
    assert unregistered[-1] == "http://127.0.0.1:9999/model/tok3/sim.json"
    stale_cb(True)
    assert len(widget._web_view.page().scripts) == scripts_before_clear

    # Pose skeleton HTML uses /threejs/ bundle path, resize handler, and visibility pause.
    pose_html = ThreeJsViewerWidget.build_3d_pose_skeleton_html(
        {"keypoints": ["nose"], "edges": [], "frames": []}
    )
    assert "./threejs/three.module.min.js" in pose_html
    assert "window.addEventListener('resize', onResize)" in pose_html
    assert "window.__annolidSetViewerActive" in pose_html
    assert "beforeunload" in pose_html


def test_threejs_assets_pause_when_hidden_and_loaders_guard_malformed_inputs():
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    assets_dir = repo_root / "annolid" / "gui" / "assets" / "threejs"

    viewer_js = (assets_dir / "annolid_threejs_viewer.js").read_text(encoding="utf-8")
    assert "window.__annolidEnableExperimentalWebGpu === true" in viewer_js
    assert "window.__annolidSetViewerActive =" in viewer_js
    assert (
        'document.addEventListener("visibilitychange", syncViewerRenderLoop)'
        in viewer_js
    )
    assert (
        'document.removeEventListener("visibilitychange", syncViewerRenderLoop)'
        in viewer_js
    )

    swarm_html = (assets_dir / "swarm_visualizer.html").read_text(encoding="utf-8")
    assert "particles.geometry" not in swarm_html
    assert "detailName.innerHTML" not in swarm_html
    assert "div.innerHTML" not in swarm_html
    assert "function disposeAgentResources(" in swarm_html
    assert "window.__annolidSetViewerActive =" in swarm_html
    assert (
        "document.addEventListener('visibilitychange', syncSwarmActivity)" in swarm_html
    )

    for scene_file in ("two_mice_scene.js", "rat_ncap_scene.js"):
        src = (assets_dir / scene_file).read_text(encoding="utf-8")
        assert "window.__annolidSetViewerActive =" in src
        assert "visibilitychange" in src

    # Offline GLB fast-path skips remote CDN GLTFLoader timeout when offline.
    assert "navigator.onLine === false" in viewer_js

    # Legacy points_3d.html pauses on visibility/deactivation, cleans resize, and has offline CSV fallback.
    points_html = (assets_dir / "points_3d.html").read_text(encoding="utf-8")
    assert "window.__annolidSetViewerActive =" in points_html
    assert 'document.addEventListener("visibilitychange", syncMainLoop)' in points_html
    assert (
        'document.removeEventListener("visibilitychange", syncMainLoop)' in points_html
    )
    assert 'window.removeEventListener("resize", onWindowResize)' in points_html
    assert "function _buildInlineOfflinePapa()" in points_html

    node = shutil.which("node")
    if node:
        loaders_uri = (assets_dir / "annolid_3d_loaders.js").resolve().as_uri()
        probe = f"""
import {{ parsePLYBuffer, parseGLBBuffer }} from {loaders_uri!r};

// 1. Negative PLY element count must be rejected cleanly.
const badPly = new TextEncoder().encode("ply\\nformat ascii 1.0\\nelement vertex -5\\nend_header\\n");
let plyRejected = false;
try {{
  parsePLYBuffer(badPly.buffer);
}} catch (e) {{
  plyRejected = /Invalid PLY element count/i.test(String(e));
}}
if (!plyRejected) throw new Error("Expected negative PLY count to throw");

// 2. Cyclic glTF node graph must not overflow call stack.
const gltf = {{
  asset: {{ version: "2.0" }},
  scene: 0,
  scenes: [{{ nodes: [0] }}],
  nodes: [{{ name: "a", children: [1] }}, {{ name: "b", children: [0] }}],
}};
const jsonBytes = new TextEncoder().encode(JSON.stringify(gltf));
const paddedJsonLen = (jsonBytes.length + 3) & ~3;
const totalLen = 12 + 8 + paddedJsonLen + 8 + 4;
const buf = new ArrayBuffer(totalLen);
const dv = new DataView(buf);
const u8 = new Uint8Array(buf);
dv.setUint32(0, 0x46546c67, true);
dv.setUint32(4, 2, true);
dv.setUint32(8, totalLen, true);
dv.setUint32(12, paddedJsonLen, true);
dv.setUint32(16, 0x4e4f534a, true);
u8.set(jsonBytes, 20);
for (let i = jsonBytes.length; i < paddedJsonLen; i++) u8[20 + i] = 0x20;
const binOff = 20 + paddedJsonLen;
dv.setUint32(binOff, 4, true);
dv.setUint32(binOff + 4, 0x004e4942, true);

class MockGroup {{
  constructor() {{
    this.children = [];
    this.position = {{ set() {{}} }};
    this.quaternion = {{ set() {{}} }};
    this.scale = {{ set() {{}} }};
  }}
  add(c) {{ this.children.push(c); }}
}}
const root = parseGLBBuffer(buf, {{ Group: MockGroup }});
if (!root || root.children.length !== 1) throw new Error("Expected acyclic traversal of cyclic GLB");
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


def test_threejs_viewer_widget_live_webengine_security_and_sethtml(
    tmp_path: Path, monkeypatch
):
    import contextlib
    import gc
    import os
    import pytest
    from qtpy import QtCore, QtWidgets
    from annolid.gui.threejs_examples import default_threejs_examples_dir
    from annolid.gui.widgets.threejs_viewer import (
        ThreeJsViewerWidget,
        _ensure_webengine_loaded,
    )

    # Private temp dir permissions for Three.js examples (0o700 on POSIX).
    examples_dir = default_threejs_examples_dir()
    assert examples_dir.is_dir()
    if os.name != "nt":
        assert (examples_dir.stat().st_mode & 0o777) == 0o700

    if not _ensure_webengine_loaded():
        pytest.skip("QtWebEngine unavailable in this environment")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = ThreeJsViewerWidget()
    try:
        assert widget.webengine_available is True
        assert widget._web_profile is not None
        assert widget._url_request_interceptor is not None

        page = widget._web_view.page()
        assert page is not None

        def _await_load(trigger_fn) -> tuple[bool, str]:
            loop = QtCore.QEventLoop()
            state = {"ok": False, "html": ""}

            def _on_loaded(ok: bool) -> None:
                state["ok"] = bool(ok)
                page.toHtml(lambda h: (state.__setitem__("html", h), loop.quit()))

            page.loadFinished.connect(_on_loaded)
            timer = QtCore.QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(loop.quit)
            timer.start(8000)
            try:
                trigger_fn()
                loop.exec()
            finally:
                timer.stop()
                timer.deleteLater()
                with contextlib.suppress(Exception):
                    page.loadFinished.disconnect(_on_loaded)
            return bool(state["ok"]), str(state["html"])

        # Avoid starting a loopback socket inside sandboxed CI while exercising real widget methods.
        monkeypatch.setattr(
            "annolid.gui.widgets.threejs_viewer._ensure_threejs_http_server",
            lambda: "http://127.0.0.1:9999",
        )
        monkeypatch.setattr(
            "annolid.gui.widgets.threejs_viewer._register_threejs_http_model",
            lambda p, asset_roots=None: f"http://127.0.0.1:9999/model/live/{p.name}",
        )
        monkeypatch.setattr(
            "annolid.gui.widgets.threejs_viewer._unregister_threejs_http_model",
            lambda _u: None,
        )

        # 1. Real widget.load_model() routes through page.setHtml and renders viewer DOM.
        stl_path = tmp_path / "live_cube.stl"
        stl_path.write_text("solid c\nendsolid c\n", encoding="utf-8")
        ok_model, html_model = _await_load(lambda: widget.load_model(stl_path))
        assert ok_model is True
        assert "annolidThreeCanvas" in html_model
        assert "annolidThreeToolbar" in html_model

        # 2. Real widget.load_3d_pose_skeleton() renders skeleton HUD via _set_viewer_html.
        ok_pose, html_pose = _await_load(
            lambda: widget.load_3d_pose_skeleton(
                {
                    "keypoints": ["nose", "tail"],
                    "edges": [[0, 1]],
                    "frames": [
                        {"frame": 0, "time_s": 0.0, "points": [[0, 0, 0], [1, 0, 0]]}
                    ],
                },
                title="Live Skeleton",
            )
        )
        assert ok_pose is True
        assert "Live Skeleton" in html_pose
        assert "scrubber" in html_pose

        # 3. Real widget.clear_model() and widget.init_viewer() succeed cleanly.
        ok_clear, _ = _await_load(widget.clear_model)
        assert ok_clear is True
        ok_init, html_init = _await_load(widget.init_viewer)
        assert ok_init is True
        assert "annolidThreeCanvas" in html_init

        # 4. Direct untrusted data:text/html and file:// navigations remain blocked.
        nav_enum = getattr(type(page), "NavigationType", type(page))
        link_nav = getattr(nav_enum, "NavigationTypeLinkClicked", 0)
        assert (
            page.acceptNavigationRequest(
                QtCore.QUrl("data:text/html,<h1>evil</h1>"), link_nav, True
            )
            is False
        )
        assert (
            page.acceptNavigationRequest(
                QtCore.QUrl("file:///etc/passwd"), link_nav, True
            )
            is False
        )

        # 5. Certificate errors are rejected explicitly.
        rejected = {"called": False}

        class _FakeCertError:
            def url(self):
                return QtCore.QUrl("https://bad-cert.example/")

            def rejectCertificate(self):  # noqa: N802
                rejected["called"] = True

        page._on_certificate_error(_FakeCertError())
        assert rejected["called"] is True

        # 6. Drive-by downloads are cancelled cleanly.
        cancelled = {"called": False}

        class _FakeDownload:
            def url(self):
                return QtCore.QUrl("https://evil.example/payload.exe")

            def cancel(self):
                cancelled["called"] = True

        widget._on_download_requested(_FakeDownload())
        assert cancelled["called"] is True
    finally:
        widget.close()
        widget.deleteLater()
        for _ in range(3):
            app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
            app.processEvents()
        gc.collect()
