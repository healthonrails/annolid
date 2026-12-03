"""Wave 3D regression tests: cohort & sim2real decompositions and silent-exception triage."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_sorted_literal_all(module_path: Path, module_obj: Any) -> None:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    all_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    all_node = node.value
                    break
    assert isinstance(all_node, ast.List), (
        f"{module_path} must define a literal list __all__"
    )
    literals: list[str] = []
    for elt in all_node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), (
            f"{module_path} __all__ must contain only string literals"
        )
        literals.append(elt.value)
    assert literals == sorted(literals), (
        f"{module_path} __all__ must be sorted: {literals}"
    )
    assert list(module_obj.__all__) == literals
    for name in literals:
        assert hasattr(module_obj, name), (
            f"{module_path} __all__ entry {name!r} is not defined"
        )


# ---------------------------------------------------------------------------
# 1. Behavior stats & transitions decomposition + backward compatibility
# ---------------------------------------------------------------------------


def test_behavior_stats_and_transitions_direct_imports_and_cohort_reexports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.behavior import cohort, stats, transitions
    from annolid.behavior.time_budget import BehaviorInterval

    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "behavior" / "stats.py",
        stats,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "behavior" / "transitions.py",
        transitions,
    )

    # 100% backward-compatible re-exports on cohort.py (public & private).
    stats_reexports = (
        "_percentile_linear",
        "_dispersion",
        "_benjamini_hochberg",
        "_betainc_cf",
        "_betainc_reg",
        "_gammaincc_reg",
        "_student_t_two_sided_p",
        "_snedecor_f_sf",
        "_chi2_sf_fallback",
        "_midranks_and_ties",
        "_one_way_anova_exact",
        "_mann_whitney_u_exact",
        "_kruskal_wallis_exact",
        "_fisher_exact_2x2",
        "_chi2_contingency_exact",
        "_kaplan_meier_median",
        "_logrank_test",
    )
    for sym in stats_reexports:
        assert getattr(cohort, sym) is getattr(stats, sym), (
            f"cohort.{sym} must re-export stats.{sym}"
        )

    transitions_reexports = (
        "TransitionEdge",
        "compute_transition_matrix",
        "write_transition_matrix_csv",
        "compute_observation_transitions",
        "build_boris_transition_grid",
        "_escape_dot",
        "export_transitions_graphviz_dot",
        "write_transitions_graphviz_dot",
        "_xml_escape",
        "render_transitions_svg",
        "write_transitions_svg",
    )
    for sym in transitions_reexports:
        assert getattr(cohort, sym) is getattr(transitions, sym), (
            f"cohort.{sym} must re-export transitions.{sym}"
        )

    # Statistical parity: SciPy-backed vs pure-Python fallback via cohort._scipy_stats monkeypatch.
    g1 = np.array([1.0, 2.0, 2.5, 3.0], dtype=np.float64)
    g2 = np.array([10.0, 11.5, 12.0, 13.0], dtype=np.float64)
    g3 = np.array([20.0, 21.0, 22.5, 24.0], dtype=np.float64)

    t_scipy, p_t_scipy = stats.welch_t_test(g1, g2)
    f_scipy, p_f_scipy = stats.one_way_anova_exact([g1, g2, g3])
    u_scipy, p_u_scipy = stats.mann_whitney_u_exact(g1, g2)
    h_scipy, p_h_scipy = stats.kruskal_wallis_exact([g1, g2, g3])
    p_fisher_scipy = stats.fisher_exact_2x2(np.array([[4, 0], [1, 3]], dtype=np.int64))
    p_chi2_scipy = stats.chi2_contingency_exact(
        np.array([[10, 2], [4, 8], [1, 11]], dtype=np.int64)
    )
    km_med = stats.kaplan_meier_median([2.0, 4.0, 8.0, 10.0], [True, True, False, True])
    assert km_med == pytest.approx(4.0)
    lr_chi2_scipy, lr_p_scipy = stats.logrank_test(
        {
            "ctrl": [(10.0, True), (20.0, True), (30.0, False)],
            "drug": [(2.0, True), (4.0, True), (5.0, True)],
        },
        ["ctrl", "drug"],
    )
    bh_q = stats.benjamini_hochberg([0.001, 0.04, 0.5])
    assert bh_q[0] <= bh_q[1] <= bh_q[2]

    # Disabling cohort._scipy_stats must engage pure-Python fallbacks inside stats.py too!
    monkeypatch.setattr(cohort, "_scipy_stats", None)
    assert stats.welch_t_test(g1, g2) == pytest.approx((t_scipy, p_t_scipy), rel=1e-9)
    assert stats.one_way_anova_exact([g1, g2, g3]) == pytest.approx(
        (f_scipy, p_f_scipy), rel=1e-9
    )
    assert stats.mann_whitney_u_exact(g1, g2) == pytest.approx(
        (u_scipy, p_u_scipy), rel=1e-9
    )
    assert stats.kruskal_wallis_exact([g1, g2, g3]) == pytest.approx(
        (h_scipy, p_h_scipy), rel=1e-9
    )
    assert stats.fisher_exact_2x2(
        np.array([[4, 0], [1, 3]], dtype=np.int64)
    ) == pytest.approx(p_fisher_scipy, rel=1e-9)
    assert stats.chi2_contingency_exact(
        np.array([[10, 2], [4, 8], [1, 11]], dtype=np.int64)
    ) == pytest.approx(p_chi2_scipy, rel=1e-9)
    assert stats.logrank_test(
        {
            "ctrl": [(10.0, True), (20.0, True), (30.0, False)],
            "drug": [(2.0, True), (4.0, True), (5.0, True)],
        },
        ["ctrl", "drug"],
    ) == pytest.approx((lr_chi2_scipy, lr_p_scipy), rel=1e-9)

    # Transitions module direct end-to-end smoke: matrix -> grid -> DOT -> SVG -> files.
    ivs = [
        BehaviorInterval("m1", "sniff", 0.0, 1.0),
        BehaviorInterval("m1", "attack", 1.2, 3.0),
        BehaviorInterval("m1", "groom", 3.5, 5.0),
    ]
    edges = transitions.compute_observation_transitions(ivs, group_name="trial")
    assert len(edges) == 2
    behaviors, grid = transitions.build_boris_transition_grid(edges, mode="probability")
    assert behaviors == ["attack", "groom", "sniff"]
    assert grid[behaviors.index("sniff")][behaviors.index("attack")] == pytest.approx(
        1.0
    )

    dot_path = transitions.write_transitions_graphviz_dot(
        edges, tmp_path / "transitions.dot"
    )
    svg_path = transitions.write_transitions_svg(edges, tmp_path / "transitions.svg")
    csv_path = transitions.write_transition_matrix_csv(
        edges, tmp_path / "transitions.csv"
    )
    assert "digraph BehavioralTransitions" in dot_path.read_text(encoding="utf-8")
    assert "<svg " in svg_path.read_text(encoding="utf-8")
    assert "FromBehavior" in csv_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Sim2Real playwright_host & exporters decomposition + backward compatibility
# ---------------------------------------------------------------------------


def test_sim2real_exporters_and_playwright_host_reexports_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.sim2real import exporters, generators, playwright_host

    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "sim2real" / "playwright_host.py",
        playwright_host,
    )
    _assert_sorted_literal_all(
        REPO_ROOT / "annolid" / "sim2real" / "exporters.py",
        exporters,
    )

    # 100% backward-compatible re-exports on generators.py (public & private).
    exporter_reexports = (
        "LogCallback",
        "MOUSE_COARSE_ID_TO_NAME",
        "MOUSE_FLIP_IDX",
        "FLY_FLIP_IDX",
        "RAT_FLIP_IDX",
        "_sanitize_stem_token",
        "_emit",
        "_mask_to_polygons",
        "_bbox_from_polygons",
        "_build_labelme_json",
        "_resolve_species_pose_spec",
        "_export_yolo_dataset",
        "_export_coco_keypoints_dataset",
        "_export_coco_seg_dataset",
        "_write_pose_schema_files",
        "_write_preview_assets",
        "_load_real_labelme_records",
        "_finalize_generated_dataset",
    )
    for sym in exporter_reexports:
        assert getattr(generators, sym) is getattr(exporters, sym), (
            f"generators.{sym} must re-export exporters.{sym}"
        )

    host_reexports = (
        "_QuietHTTPRequestHandler",
        "_ThreadingTCPServer",
        "_start_static_server",
    )
    for sym in host_reexports:
        assert getattr(generators, sym) is getattr(playwright_host, sym), (
            f"generators.{sym} must re-export playwright_host.{sym}"
        )

    # Group-aware split prevents oversampled duplicates from leaking across splits.
    records = [
        {"stem": f"real_copy_{i}", "source_group": "real::a"} for i in range(5)
    ] + [{"stem": f"sim_{i}", "source_group": f"sim::{i}"} for i in range(6)]
    val_set, skipped_dups = exporters.split_records_by_source_group(
        records, val_fraction=0.3, seed=7
    )
    real_in_val = [i for i in range(5) if i in val_set]
    real_in_train = [i for i in range(5) if i not in val_set and i not in skipped_dups]
    assert not (real_in_val and real_in_train)
    assert len(real_in_val) <= 1

    # Verify capture_threejs_scenarios lifecycle & guaranteed resource teardown without real Chromium/sockets.
    ok_png = cv2.imencode(".png", np.full((16, 16, 3), 120, dtype=np.uint8))[
        1
    ].tobytes()
    lifecycle_events: list[str] = []
    visited_urls: list[str] = []
    captured_frames: list[playwright_host.CapturedThreeJSFrame] = []

    class _FakeServer:
        def shutdown(self) -> None:
            lifecycle_events.append("server.shutdown")

        def server_close(self) -> None:
            lifecycle_events.append("server.server_close")

    class _FakePage:
        def goto(self, url: str, **_kw: Any) -> None:
            visited_urls.append(url)

        def wait_for_selector(self, selector: str, **_kw: Any) -> None:
            lifecycle_events.append(f"wait:{selector}")

        def evaluate(self, expr: str, arg: Any = None) -> dict[str, Any]:
            if "setFrame" in expr:
                return {"frame": arg}
            return {"width": 16, "height": 16, "rle": []}

        def screenshot(self, **_kw: Any) -> bytes:
            return ok_png

        def close(self) -> None:
            lifecycle_events.append("page.close")

    class _FakeBrowser:
        def new_page(self, viewport: dict[str, int]) -> _FakePage:
            lifecycle_events.append(
                f"viewport:{viewport['width']}x{viewport['height']}"
            )
            return _FakePage()

        def close(self) -> None:
            lifecycle_events.append("browser.close")

    class _FakePlaywrightCtx:
        def __init__(self) -> None:
            self.chromium = SimpleNamespace(
                launch=lambda headless, args: _FakeBrowser()
            )

        def __enter__(self) -> _FakePlaywrightCtx:
            return self

        def __exit__(self, *_exc: Any) -> bool:
            return False

    fake_sync_api = SimpleNamespace(sync_playwright=lambda: _FakePlaywrightCtx())
    monkeypatch.setitem(sys.modules, "playwright", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "playwright.sync_api", fake_sync_api)

    scenario_starts: list[tuple[int, str]] = []
    playwright_host.capture_threejs_scenarios(
        root_dir=tmp_path,
        scene_name="two_mice.html",
        scenarios=["arena_explore", "social_huddle"],
        frames_per_scenario=2,
        width=64,
        height=48,
        build_query=lambda idx, sc: {"dataset": 1, "scenario": sc, "seed": idx},
        on_frame=captured_frames.append,
        on_scenario_start=lambda idx, sc: scenario_starts.append((idx, sc)),
        server_factory=lambda: (_FakeServer(), "http://127.0.0.1:9999", None),  # type: ignore[return-value]
    )

    assert scenario_starts == [(0, "arena_explore"), (1, "social_huddle")]
    assert len(visited_urls) == 2
    assert visited_urls[0].startswith("http://127.0.0.1:9999/two_mice.html?")
    assert [f.global_frame_index for f in captured_frames] == [0, 1, 2, 3]
    assert [f.frame_index for f in captured_frames] == [0, 1, 0, 1]
    assert captured_frames[0].bgr.shape == (16, 16, 3)
    assert "page.close" in lifecycle_events
    assert "browser.close" in lifecycle_events
    assert "server.shutdown" in lifecycle_events
    assert "server.server_close" in lifecycle_events


def test_sim2real_and_behavior_lean_install_import_safety() -> None:
    """New extracted modules must import cleanly without optional extras (torch, playwright, scipy, matplotlib)."""
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch", "torchvision", "playwright", "matplotlib",
            "scipy", "sklearn", "skimage", "ultralytics",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked optional dep: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in (
            "annolid.behavior.stats",
            "annolid.behavior.transitions",
            "annolid.behavior.cohort",
            "annolid.sim2real.playwright_host",
            "annolid.sim2real.exporters",
            "annolid.sim2real.generators",
            "annolid.sim2real",
        ):
            importlib.import_module(mod)
        print("WAVE3D_LEAN_IMPORT_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "WAVE3D_LEAN_IMPORT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 3. Silent except Exception: pass triage AST & runtime observability checks
# ---------------------------------------------------------------------------


def test_zero_broad_silent_except_pass_in_triaged_workflow_modules() -> None:
    triaged_paths = (
        REPO_ROOT / "annolid" / "gui" / "mixins" / "video_workflow_mixin.py",
        REPO_ROOT / "annolid" / "gui" / "mixins" / "prediction_execution_mixin.py",
        REPO_ROOT / "annolid" / "gui" / "mixins" / "project_workflow_mixin.py",
        REPO_ROOT / "annolid" / "segmentation" / "yolos.py",
    )
    offenders: list[str] = []
    for path in triaged_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id == "Exception"
            )
            if is_pass and is_broad:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == [], f"Found remaining broad silent except-pass: {offenders}"

    # Verify zero eager pandas/matplotlib/annolid.core.agent imports in the 3 GUI mixins.
    forbidden = ("pandas", "matplotlib", "annolid.core.agent")
    for mixin_path in triaged_paths[:3]:
        tree = ast.parse(
            mixin_path.read_text(encoding="utf-8"), filename=str(mixin_path)
        )
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), (
                        f"Forbidden eager import {alias.name} in {mixin_path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), (
                    f"Forbidden eager import {node.module} in {mixin_path}"
                )


def test_triaged_workflow_helpers_log_debug_without_crashing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin
    from annolid.segmentation.yolos import InferenceProcessor
    from annolid.utils.logger import logger as annolid_logger

    class _HubHost(ProjectWorkflowMixin):
        def __init__(self) -> None:
            self._project_hub_dialog = SimpleNamespace(
                refresh=lambda: (_ for _ in ()).throw(RuntimeError("deleted hub"))
            )

    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger=annolid_logger.name):
            _HubHost()._refresh_project_hub(context="unit test")
            InferenceProcessor._invoke_progress_callback(
                lambda _done, _total: (_ for _ in ()).throw(ValueError("bad cb")),
                1,
                5,
                context="unit test",
            )
    finally:
        annolid_logger.propagate = prev_propagate

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Failed refreshing Project Hub unit test" in messages
    assert "Progress callback failed during unit test" in messages
