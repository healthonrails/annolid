"""Deterministic tests for the docs/website workflow, showcase helpers, and site contracts."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    mod_name = script_name.replace(".py", "")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def test_site_workflow_static_checks_pass_on_repository():
    """Run dependency-free website, docs asset, size, and hygiene checks in all environments."""
    site_workflow = _load_script_module("site_workflow.py")
    res = site_workflow.check_site(repo_root=REPO_ROOT, skip_mkdocs=True)
    assert res.ok, "site_workflow.check_site (static) failed:\n" + "\n".join(res.errors)
    assert res.stats["website_refs_checked"] >= 10
    assert res.stats["docs_images_checked"] >= 20


def test_site_workflow_stage_website_without_mkdocs(tmp_path: Path):
    """Verify landing-page staging works even in environments without MkDocs installed."""
    site_workflow = _load_script_module("site_workflow.py")
    staged = site_workflow.stage_combined_site(
        tmp_path / "preview", repo_root=REPO_ROOT, skip_mkdocs=True
    )

    assert (staged / "index.html").is_file()
    assert site_workflow.REQUIRED_LANDING_TITLE in (staged / "index.html").read_text(
        encoding="utf-8"
    )
    assert (staged / "website-assets" / "css" / "main.css").is_file()
    assert (staged / "website-assets" / "js" / "main.js").is_file()
    assert (
        staged / "website-assets" / "images" / "showcase" / "mouse083_tracking_demo.gif"
    ).is_file()


def test_site_workflow_check_passes_on_repository():
    site_workflow = _load_script_module("site_workflow.py")
    if not site_workflow.has_mkdocs(REPO_ROOT):
        pytest.skip(
            "mkdocs is not installed in this environment "
            "(install docs/requirements_mkdocs.txt to run full portal checks)"
        )
    res = site_workflow.check_site(repo_root=REPO_ROOT, skip_mkdocs=False)
    assert res.ok, "site_workflow.check_site failed:\n" + "\n".join(res.errors)
    assert res.stats["website_refs_checked"] >= 10
    assert res.stats["portal_links_verified"] >= 10
    assert res.stats["docs_images_checked"] >= 20


def test_site_workflow_stage_produces_combined_layout(tmp_path: Path):
    site_workflow = _load_script_module("site_workflow.py")
    if not site_workflow.has_mkdocs(REPO_ROOT):
        pytest.skip(
            "mkdocs is not installed in this environment "
            "(install docs/requirements_mkdocs.txt to run full combined staging)"
        )
    staged = site_workflow.stage_combined_site(
        tmp_path / "preview", repo_root=REPO_ROOT, strict=True
    )

    assert (staged / "index.html").is_file()
    assert site_workflow.REQUIRED_LANDING_TITLE in (staged / "index.html").read_text(
        encoding="utf-8"
    )
    assert (staged / "website-assets" / "css" / "main.css").is_file()
    assert (staged / "website-assets" / "js" / "main.js").is_file()
    assert (
        staged / "website-assets" / "images" / "showcase" / "mouse083_tracking_demo.gif"
    ).is_file()
    assert (staged / "portal" / "index.html").is_file()
    assert (
        staged
        / "portal"
        / "tutorials"
        / "mouse083_resident_intruder_showcase"
        / "index.html"
    ).is_file()
    assert (staged / "portal" / "assets" / "reports" / "mouse083_report.html").is_file()
    assert (staged / "workflows" / "index.html").is_file()


def test_machine_path_hygiene_allows_placeholders_and_flags_real_users():
    site_workflow = _load_script_module("site_workflow.py")
    assert (
        site_workflow._find_non_placeholder_machine_paths("/Users/you/video.mp4") == []
    )
    assert (
        site_workflow._find_non_placeholder_machine_paths(
            "/Users/name/Desktop/demo.mp4"
        )
        == []
    )
    assert (
        site_workflow._find_non_placeholder_machine_paths("/home/user/data.csv") == []
    )

    flagged = site_workflow._find_non_placeholder_machine_paths(
        "Source: /Users/jdoe_lab/Downloads/session.mp4"
    )
    assert flagged == ["/Users/jdoe_lab/"]


def test_site_check_catches_missing_title_and_broken_website_asset(tmp_path: Path):
    site_workflow = _load_script_module("site_workflow.py")
    (tmp_path / "website" / "assets").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "website" / "index.html").write_text(
        '<html><title>Wrong</title><img src="website-assets/missing.png" /></html>',
        encoding="utf-8",
    )
    (tmp_path / "docs" / "index.md").write_text("# Docs\n", encoding="utf-8")
    (tmp_path / "docs" / "requirements_mkdocs.txt").write_text(
        "mkdocs\n", encoding="utf-8"
    )
    (tmp_path / "mkdocs.yml").write_text("site_name: Test\n", encoding="utf-8")

    res = site_workflow.check_site(repo_root=tmp_path, skip_mkdocs=True)
    assert not res.ok
    joined = "\n".join(res.errors)
    assert site_workflow.REQUIRED_LANDING_TITLE in joined
    assert "missing.png" in joined


def test_site_workflow_handles_missing_mkdocs_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    site_workflow = _load_script_module("site_workflow.py")
    monkeypatch.setattr(
        site_workflow, "_find_mkdocs_executable", lambda _root=None: None
    )
    assert not site_workflow.has_mkdocs(tmp_path)
    with pytest.raises(RuntimeError, match="docs/requirements_mkdocs.txt"):
        site_workflow.build_mkdocs(tmp_path / "out", repo_root=tmp_path)


def test_showcase_helpers_sanitize_and_render(tmp_path: Path):
    showcase = _load_script_module("generate_docs_showcase.py")

    raw_html = "<p>Source: /Users/example_dev/Downloads/annolid_sfn_videos/mouse083_tracked.csv</p>"
    cleaned = showcase.sanitize_html_paths(
        raw_html, ["/Users/example_dev/Downloads/annolid_sfn_videos"]
    )
    assert "/Users/" not in cleaned
    assert "mouse083_tracked.csv" in cleaned

    events_csv = showcase.write_canonical_events_csv(
        [("investigation", 0, 29, 30), ("mount", 30, 59, 30)],
        tmp_path / "events.csv",
        fps=30.0,
    )
    with events_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert rows[0]["Behavior"] == "investigation"
    assert rows[0]["Event"] == "start"
    assert rows[1]["Event"] == "stop"

    zones_json = showcase.write_demo_zones_json(
        tmp_path / "zones.json", width=1024, height=570
    )
    zdata = json.loads(zones_json.read_text(encoding="utf-8"))
    assert len(zdata["shapes"]) == 3
    assert all(s["flags"]["semantic_type"] == "zone" for s in zdata["shapes"])

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame_data = {
        "flags": {"investigation": True},
        "shapes": [
            {
                "label": "resident",
                "shape_type": "polygon",
                "points": [[40, 40], [110, 40], [110, 100], [40, 100]],
            },
            {"label": "resident_nose", "shape_type": "point", "points": [[108, 70]]},
            {"label": "resident_neck", "shape_type": "point", "points": [[80, 70]]},
        ],
    }
    rendered = showcase.draw_annotated_frame(
        frame,
        frame_data,
        frame_idx=42,
        fps=30.0,
        trails={"resident": [(60.0, 60.0), (75.0, 70.0)]},
        pair_distance_px=85.0,
        alert_text="QC FLAG: sample alert",
    )
    assert rendered.shape == frame.shape
    assert rendered.sum() > 0


def test_book_check_passes_on_repository():
    """Verify Annolid Book TOC, chapters, notebooks, local images/animations, links, and headings."""
    site_workflow = _load_script_module("site_workflow.py")
    res = site_workflow.check_book(repo_root=REPO_ROOT)
    assert res.ok, "site_workflow.check_book failed:\n" + "\n".join(res.errors)
    assert res.stats["book_chapters_checked"] >= 25
    assert res.stats["book_notebooks_checked"] >= 5
    assert res.stats["book_images_checked"] >= 25
    assert res.stats["book_assets_checked"] >= 30


def test_book_check_catches_invalid_notebook_heading_syntax_and_leaked_paths(
    tmp_path: Path,
):
    site_workflow = _load_script_module("site_workflow.py")
    book = tmp_path / "book"
    (book / "content").mkdir(parents=True)
    (book / "tutorials").mkdir(parents=True)
    (book / "images").mkdir(parents=True)
    (book / "images" / "logo.png").write_bytes(b"png")

    (book / "_config.yml").write_text(
        "title: Test Book\nlogo: images/logo.png\n", encoding="utf-8"
    )
    (book / "_toc.yml").write_text(
        "format: jb-book\nroot: content/README\nparts:\n"
        "  - caption: Notebooks\n    chapters:\n"
        "      - file: tutorials/broken_nb\n",
        encoding="utf-8",
    )
    (book / "content" / "README.md").write_text("# Home\n", encoding="utf-8")
    broken_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "Missing heading with [broken link](missing.md)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": ["def broken(:\n", "    pass\n"],
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["Saved to /Users/jdoe_lab/output.csv\n"],
                    }
                ],
            },
        ],
    }
    (book / "tutorials" / "broken_nb.ipynb").write_text(
        json.dumps(broken_nb), encoding="utf-8"
    )

    res = site_workflow.check_book(repo_root=tmp_path)
    assert not res.ok
    joined = "\n".join(res.errors)
    assert "missing top-level '# ' markdown heading" in joined
    assert "Python syntax error" in joined
    assert "broken relative book link" in joined
    assert "/Users/jdoe_lab/" in joined


def test_book_check_catches_escaping_links_broken_images_and_missing_headings(
    tmp_path: Path,
):
    site_workflow = _load_script_module("site_workflow.py")
    book = tmp_path / "book"
    (book / "content").mkdir(parents=True)
    (book / "images").mkdir(parents=True)
    (tmp_path / "docs" / "imgs").mkdir(parents=True)
    (tmp_path / "docs" / "imgs" / "outside.png").write_bytes(b"png")
    (book / "images" / "logo.png").write_bytes(b"png")

    (book / "_config.yml").write_text(
        "title: Test Book\nlogo: images/logo.png\n", encoding="utf-8"
    )
    (book / "_toc.yml").write_text(
        "format: jb-book\nroot: content/README\nparts:\n"
        "  - caption: Start\n    chapters:\n"
        "      - file: content/bad_page\n"
        "      - file: content/missing_page\n",
        encoding="utf-8",
    )
    (book / "content" / "README.md").write_text("# Home\n", encoding="utf-8")
    (book / "content" / "bad_page.md").write_text(
        "No top heading here.\n\n"
        "![outside](../../docs/imgs/outside.png)\n"
        "![blob](https://github.com/org/repo/blob/main/img.gif)\n"
        '<img src="../images/logo.png" alt="raw html img" />\n'
        "[broken](does_not_exist.md)\n",
        encoding="utf-8",
    )

    res = site_workflow.check_book(repo_root=tmp_path)
    assert not res.ok
    joined = "\n".join(res.errors)
    assert "missing_page" in joined
    assert "missing top-level '# ' heading" in joined
    assert "escapes book/ root" in joined
    assert "/blob/" in joined
    assert "raw HTML <img" in joined
    assert "does_not_exist.md" in joined


def test_site_sync_workflow_avoids_checkout_extraheader_collision_and_silent_orphan():
    """Guard against duplicate GitHub extraheader causing ls-remote to fail and orphan gh-pages."""
    import yaml

    workflow_path = REPO_ROOT / ".github" / "workflows" / "healthonrails-site-sync.yml"
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    steps = data["jobs"]["deploy-site"]["steps"]

    checkout_steps = [
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkout_steps, "Expected actions/checkout step in deploy-site"
    assert checkout_steps[0].get("with", {}).get("persist-credentials") is False

    by_name = {step.get("name"): step for step in steps if step.get("name")}
    prepare_run = by_name["Prepare site repository checkout"]["run"]
    push_run = by_name["Commit and push external site update"]["run"]

    assert "::add-mask::${AUTH_HEADER}" in prepare_run
    assert 'git -C "${RUNNER_TEMP:-/tmp}"' in prepare_run
    assert "http.https://github.com/.extraheader=" in prepare_run
    assert "refs/heads/${SITE_BRANCH}" in prepare_run
    assert '"${LS_REMOTE_RC}" -eq 2' in prepare_run
    assert 'exit "${LS_REMOTE_RC}"' in prepare_run

    assert "::add-mask::${AUTH_HEADER}" in push_run
    assert "http.https://github.com/.extraheader=" in push_run

    changes_run = by_name["Determine changed surfaces"]["run"]
    assert (
        r"^(book/|scripts/sync_book_build_to_site_root\.sh|scripts/write_legacy_redirects\.sh|\.github/workflows/book-pages\.yml|\.github/workflows/healthonrails-site-sync\.yml)"
        in changes_run
    )

    verify_run = by_name["Verify landing page remains site default"]["run"]
    assert "test -f site-repo/book/index.html" in verify_run

    docs_quality_path = REPO_ROOT / ".github" / "workflows" / "docs-quality.yml"
    docs_quality = yaml.safe_load(docs_quality_path.read_text(encoding="utf-8"))
    dq_steps = {
        step.get("name"): step
        for step in docs_quality["jobs"]["quality"]["steps"]
        if step.get("name")
    }
    dq_changes = dq_steps["Determine docs and website changes"]["run"]
    assert "book/" in dq_changes
    assert r"scripts/sync_book_build_to_site_root\.sh" in dq_changes
    assert r"\.github/workflows/book-pages\.yml" in dq_changes
