"""Tests for Project Health Doctor and Annotation Compaction / Run-Diff features."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from annolid import services
from annolid.engine import cli as annolid_cli
from annolid.infrastructure import AnnotationStore
from annolid.services.annotation_ops import (
    compact_annotation_stores,
    diff_annotation_runs,
    write_diff_review_csv,
)
from annolid.services.project_doctor import run_project_doctor


def _labelme_payload(
    image_path: str,
    shapes: list[dict],
) -> dict:
    return {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path,
        "imageData": None,
        "imageHeight": 100,
        "imageWidth": 100,
    }


def _rect_poly(
    x1: float, y1: float, x2: float, y2: float, label: str = "mouse"
) -> dict:
    return {
        "label": label,
        "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "group_id": None,
        "shape_type": "polygon",
        "flags": {},
    }


def _point_shape(x: float, y: float, label: str = "nose") -> dict:
    return {
        "label": label,
        "points": [[x, y]],
        "group_id": None,
        "shape_type": "point",
        "flags": {},
    }


def test_services_exports_doctor_and_annotation_ops() -> None:
    expected = (
        "AnnotationDiffReport",
        "CompactionResult",
        "DoctorFixAction",
        "DoctorIssue",
        "FrameDiffSummary",
        "LabelDiffMetrics",
        "ProjectDoctorReport",
        "compact_annotation_stores",
        "diff_annotation_runs",
        "discover_annotation_stores",
        "format_annotation_diff_report",
        "format_compaction_results",
        "format_project_doctor_report",
        "run_project_doctor",
        "salvage_and_compact_store",
        "write_diff_review_csv",
    )
    for name in expected:
        assert name in services.__all__
        assert getattr(services, name) is not None


def test_project_doctor_healthy_project_and_strict_exit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project_dir = tmp_path / "demo_project"
    results_dir = project_dir / "video_a"
    results_dir.mkdir(parents=True)

    (project_dir / "project.annolid.json").write_text(
        json.dumps({"name": "demo", "fps": 30.0, "px_per_cm": 12.5}),
        encoding="utf-8",
    )
    (results_dir / "video_a_000000000.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (results_dir / "video_a_000000000.json").write_text(
        json.dumps(
            _labelme_payload("video_a_000000000.png", [_rect_poly(10, 10, 40, 40)])
        ),
        encoding="utf-8",
    )
    store = AnnotationStore(results_dir / "video_a_annotations.ndjson")
    store.put_frame(
        1,
        _labelme_payload("video_a_000000001.png", [_rect_poly(12, 10, 42, 40)]),
    )

    report = run_project_doctor(project_dir)
    assert report.status == "healthy"
    assert report.summary["error_count"] == 0
    assert report.summary["warning_count"] == 0
    assert report.summary["manifests_checked"] == 1
    assert report.summary["json_files_checked"] == 1
    assert report.summary["stores_checked"] == 1
    assert "HEALTHY" in report.format_text()

    out_json = tmp_path / "doctor_out.json"
    rc = annolid_cli.main(
        ["doctor", str(project_dir), "--strict", "--json", "--output", str(out_json)]
    )
    assert rc == 0
    parsed_stdout = json.loads(capsys.readouterr().out)
    assert parsed_stdout["status"] == "healthy"
    assert json.loads(out_json.read_text(encoding="utf-8"))["status"] == "healthy"


def test_project_doctor_detects_issues_and_safe_fix_salvages_ndjson(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proj = tmp_path / "broken_project"
    vid = proj / "clip1"
    vid.mkdir(parents=True)

    # Manifest with invalid fps
    (proj / "project.annolid.json").write_text(
        json.dumps(
            {"name": "broken", "fps": -5, "directories": {"videos": "missing_dir"}}
        ),
        encoding="utf-8",
    )
    # Standalone JSON with missing image, bad geometry (2-pt polygon), empty label, unknown shape_type
    standalone = proj / "standalone"
    standalone.mkdir()
    (standalone / "img_000000000.json").write_text(
        json.dumps(
            _labelme_payload(
                "missing.png",
                [
                    {
                        "label": "",
                        "points": [[0, 0], [10, 10]],
                        "shape_type": "polygon",
                    },
                    {
                        "label": "weird",
                        "points": [[math.nan, 1.0]],
                        "shape_type": "alien_shape",
                    },
                ],
                # Note: allow_nan in json.dumps writes NaN; parse check via valid float below
            )
        ).replace("NaN", '"not-a-number"'),
        encoding="utf-8",
    )
    # Corrupt JSON file
    (standalone / "corrupt_000000001.json").write_text(
        "{not valid json", encoding="utf-8"
    )
    # Broken store stub
    (standalone / "stub_000000002.json").write_text(
        json.dumps({"annotation_store": "missing_annotations.ndjson", "frame": 2}),
        encoding="utf-8",
    )

    # Dual-storage folder with disk seed + NDJSON having duplicate rows, overlap divergence, and a corrupt line
    seed_png = vid / "clip1_000000000.png"
    seed_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    seed_json = vid / "clip1_000000000.json"
    seed_json.write_text(
        json.dumps(
            _labelme_payload(
                "clip1_000000000.png", [_rect_poly(0, 0, 20, 20, "mouse_a")]
            )
        ),
        encoding="utf-8",
    )
    store_path = vid / "clip1_annotations.ndjson"
    rec0_old = json.dumps(
        {
            "frame": 0,
            **_labelme_payload(
                "clip1_000000000.png", [_rect_poly(0, 0, 20, 20, "mouse_b")]
            ),
        }
    )
    rec1_old = json.dumps(
        {
            "frame": 1,
            **_labelme_payload(
                "clip1_000000001.png", [_rect_poly(5, 5, 25, 25, "mouse_a")]
            ),
        }
    )
    rec1_new = json.dumps(
        {
            "frame": 1,
            **_labelme_payload(
                "clip1_000000001.png", [_rect_poly(6, 6, 26, 26, "mouse_a")]
            ),
        }
    )
    store_path.write_text(
        "\n".join([rec0_old, rec1_old, "{truncated-corrupt-line", rec1_new]) + "\n",
        encoding="utf-8",
    )
    leftover_tmp = vid / "clip1_annotations.ndjson.1234.tmp"
    leftover_tmp.write_text("partial", encoding="utf-8")

    audit = run_project_doctor(proj, fix=False)
    codes = {item.code for item in audit.issues}
    assert {
        "invalid_calibration_value",
        "missing_project_directory",
        "corrupt_json",
        "broken_store_stub",
        "empty_shape_label",
        "unknown_shape_type",
        "invalid_shape_geometry",
        "missing_image_file",
        "corrupt_ndjson_line",
        "ndjson_redundant_rows",
        "dual_source_divergence",
        "stale_temp_file",
    }.issubset(codes)
    assert audit.status == "errors"

    # Now run safe --fix --compact on the NDJSON folder alone via CLI
    rc_before = annolid_cli.main(["doctor", str(vid), "--json"])
    assert rc_before == 1
    _ = capsys.readouterr()

    rc_fix = annolid_cli.main(["doctor", str(vid), "--fix", "--compact", "--json"])
    assert rc_fix == 0
    fix_payload = json.loads(capsys.readouterr().out)
    assert fix_payload["summary"]["fixes_applied"] >= 1
    assert fix_payload["summary"]["unresolved_error_count"] == 0

    # Manual seed PNG & JSON must remain untouched, backup created, and latest frame 1 preserved
    assert seed_png.is_file()
    assert seed_json.is_file()
    assert leftover_tmp.is_file()  # never auto-deletes unknown temp files
    backups = list(vid.glob("clip1_annotations.ndjson.*.bak"))
    assert len(backups) == 1

    recheck = run_project_doctor(vid)
    recheck_codes = {item.code for item in recheck.issues}
    assert "corrupt_ndjson_line" not in recheck_codes
    assert "ndjson_redundant_rows" not in recheck_codes

    store = AnnotationStore(store_path)
    frame1 = store.get_frame(1)
    assert frame1 is not None
    assert frame1["shapes"][0]["points"][0] == [6, 6]


def test_annotation_compaction_dry_run_backup_and_salvage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = tmp_path / "run_store"
    folder.mkdir()
    store_path = folder / "run_store_annotations.ndjson"
    lines = [
        json.dumps(
            {"frame": 5, "data": _labelme_payload("f5.png", [_rect_poly(0, 0, 10, 10)])}
        ),
        json.dumps(
            {"frame": 2, "data": _labelme_payload("f2.png", [_rect_poly(0, 0, 10, 10)])}
        ),
        json.dumps(
            {"frame": 5, "data": _labelme_payload("f5.png", [_rect_poly(2, 2, 12, 12)])}
        ),
        "NOT_JSON_LINE",
    ]
    store_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    original_bytes = store_path.read_bytes()

    # Dry-run must not modify file
    dry = compact_annotation_stores(
        folder, dry_run=True, salvage_corrupt=True, backup=True
    )
    assert len(dry) == 1
    assert dry[0].dry_run is True
    assert dry[0].rewritten is False
    assert dry[0].redundant_lines_removed == 1
    assert dry[0].corrupt_lines_skipped == 1
    assert dry[0].bytes_saved > 0
    assert store_path.read_bytes() == original_bytes

    # Execute compaction + salvage via CLI
    rc = annolid_cli.main(
        ["annotations", "compact", str(folder), "--salvage-corrupt", "--json"]
    )
    assert rc == 0
    out_data = json.loads(capsys.readouterr().out)
    assert len(out_data) == 1
    assert out_data[0]["rewritten"] is True
    assert out_data[0]["unique_frames_after"] == 2
    assert out_data[0]["corrupt_lines_skipped"] == 1
    assert out_data[0]["backup_path"] is not None
    assert Path(out_data[0]["backup_path"]).is_file()

    # Frames should now be sorted [2, 5] with latest revision for frame 5
    rewritten_lines = [
        json.loads(line)
        for line in store_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["frame"] for row in rewritten_lines] == [2, 5]
    assert rewritten_lines[1]["data"]["shapes"][0]["points"][0] == [2, 2]

    # Idempotent second pass does not rewrite
    second = compact_annotation_stores(folder, backup=False)
    assert second[0].rewritten is False


def test_annotation_diff_dual_storage_iou_oks_and_review_csv(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()

    # Run A: frame 0 as disk .json seed (overrides NDJSON), frame 1 in NDJSON, frame 2 only in A
    (run_a / "run_a_000000000.json").write_text(
        json.dumps(
            _labelme_payload(
                "run_a_000000000.png",
                [_rect_poly(0, 0, 20, 20, "mouse"), _point_shape(10, 10, "nose")],
            )
        ),
        encoding="utf-8",
    )
    store_a = AnnotationStore(run_a / "run_a_annotations.ndjson")
    store_a.put_frame(
        0,
        _labelme_payload(
            "run_a_000000000.png", [_rect_poly(90, 90, 95, 95, "wrong_seed")]
        ),
    )
    store_a.put_frame(
        1,
        _labelme_payload(
            "run_a_000000001.png",
            [_rect_poly(0, 0, 20, 20, "mouse"), _point_shape(10, 10, "nose")],
        ),
    )
    store_a.put_frame(
        2,
        _labelme_payload("run_a_000000002.png", [_rect_poly(0, 0, 20, 20, "mouse")]),
    )

    # Run B: standalone NDJSON store — frame 0 identical, frame 1 shifted (IoU = 10*20 / (400+400-200) = 1/3), frame 3 only in B
    store_b = AnnotationStore(run_b / "run_b_annotations.ndjson")
    store_b.put_frame(
        0,
        _labelme_payload(
            "run_b_000000000.png",
            [_rect_poly(0, 0, 20, 20, "mouse"), _point_shape(10, 10, "nose")],
        ),
    )
    store_b.put_frame(
        1,
        _labelme_payload(
            "run_b_000000001.png",
            [_rect_poly(10, 0, 30, 20, "mouse"), _point_shape(13, 14, "nose")],
        ),
    )
    store_b.put_frame(
        3,
        _labelme_payload("run_b_000000003.png", [_rect_poly(0, 0, 20, 20, "mouse")]),
    )

    report = diff_annotation_runs(
        run_a,
        store_b.store_path,
        iou_threshold=0.5,
        keypoint_sigma_px=10.0,
        top_k=10,
    )
    s = report.summary
    assert s["frames_in_a"] == 3
    assert s["frames_in_b"] == 3
    assert s["frames_in_both"] == 2
    assert s["frames_only_in_a"] == 1
    assert s["frames_only_in_b"] == 1
    assert (
        s["matched_frames"] == 1
    )  # frame 0 matched (proves disk .json took precedence!)
    assert s["divergent_frames"] == 3  # frames 1, 2, 3

    by_label = {row.label: row for row in report.per_label}
    assert "wrong_seed" not in by_label
    assert by_label["mouse"].matched_pairs == 2
    # Mean bbox IoU across frame 0 (1.0) and frame 1 (200/600 = 0.333333) => 0.666667
    assert by_label["mouse"].mean_bbox_iou == pytest.approx(2.0 / 3.0, abs=1e-4)
    # Keypoint distance: frame 0 -> 0px, frame 1 -> hypot(3,4) = 5px => mean 2.5px
    assert by_label["nose"].mean_keypoint_distance_px == pytest.approx(2.5, abs=1e-4)
    expected_oks = 0.5 * (1.0 + math.exp(-25.0 / 200.0))
    assert by_label["nose"].mean_keypoint_oks == pytest.approx(expected_oks, abs=1e-4)

    # Top divergent frames should put score=1.0 frames (2, 3) before partially overlapping frame 1
    top_frames = [row.frame for row in report.top_divergent_frames]
    assert top_frames == [2, 3, 1]

    # Review CSV + CLI invocation
    review_csv = tmp_path / "review_queue.csv"
    diff_json = tmp_path / "diff_report.json"
    write_diff_review_csv(report, review_csv)
    with review_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["frame"]) for r in rows] == [2, 3, 1]

    rc = annolid_cli.main(
        [
            "annotations",
            "diff",
            str(run_a),
            str(run_b),
            "--labels",
            "mouse",
            "--bbox-only",
            "--output",
            str(diff_json),
            "--review-csv",
            str(review_csv),
            "--json",
        ]
    )
    assert rc == 0
    cli_report = json.loads(capsys.readouterr().out)
    assert [row["label"] for row in cli_report["per_label"]] == ["mouse"]
    assert diff_json.is_file()


def test_compaction_refuses_corrupt_drop_without_salvage_and_cli_error_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from annolid.infrastructure import AnnotationStoreError
    from annolid.services.annotation_ops import salvage_and_compact_store

    folder = tmp_path / "corrupt_run"
    folder.mkdir()
    store_path = folder / "corrupt_run_annotations.ndjson"
    rec = json.dumps(
        {"frame": 0, **_labelme_payload("f0.png", [_rect_poly(0, 0, 10, 10)])}
    )
    store_path.write_text(f"{rec}\n{rec}\n{{corrupt-tail\n", encoding="utf-8")
    before_bytes = store_path.read_bytes()

    with pytest.raises(AnnotationStoreError, match="salvage_corrupt=True"):
        salvage_and_compact_store(store_path, salvage_corrupt=False, backup=True)
    assert store_path.read_bytes() == before_bytes
    assert list(folder.glob("*.bak")) == []

    # CLI returns clean non-zero exit code without traceback
    rc_compact = annolid_cli.main(["annotations", "compact", str(folder)])
    assert rc_compact == 1
    assert "corrupt JSON line" in capsys.readouterr().err

    rc_diff = annolid_cli.main(
        ["annotations", "diff", str(tmp_path / "nope_a"), str(tmp_path / "nope_b")]
    )
    assert rc_diff == 1
    assert "does not exist" in capsys.readouterr().err

    # Doctor with compact=True, fix=False skips corrupt store safely
    doc = run_project_doctor(folder, fix=False, compact=True)
    assert any(
        f.action == "compact_ndjson" and f.status == "skipped" for f in doc.fixes
    )
    assert store_path.read_bytes() == before_bytes


def test_project_doctor_truncated_unresolved_count_and_cancellation(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "many_corrupt"
    folder.mkdir()
    store_path = folder / "many_corrupt_annotations.ndjson"
    valid_rec = json.dumps(
        {"frame": 0, **_labelme_payload("f0.png", [_rect_poly(0, 0, 10, 10)])}
    )
    corrupt_lines = [f"{{bad_line_{i}" for i in range(15)]
    store_path.write_text(
        "\n".join([valid_rec, *corrupt_lines]) + "\n", encoding="utf-8"
    )

    fixed = run_project_doctor(folder, fix=True, compact=True, max_issues=3)
    assert fixed.truncated_issues >= 12
    assert fixed.summary["error_count"] == 15
    assert fixed.summary["unresolved_error_count"] == 0
    assert fixed.status == "healthy"

    # Cancellation never reports "healthy"
    cancelled_doc = run_project_doctor(folder, cancel_check=lambda: True)
    assert cancelled_doc.status == "cancelled"
    assert cancelled_doc.summary["cancelled"] is True

    cancelled_diff = diff_annotation_runs(folder, folder, cancel_check=lambda: True)
    assert cancelled_diff.summary["cancelled"] is True
