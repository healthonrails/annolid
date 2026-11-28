import json
from pathlib import Path

from annolid.annotation.keypoints import save_labels, save_labels_batch
from annolid.gui.shape import Shape
from annolid.utils.annotation_store import AnnotationStore


def test_save_labels_writes_store_even_when_manual_json_exists(tmp_path: Path) -> None:
    # Create a "manually labeled" frame: PNG + JSON exist.
    frame_stem = f"{tmp_path.name}_000000000"
    png_path = tmp_path / f"{frame_stem}.png"
    json_path = tmp_path / f"{frame_stem}.json"

    png_path.write_bytes(b"\x89PNG\r\n\x1a\n")  # minimal header; content not used
    manual_payload = {
        "version": "5.5.0",
        "flags": {},
        "imagePath": str(png_path),
        "imageHeight": 64,
        "imageWidth": 96,
        "shapes": [
            {
                "label": "resident",
                "points": [[5, 5], [45, 5], [45, 45], [5, 45]],
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
                "visible": True,
                "description": "manual",
            }
        ],
    }
    json_text = json.dumps(manual_payload, separators=(",", ":"))
    json_path.write_text(json_text, encoding="utf-8")

    # Write a prediction record to the store only (persist_json=False) without overwriting the manual JSON.
    pt = Shape(label="nose", shape_type="point", flags={"score": 0.9})
    pt.group_id = 0
    pt.points = [[20.0, 20.0]]
    save_labels(
        filename=str(json_path),
        imagePath=str(png_path),
        label_list=[pt],
        height=64,
        width=96,
        save_image_to_json=False,
        persist_json=False,
    )

    store = AnnotationStore.for_frame_path(json_path)
    rec = store.get_frame(0)
    assert isinstance(rec, dict)
    shapes = rec.get("shapes") or []
    assert isinstance(shapes, list)
    # Polygon from the manual JSON is preserved, point prediction is added.
    assert any(
        s.get("shape_type") == "polygon" and s.get("label") == "resident"
        for s in shapes
    )
    assert any(
        s.get("shape_type") == "point"
        and s.get("label") == "nose"
        and s.get("group_id") == 0
        for s in shapes
    )

    # Manual JSON should remain unchanged (no overwrite when persist_json=False).
    assert json_path.read_text(encoding="utf-8") == json_text


def test_save_labels_can_append_prediction_without_existing_lookup(
    tmp_path: Path, monkeypatch
) -> None:
    frame_stem = f"{tmp_path.name}_000000001"
    json_path = tmp_path / f"{frame_stem}.json"

    def _fail_get_frame(self, frame):
        raise AssertionError(
            "Prediction append should not load existing store records."
        )

    monkeypatch.setattr(AnnotationStore, "get_frame", _fail_get_frame)

    pt = Shape(label="nose", shape_type="point", flags={})
    pt.points = [[20.0, 20.0]]
    save_labels(
        filename=str(json_path),
        imagePath="",
        label_list=[pt],
        height=64,
        width=96,
        save_image_to_json=False,
        persist_json=False,
        merge_existing=False,
    )

    rows = [
        json.loads(line)
        for line in AnnotationStore.for_frame_path(json_path)
        .store_path.read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert rows[-1]["frame"] == 1
    assert rows[-1]["shapes"][0]["label"] == "nose"


def test_save_labels_preserves_keypoints_when_adding_polygon_prediction(
    tmp_path: Path, monkeypatch
) -> None:
    frame_stem = f"{tmp_path.name}_000000002"
    json_path = tmp_path / f"{frame_stem}.json"

    nose = Shape(label="nose", shape_type="point", flags={"score": 0.8})
    nose.group_id = 7
    nose.points = [[12.0, 13.0]]
    save_labels(
        filename=str(json_path),
        imagePath="",
        label_list=[nose],
        height=64,
        width=96,
        save_image_to_json=False,
        persist_json=False,
        merge_existing=False,
    )

    def _fail_get_frame(self, frame):
        raise AssertionError("Prediction merge should use fast single-frame lookup.")

    monkeypatch.setattr(AnnotationStore, "get_frame", _fail_get_frame)

    polygon = Shape(label="mouse", shape_type="polygon", flags={})
    polygon.group_id = 7
    polygon.other_data = {"annotation_source": "cutie_vos"}
    polygon.points = [[5.0, 5.0], [40.0, 5.0], [40.0, 30.0], [5.0, 30.0]]
    save_labels(
        filename=str(json_path),
        imagePath="",
        label_list=[polygon],
        height=64,
        width=96,
        save_image_to_json=False,
        persist_json=False,
    )

    store = AnnotationStore.for_frame_path(json_path)
    record = store.get_frame_fast(2)
    assert isinstance(record, dict)
    shapes = record.get("shapes") or []

    assert any(
        shape.get("shape_type") == "point"
        and shape.get("label") == "nose"
        and shape.get("group_id") == 7
        for shape in shapes
    )
    assert any(
        shape.get("shape_type") == "polygon"
        and shape.get("label") == "mouse"
        and shape.get("group_id") == 7
        for shape in shapes
    )


def test_save_labels_preserves_newer_manual_json_when_store_record_exists(
    tmp_path: Path,
) -> None:
    frame_stem = f"{tmp_path.name}_000000003"
    png_path = tmp_path / f"{frame_stem}.png"
    json_path = tmp_path / f"{frame_stem}.json"
    png_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    # Seed an older prediction record in the store first.
    old_pt = Shape(label="tail", shape_type="point", flags={})
    old_pt.points = [[10.0, 10.0]]
    save_labels(
        filename=str(json_path),
        imagePath=str(png_path),
        label_list=[old_pt],
        height=64,
        width=96,
        save_image_to_json=False,
        persist_json=False,
        merge_existing=False,
    )

    # User later creates a manual PNG+JSON polygon edit on disk.
    manual_payload = {
        "version": "5.5.0",
        "flags": {},
        "imagePath": str(png_path),
        "imageHeight": 64,
        "imageWidth": 96,
        "shapes": [
            {
                "label": "arena",
                "points": [[2, 2], [60, 2], [60, 60], [2, 60]],
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            }
        ],
    }
    json_path.write_text(json.dumps(manual_payload), encoding="utf-8")

    # A new tracking pass appends another point with persist_json=False.
    new_pt = Shape(label="nose", shape_type="point", flags={})
    new_pt.points = [[25.0, 25.0]]
    save_labels(
        filename=str(json_path),
        imagePath=str(png_path),
        label_list=[new_pt],
        height=64,
        width=96,
        save_image_to_json=False,
        persist_json=False,
        merge_existing=True,
    )

    store = AnnotationStore.for_frame_path(json_path)
    rec = store.get_frame_fast(3)
    assert isinstance(rec, dict)
    labels = {shape.get("label") for shape in (rec.get("shapes") or [])}
    assert {"arena", "nose"}.issubset(labels)


def test_save_labels_batch_appends_multiple_frames_in_single_store_call(
    tmp_path: Path, monkeypatch
) -> None:
    calls = {"append_frames": 0}
    orig_append_frames = AnnotationStore.append_frames

    def _counting_append_frames(self, records):
        calls["append_frames"] += 1
        return orig_append_frames(self, records)

    monkeypatch.setattr(AnnotationStore, "append_frames", _counting_append_frames)

    items = []
    for frame in range(5):
        pt = Shape(label="nose", shape_type="point", flags={"score": 0.95})
        pt.points = [[float(frame), float(frame + 1)]]
        items.append(
            {
                "filename": str(tmp_path / f"{tmp_path.name}_{frame:09d}.json"),
                "imagePath": "",
                "label_list": [pt],
                "height": 64,
                "width": 96,
            }
        )

    saved = save_labels_batch(
        items,
        save_image_to_json=False,
        persist_json=False,
        merge_existing=False,
    )

    assert saved == 5
    assert calls["append_frames"] == 1
    store = AnnotationStore.for_frame_path(tmp_path / f"{tmp_path.name}_000000000.json")
    assert set(store.iter_frame_numbers_fast()) == {0, 1, 2, 3, 4}
    assert store.get_frame_fast(4)["shapes"][0]["points"] == [[4.0, 5.0]]


def test_detections_writer_context_manager_batches_store_and_flushes_ndjson(
    tmp_path: Path, monkeypatch
) -> None:
    from annolid.annotation.detections_writer import DetectionsWriter

    disk_writes = {"count": 0}
    orig_disk_write = AnnotationStore._write_encoded_frames_to_disk

    def _counting(self, entries):
        disk_writes["count"] += 1
        return orig_disk_write(self, entries)

    monkeypatch.setattr(AnnotationStore, "_write_encoded_frames_to_disk", _counting)

    with DetectionsWriter(tmp_path) as writer:
        for frame in range(10):
            pt = Shape(label="mouse", shape_type="point", flags={})
            pt.points = [[float(frame), 2.0]]
            writer.write(frame, (32, 32, 3), [pt])

    assert disk_writes["count"] == 1
    store = AnnotationStore.for_frame_path(tmp_path / "000000000.json")
    assert set(store.iter_frame_numbers_fast()) == set(range(10))
    ndjson_lines = (
        (tmp_path / "predictions.ndjson").read_text(encoding="utf-8").splitlines()
    )
    assert len(ndjson_lines) == 10
    assert json.loads(ndjson_lines[-1])["frame_number"] == 9
