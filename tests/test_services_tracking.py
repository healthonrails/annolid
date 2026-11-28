from __future__ import annotations

from pathlib import Path

from annolid.services.tracking import (
    has_tracking_completion_artifacts,
    run_video_processor_frames,
    run_tracking_video_frames,
)


class _FakeProcessor:
    def __init__(self) -> None:
        self.calls = []

    def process_video_frames(self, **kwargs):
        self.calls.append(kwargs)
        return "ok"


def test_run_tracking_video_frames_uses_config() -> None:
    processor = _FakeProcessor()
    message = run_tracking_video_frames(
        processor=processor,
        start_frame=3,
        end_frame=7,
        config={
            "mem_every": 9,
            "has_occlusion": False,
            "save_video_with_color_mask": True,
        },
    )

    assert message == "ok"
    assert processor.calls
    call = processor.calls[0]
    assert call["start_frame"] == 3
    assert call["end_frame"] == 7
    assert call["mem_every"] == 9
    assert call["has_occlusion"] is False
    assert call["save_video_with_color_mask"] is True


def test_has_tracking_completion_artifacts_detects_json(tmp_path: Path) -> None:
    video_path = tmp_path / "demo.mp4"
    video_path.write_bytes(b"")
    out = video_path.with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    (out / "demo_000000004.json").write_text("{}", encoding="utf-8")

    assert has_tracking_completion_artifacts(
        video_path=str(video_path),
        output_folder=str(out),
        total_frames=5,
    )


def test_has_tracking_completion_artifacts_detects_annotation_store(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import AnnotationStore

    video_path = tmp_path / "demo.mp4"
    video_path.write_bytes(b"")
    out = video_path.with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    store = AnnotationStore.for_frame_path(out / "demo_000000000.json")
    store.append_frame({"frame": 4, "shapes": [], "imageHeight": 10, "imageWidth": 10})

    assert has_tracking_completion_artifacts(
        video_path=str(video_path),
        output_folder=str(out),
        total_frames=5,
    )
    assert not has_tracking_completion_artifacts(
        video_path=str(video_path),
        output_folder=str(out),
        total_frames=6,
    )


def test_run_video_processor_frames_forwards_args() -> None:
    processor = _FakeProcessor()
    message = run_video_processor_frames(
        processor=processor,
        start_frame=1,
        end_frame=9,
        is_cutie=True,
        is_new_segment=True,
        extra_kwargs={"mem_every": 4},
    )

    assert message == "ok"
    call = processor.calls[0]
    assert call["start_frame"] == 1
    assert call["end_frame"] == 9
    assert call["is_cutie"] is True
    assert call["is_new_segment"] is True
    assert call["mem_every"] == 4


def test_run_tracking_video_frames_buffers_writes_via_session(
    tmp_path: Path, monkeypatch
) -> None:
    from annolid.annotation.keypoints import save_labels
    from annolid.gui.shape import Shape
    from annolid.utils.annotation_store import AnnotationStore

    output_dir = tmp_path / "clip"
    output_dir.mkdir(parents=True, exist_ok=True)
    disk_writes = {"count": 0}
    orig_disk_write = AnnotationStore._write_encoded_frames_to_disk

    def _counting(self, entries):
        disk_writes["count"] += 1
        return orig_disk_write(self, entries)

    monkeypatch.setattr(AnnotationStore, "_write_encoded_frames_to_disk", _counting)

    class _WritingProcessor:
        def __init__(self) -> None:
            self.video_result_folder = output_dir

        def process_video_frames(self, **kwargs):
            for frame in range(kwargs["start_frame"], kwargs["end_frame"] + 1):
                pt = Shape(label="nose", shape_type="point", flags={})
                pt.points = [[float(frame), 1.0]]
                save_labels(
                    filename=str(output_dir / f"clip_{frame:09d}.json"),
                    imagePath="",
                    label_list=[pt],
                    height=32,
                    width=32,
                    persist_json=False,
                    merge_existing=False,
                )
            return "Done"

    msg = run_tracking_video_frames(
        processor=_WritingProcessor(),
        start_frame=0,
        end_frame=19,
        config={},
    )
    assert msg == "Done"
    # 20 frames written via buffered session -> flushed in 1 batched disk write on exit.
    assert disk_writes["count"] == 1
    store = AnnotationStore.for_frame_path(output_dir / "clip_000000000.json")
    assert set(store.iter_frame_numbers_fast()) == set(range(20))
