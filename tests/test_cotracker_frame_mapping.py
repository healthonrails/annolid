import unittest

import pytest
import torch

pytest.importorskip("shapely")

from annolid.tracker.cotracker.track import CoTrackerProcessor


class TestCoTrackerFrameMapping(unittest.TestCase):
    def _processor(self, start_frame=0, end_frame=-1):
        processor = CoTrackerProcessor.__new__(CoTrackerProcessor)
        processor.start_frame = start_frame
        processor.end_frame = end_frame
        saved_frames = []

        def _save(frame_number, _points, _description=""):
            saved_frames.append(frame_number)

        processor.save_frame_json = _save
        return processor, saved_frames

    def test_extract_frame_points_uses_chunk_start_frame(self):
        processor, saved = self._processor()
        tracks = torch.zeros((1, 3, 2, 2), dtype=torch.int64)
        visibility = torch.ones((1, 3, 2), dtype=torch.bool)

        processor.extract_frame_points(tracks, visibility, chunk_start_frame=10)
        self.assertEqual(saved, [10, 11, 12])

    def test_extract_frame_points_respects_local_indices(self):
        processor, saved = self._processor()
        tracks = torch.zeros((1, 3, 1, 2), dtype=torch.int64)

        processor.extract_frame_points(
            tracks, chunk_start_frame=5, local_frame_indices=[1, 2]
        )
        self.assertEqual(saved, [6, 7])

    def test_extract_frame_points_respects_start_end_frame(self):
        processor, saved = self._processor(start_frame=11, end_frame=11)
        tracks = torch.zeros((1, 3, 1, 2), dtype=torch.int64)

        processor.extract_frame_points(tracks, chunk_start_frame=10)
        self.assertEqual(saved, [11])

    def test_extract_frame_points_batches_store_writes(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from annolid.tracker.base import PointQuerySpec
        from annolid.utils.annotation_store import AnnotationStore

        with tempfile.TemporaryDirectory() as tmpdir:
            result_dir = Path(tmpdir) / "clip"
            result_dir.mkdir(parents=True, exist_ok=True)
            processor = CoTrackerProcessor.__new__(CoTrackerProcessor)
            processor.start_frame = 0
            processor.end_frame = -1
            processor.video_result_folder = result_dir
            processor.video_width = 64
            processor.video_height = 48
            processor.persist_json = False
            processor.point_labels = ["nose"]
            processor.point_specs = [PointQuerySpec(label="nose", group_id=1)]

            tracks = torch.tensor(
                [[[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]]], dtype=torch.float32
            )
            visibility = torch.ones((1, 3, 1), dtype=torch.bool)

            calls = {"count": 0}
            orig_append_frames = AnnotationStore.append_frames

            def _counting(store_self, records):
                calls["count"] += 1
                return orig_append_frames(store_self, records)

            with patch.object(AnnotationStore, "append_frames", _counting):
                processor.extract_frame_points(tracks, visibility, chunk_start_frame=10)

            self.assertEqual(calls["count"], 1)
            store = AnnotationStore.for_frame_path(result_dir / "clip_000000000.json")
            self.assertEqual(set(store.iter_frame_numbers_fast()), {10, 11, 12})
            self.assertEqual(
                store.get_frame_fast(12)["shapes"][0]["points"], [[5.0, 6.0]]
            )


if __name__ == "__main__":
    unittest.main()
