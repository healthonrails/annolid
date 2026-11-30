from pathlib import Path
import tempfile
import unittest

from annolid.utils.config import get_config, merge_configs


class TestConfigs(unittest.TestCase):
    def setUp(self):
        self.deep_sort_config = get_config("./annolid/configs/deep_sort.yaml")
        self.custom_dataset_config = get_config("./annolid/configs/custom_dataset.yaml")
        self.keypoints_config = get_config("./annolid/configs/keypoints.yaml")

    def test_load_deep_sort_config(self):
        self.assertIsNotNone(self.deep_sort_config)
        self.assertIn("DEEPSORT", self.deep_sort_config)

    def test_load_dataset_config(self):
        self.assertIsNotNone(self.custom_dataset_config)
        self.assertIn("DATASET", self.custom_dataset_config)

    def test_merge_configs(self):
        final_config = merge_configs(
            [self.deep_sort_config, self.custom_dataset_config]
        )
        self.assertIn("DEEPSORT", final_config)
        self.assertIn("DATASET", final_config)

    def test_load_keypoints_config(self):
        self.assertIsNotNone(self.keypoints_config)
        self.assertIn("HEAD", self.keypoints_config)
        self.assertIn("EVENTS", self.keypoints_config)
        self.assertIn("NAME", self.keypoints_config)
        self.assertIn("ZONES", self.keypoints_config)

    def test_get_config_handles_empty_missing_and_invalid_yaml(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            empty_cfg = tmp / "empty.yaml"
            empty_cfg.write_text("# comment only\n", encoding="utf-8")
            self.assertEqual(dict(get_config(empty_cfg)), {})

            list_cfg = tmp / "list.yaml"
            list_cfg.write_text("- a\n- b\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                get_config(list_cfg)

            with self.assertRaises(FileNotFoundError):
                get_config(tmp / "does_not_exist.yaml")

    def test_merge_configs_validates_inputs(self):
        with self.assertRaises(ValueError):
            merge_configs([])
        with self.assertRaises(TypeError):
            merge_configs(["not-a-mapping"])  # type: ignore[list-item]

    def test_behavior_config_imports_without_torch_and_resolves_device_lazily(self):
        import subprocess
        import sys
        import textwrap

        probe = textwrap.dedent(
            """
            import builtins

            orig = builtins.__import__


            def block(name, *args, **kwargs):
                if name == "torch" or name.startswith("torch."):
                    raise ModuleNotFoundError("No module named torch")
                return orig(name, *args, **kwargs)


            builtins.__import__ = block
            from annolid.behavior.config import Config

            assert Config.VIDEO_FOLDER == "behavior_videos"
            assert Config.DEVICE == "cpu"
            Config.DEVICE = "cuda:0"
            assert Config.DEVICE == "cuda:0"
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
