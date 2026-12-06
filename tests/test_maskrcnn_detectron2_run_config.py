from __future__ import annotations

import argparse

from annolid.engine.models.maskrcnn_detectron2 import _resolve_train_settings


def _build_args(**overrides):
    args = argparse.Namespace(
        dataset_dir=None,
        output_dir=None,
        run_config=None,
        max_iterations=None,
        batch_size=None,
        weights=None,
        model_config=None,
        score_threshold=None,
        overlap_threshold=None,
        base_lr=None,
        num_workers=None,
        checkpoint_period=None,
        roi_batch_size_per_image=None,
        sampler_train=None,
        repeat_threshold=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_resolve_train_settings_uses_defaults_with_cli_dataset(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()

    settings = _resolve_train_settings(_build_args(dataset_dir=str(dataset_dir)))

    assert settings.dataset_dir == str(dataset_dir.resolve())
    assert settings.max_iterations == 3000
    assert settings.batch_size == 8
    assert settings.base_lr == 0.0025


def test_resolve_train_settings_loads_yaml_and_cli_overrides(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    output_dir = tmp_path / "outputs"
    run_config = tmp_path / "run.yaml"
    run_config.write_text(
        "\n".join(
            [
                "dataset:",
                f"  path: {dataset_dir}",
                "output:",
                f"  path: {output_dir}",
                "solver:",
                "  max_iterations: 5000",
                "  batch_size: 4",
                "  base_lr: 0.001",
                "dataloader:",
                "  num_workers: 6",
                "detectron2:",
                "  score_threshold: 0.2",
            ]
        ),
        encoding="utf-8",
    )

    settings = _resolve_train_settings(
        _build_args(
            run_config=str(run_config),
            batch_size=16,
        )
    )

    assert settings.dataset_dir == str(dataset_dir.resolve())
    assert settings.output_dir == str(output_dir.resolve())
    assert settings.max_iterations == 5000
    assert settings.batch_size == 16
    assert settings.base_lr == 0.001
    assert settings.num_workers == 6
    assert settings.score_threshold == 0.2


def test_resolve_train_settings_requires_dataset_dir():
    try:
        _resolve_train_settings(_build_args())
    except ValueError as exc:
        assert "dataset_dir is required" in str(exc)
    else:
        raise AssertionError("Expected ValueError when dataset_dir is missing")


def test_resolve_train_settings_default_model_arch(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()

    settings = _resolve_train_settings(_build_args(dataset_dir=str(dataset_dir)))

    assert settings.model_arch == "resnet50_fpn_v2"
    assert settings.export_torchscript is False


def test_resolve_train_settings_custom_model_arch(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()

    settings = _resolve_train_settings(
        _build_args(dataset_dir=str(dataset_dir), model_arch="resnet50_fpn")
    )

    assert settings.model_arch == "resnet50_fpn"


def test_resolve_train_settings_model_arch_from_yaml_and_cli_override(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    run_config = tmp_path / "run.yaml"
    run_config.write_text(
        "\n".join(
            [
                "dataset:",
                f"  path: {dataset_dir}",
                "model:",
                "  arch: resnet50_fpn",
            ]
        ),
        encoding="utf-8",
    )

    from_yaml = _resolve_train_settings(_build_args(run_config=str(run_config)))
    assert from_yaml.model_arch == "resnet50_fpn"

    cli_override = _resolve_train_settings(
        _build_args(run_config=str(run_config), model_arch="resnet50_fpn_v2")
    )
    assert cli_override.model_arch == "resnet50_fpn_v2"


def test_maskrcnn_plugin_forwards_model_arch_to_train_and_predict(
    tmp_path, monkeypatch
):
    from annolid.engine.models.maskrcnn_detectron2 import MaskRCNNDetectron2Plugin

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    output_dir = tmp_path / "out"
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"ckpt")
    image_path = tmp_path / "frame.png"
    image_path.write_bytes(b"img")

    train_calls = []

    class _FakeTrainSegmentor:
        def __init__(self, **kwargs):
            train_calls.append(kwargs)
            self.out_put_dir = kwargs.get("out_put_dir") or str(output_dir)

        def train(self):
            return None

    predict_calls = []

    class _FakePredictSegmentor:
        def __init__(self, **kwargs):
            predict_calls.append(kwargs)
            self.model = None

        def on_image(self, image, display=False):
            predict_calls[-1]["on_image"] = (image, display)

    import sys
    import types

    fake_train_mod = types.ModuleType("annolid.segmentation.maskrcnn.detectron2_train")
    fake_train_mod.Segmentor = _FakeTrainSegmentor
    fake_predict_mod = types.ModuleType("annolid.inference.predict")
    fake_predict_mod.Segmentor = _FakePredictSegmentor

    monkeypatch.setitem(
        sys.modules, "annolid.segmentation.maskrcnn.detectron2_train", fake_train_mod
    )
    monkeypatch.setitem(sys.modules, "annolid.inference.predict", fake_predict_mod)

    plugin = MaskRCNNDetectron2Plugin()
    rc_train = plugin.train(
        _build_args(
            dataset_dir=str(dataset_dir),
            output_dir=str(output_dir),
            model_arch="resnet50_fpn",
        )
    )
    assert rc_train == 0
    assert len(train_calls) == 1
    assert train_calls[0]["model_arch"] == "resnet50_fpn"

    pred_args = argparse.Namespace(
        dataset_dir=str(dataset_dir),
        weights=str(weights),
        image=str(image_path),
        score_threshold=0.2,
        overlap_threshold=0.8,
        model_config=None,
        model_arch="resnet50_fpn",
        no_display=True,
        export_torchscript=False,
    )
    rc_pred = plugin.predict(pred_args)
    assert rc_pred == 0
    assert len(predict_calls) == 1
    assert predict_calls[0]["model_arch"] == "resnet50_fpn"
