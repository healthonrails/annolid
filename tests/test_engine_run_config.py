from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from annolid.engine import run_config as run_config_mod
from annolid.engine.models.dino_kpseg import DinoKPSEGPlugin
from annolid.engine.registry import get_model, list_models
from annolid.engine.run_config import (
    build_cli_args_from_config,
    expand_argv_with_run_config,
    find_run_config_path,
    load_run_config,
    select_model_mode_config,
)


def test_find_run_config_path_variants():
    assert find_run_config_path(["--run-config", "a.yaml"]) == "a.yaml"
    assert find_run_config_path(["--run-config=b.yaml"]) == "b.yaml"
    assert find_run_config_path(["--data", "x"]) is None


def test_select_model_mode_config_prefers_model_scoped_train():
    payload = {
        "models": {
            "dino_kpseg": {
                "train": {
                    "epochs": 9,
                    "batch": 2,
                }
            }
        },
        "train": {"epochs": 1},
    }
    selected = select_model_mode_config(payload, model_name="dino_kpseg", mode="train")
    assert selected["epochs"] == 9
    assert selected["batch"] == 2


def test_build_cli_args_from_config_boolean_and_scalar():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--augment", dest="augment", action="store_true")
    group.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--epochs", type=int, default=1)
    args, unknown = build_cli_args_from_config(
        parser, {"augment": False, "epochs": 5, "unused_key": 7}
    )
    assert "--no-augment" in args
    assert "--epochs" in args
    assert "unused_key" in unknown


def test_expand_argv_with_run_config_for_dino(tmp_path):
    run_config = tmp_path / "run.yaml"
    run_config.write_text(
        "\n".join(
            [
                "models:",
                "  dino_kpseg:",
                "    train:",
                "      data: /tmp/data.yaml",
                "      epochs: 12",
                "      batch: 4",
                "      augment: false",
            ]
        ),
        encoding="utf-8",
    )

    parser = argparse.ArgumentParser()
    DinoKPSEGPlugin().add_train_args(parser)
    argv = ["--run-config", str(run_config), "--epochs", "20"]
    resolved = expand_argv_with_run_config(
        parser=parser,
        argv=argv,
        model_name="dino_kpseg",
        mode="train",
    )
    parsed = parser.parse_args(list(resolved))
    assert str(parsed.data) == "/tmp/data.yaml"
    assert int(parsed.epochs) == 20
    assert int(parsed.batch) == 4
    assert bool(parsed.augment) is False


def test_run_config_validates_missing_path_booleans_and_warns_on_unknown_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert find_run_config_path(["--", "--run-config", "ignored.yaml"]) is None
    with pytest.raises(ValueError, match="requires a file path"):
        find_run_config_path(["--run-config"])
    with pytest.raises(ValueError, match="requires a non-empty file path"):
        find_run_config_path(["--run-config="])
    with pytest.raises(FileNotFoundError):
        load_run_config(str(tmp_path / "missing.yaml"))

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-eval", dest="skip_eval", action="store_false")
    parser.add_argument("--amp", type=str, default="false")
    args, unknown = build_cli_args_from_config(
        parser,
        {"cache": False, "skip_eval": False, "amp": True, "epocs": 10},
    )
    assert "--no-cache" in args
    assert "--skip-eval" in args
    assert ["--amp", "true"] == args[-2:]
    assert unknown == ["epocs"]

    warnings: list[str] = []
    monkeypatch.setattr(
        run_config_mod.logger,
        "warning",
        lambda msg, *fmt_args: warnings.append(
            msg % fmt_args if fmt_args else str(msg)
        ),
    )
    cfg = tmp_path / "typo.yaml"
    cfg.write_text("train:\n  epocs: 10\n  cache: false\n", encoding="utf-8")
    resolved = expand_argv_with_run_config(
        parser=parser,
        argv=["--run-config", str(cfg)],
        model_name="demo",
        mode="train",
    )
    assert "--no-cache" in resolved
    assert any("epocs" in msg for msg in warnings)


def test_bundled_run_config_templates_match_registered_plugin_parsers() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    registered = {info.name for info in list_models()}
    templates = sorted((repo_root / "annolid" / "configs" / "runs").glob("*.yaml"))
    assert templates

    checked = 0
    for template_path in templates:
        payload = load_run_config(str(template_path))
        model = str(payload.get("model") or "").strip()
        if model not in registered:
            continue
        plugin = get_model(model)
        parser = argparse.ArgumentParser()
        plugin.add_train_args(parser)
        selected = select_model_mode_config(payload, model_name=model, mode="train")
        _args, unknown = build_cli_args_from_config(parser, selected)
        assert unknown == [], f"{template_path.name} has unknown keys: {unknown}"
        checked += 1
    assert checked >= 5
