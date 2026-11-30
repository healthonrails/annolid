from __future__ import annotations

import json
from pathlib import Path

import pytest
from qtpy import QtCore

from annolid import configs
from annolid.gui.cli import parse_cli
from annolid.gui.managers.settings_manager import SettingsManager


def test_sam3_handoff_flags_are_valid_config_keys(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    warnings: list[str] = []
    monkeypatch.setattr(
        configs.logger, "warn", lambda message: warnings.append(message)
    )

    config = configs.get_config(
        """
sam3:
  use_explicit_window_reseed: false
  allow_private_state_mutation: true
"""
    )

    assert config["sam3"]["use_explicit_window_reseed"] is False
    assert config["sam3"]["allow_private_state_mutation"] is True
    assert warnings == []


def test_legacy_top_level_sam3_rejection_flag_is_migrated(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    warnings: list[str] = []
    monkeypatch.setattr(
        configs.logger, "warn", lambda message: warnings.append(message)
    )

    config = configs.get_config(
        """
reject_implausible_masks: true
"""
    )

    assert config["sam3"]["reject_implausible_masks"] is True
    assert warnings == []


def test_get_config_accepts_pathlike_empty_yaml_and_colon_paths(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    assert not (tmp_path / ".labelmerc").exists()
    defaults_only = configs.get_default_config(save_user_config=False)
    assert isinstance(defaults_only, dict)
    assert not (tmp_path / ".labelmerc").exists()

    empty_cfg = tmp_path / "empty.yaml"
    empty_cfg.write_text("# empty config\n", encoding="utf-8")
    loaded_empty = configs.get_config(empty_cfg)
    assert loaded_empty["auto_save"] is False

    colon_dir = tmp_path / "exp: run 1"
    colon_dir.mkdir()
    colon_cfg = colon_dir / "config.yaml"
    colon_cfg.write_text("auto_save: true\nepsilon: 4.5\n", encoding="utf-8")
    loaded_colon = configs.get_config(str(colon_cfg))
    assert loaded_colon["auto_save"] is True
    assert loaded_colon["epsilon"] == 4.5

    bad_cfg = tmp_path / "list.yaml"
    bad_cfg.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected mapping"):
        configs.get_config(bad_cfg)

    with pytest.raises(ValueError, match="Expected list of labels"):
        configs.get_config({"labels": "mouse_1"})


def test_gui_parse_cli_strips_labels_and_reads_flags_file(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_file = tmp_path / "gui.yaml"
    cfg_file.write_text("auto_save: false\n", encoding="utf-8")
    flags_file = tmp_path / "flags.txt"
    flags_file.write_text("grooming\n rearing \n\n", encoding="utf-8")

    cfg, _ns, version_requested = parse_cli(
        [
            "--config",
            str(cfg_file),
            "--labels",
            "mouse_1, mouse_2 , ",
            "--flags",
            str(flags_file),
            "--autosave",
        ]
    )
    assert version_requested is False
    assert cfg["labels"] == ["mouse_1", "mouse_2"]
    assert cfg["flags"] == ["grooming", "rearing"]
    assert cfg["auto_save"] is True


def test_settings_manager_export_import_roundtrips_qt_geometry(tmp_path: Path) -> None:
    src_ini = tmp_path / "src.ini"
    dst_ini = tmp_path / "dst.ini"
    exported = tmp_path / "exported_settings.json"

    src = SettingsManager("AnnolidTest", "ExportSrc")
    src._qt_settings = QtCore.QSettings(str(src_ini), QtCore.QSettings.IniFormat)
    src.set_window_geometry(QtCore.QPoint(120, 85), QtCore.QSize(1440, 900))
    src.set_setting("ui/agent_mode", False)
    assert src.export_settings(str(exported)) is True

    dst = SettingsManager("AnnolidTest", "ImportDst")
    dst._qt_settings = QtCore.QSettings(str(dst_ini), QtCore.QSettings.IniFormat)
    assert dst.import_settings(str(exported)) is True
    geom = dst.get_window_geometry()
    assert isinstance(geom["position"], QtCore.QPoint)
    assert geom["position"] == QtCore.QPoint(120, 85)
    assert isinstance(geom["size"], QtCore.QSize)
    assert geom["size"] == QtCore.QSize(1440, 900)

    bad_json = tmp_path / "not_object.json"
    bad_json.write_text(json.dumps(["bad"]), encoding="utf-8")
    assert dst.import_settings(str(bad_json)) is False
