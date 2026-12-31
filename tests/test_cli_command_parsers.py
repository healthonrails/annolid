"""Behavioral tests for extracted CLI command parser builders and dispatch."""

from __future__ import annotations

import argparse


from pathlib import Path

import pytest

from annolid.engine import cli

from annolid.engine.cli_commands import (
    parser_builders,
)


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))


def test_domain_parser_builders_register_expected_subcommands() -> None:
    expected_by_builder = [
        (
            parser_builders.register_model_subparsers,
            {"list-models", "dinov3-models", "train", "predict"},
        ),
        (
            parser_builders.register_utility_subparsers,
            {
                "validate-agent-output",
                "validate-agent-tools",
                "citations-list",
                "citations-upsert",
                "citations-remove",
                "citations-format",
            },
        ),
        (
            parser_builders.register_behavior_subparsers,
            {
                "time-budget",
                "behavior-qc",
                "behavior-irr",
                "behavior-cohort",
                "behavior-search",
                "boris-import",
                "boris-export",
                "glitter2-export",
                "report",
            },
        ),
        (
            parser_builders.register_tracking_pose_subparsers,
            {
                "kinematics",
                "zone-analysis",
                "body-part-ethogram",
                "gap-report",
                "tracking-stats",
                "track-qc",
                "repair-tracks",
                "segment-body-parts",
                "eval-pose",
                "filter-pose",
                "swap-pose",
                "pose-kinematics",
                "render-pose-video",
                "pose-qc",
                "benchmark-pose",
            },
        ),
        (
            parser_builders.register_data_io_subparsers,
            {
                "collect-labels",
                "index-to-yolo",
                "import-deeplabcut-training-data",
                "import-pose",
                "export-pose",
                "extract-frames",
                "extract-outliers",
                "dino-kpseg-embeddings",
                "dino-kpseg-audit",
                "dino-kpseg-split",
                "dino-kpseg-precompute",
            },
        ),
        (
            parser_builders.register_agent_runtime_subparsers,
            {
                "agent",
                "agent-behavior",
                "agent-onboard",
                "agent-status",
                "agent-capabilities",
                "agent-eval",
                "agent-cron-list",
            },
        ),
    ]

    for register_fn, expected_subset in expected_by_builder:
        p = argparse.ArgumentParser(prog="annolid-run")
        sub = p.add_subparsers(dest="command", required=True)
        register_fn(sub)
        sub_action = next(
            a for a in p._actions if isinstance(a, argparse._SubParsersAction)
        )
        registered = set(sub_action.choices.keys())
        assert expected_subset.issubset(registered), (
            f"{register_fn.__name__} missing: {sorted(expected_subset - registered)}"
        )


def test_cli_help_and_unknown_subcommand_handling(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Root --help prints grouped help and returns 0.
    assert cli.main(["--help"]) == 0
    root_out = capsys.readouterr().out
    for section in (
        "Models:",
        "Tracking:",
        "Behavior:",
        "Agent:",
        "Data:",
        "Utilities:",
    ):
        assert section in root_out

    # Operator help subcommands return 0 cleanly.
    assert cli.main(["agent", "skills", "--help"]) == 0
    assert "annolid-run agent skills" in capsys.readouterr().out

    assert cli.main(["runtime", "--help"]) == 0
    assert "annolid-run runtime" in capsys.readouterr().out

    # Standard argparse subcommand --help exits with code 0.
    for argv, expected in (
        (["behavior-qc", "--help"], "behavior-qc"),
        (["behavior-cohort", "--help"], "behavior-cohort"),
        (["time-budget", "--help"], "time-budget"),
        (["train", "--help"], "annolid-run train"),
        (["predict", "--help"], "annolid-run predict"),
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 0
        assert expected in capsys.readouterr().out

    # Unknown subcommands exit cleanly with code 2.
    with pytest.raises(SystemExit) as unknown_exc:
        cli.main(["nonexistent-subcommand-xyz"])
    assert unknown_exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err

    # Unknown `behavior` top-level token also exits with code 2 (not a crash).
    with pytest.raises(SystemExit) as behavior_exc:
        cli.main(["behavior", "--help"])
    assert behavior_exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_cli_monkeypatch_interception_across_extracted_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(
        cli,
        "_cmd_update_check",
        lambda args: (calls.append(("update_check", args.channel)), 0)[1],
    )
    assert cli.main(["update", "check", "--channel", "beta"]) == 0

    monkeypatch.setattr(
        cli,
        "_cmd_runtime_cli",
        lambda argv: (calls.append(("runtime", list(argv))), 0)[1],
    )
    assert cli.main(["runtime", "status", "--json"]) == 0

    monkeypatch.setattr(
        cli,
        "_cmd_agent_skills_inspect",
        lambda args: (calls.append(("skills_inspect", args.workspace)), 0)[1],
    )
    assert cli.main(["agent", "skills", "inspect", "--workspace", "/tmp/ws"]) == 0

    monkeypatch.setattr(
        cli,
        "_cmd_behavior_qc",
        lambda args: (calls.append(("behavior_qc", args.events_csv)), 0)[1],
    )
    assert cli.main(["behavior-qc", "events.csv"]) == 0

    monkeypatch.setattr(
        cli,
        "_cmd_time_budget",
        lambda args: (calls.append(("time_budget", args.events_csv)), 0)[1],
    )
    assert cli.main(["time-budget", "events.csv"]) == 0

    assert calls == [
        ("update_check", "beta"),
        ("runtime", ["status", "--json"]),
        ("skills_inspect", "/tmp/ws"),
        ("behavior_qc", "events.csv"),
        ("time_budget", "events.csv"),
    ]
