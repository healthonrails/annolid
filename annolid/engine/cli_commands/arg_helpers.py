"""Shared argparse registration helpers for Annolid CLI subparsers."""

from __future__ import annotations

import argparse
from typing import Any, Optional

__all__ = [
    "add_behavior_schema_argument",
    "add_end_frame_argument",
    "add_fps_argument",
    "add_frame_range_arguments",
    "add_json_argument",
    "add_out_json_argument",
    "add_output_dir_argument",
    "add_pose_schema_argument",
    "add_spatial_calibration_arguments",
    "add_start_frame_argument",
]


def add_json_argument(
    parser: argparse.ArgumentParser,
    *,
    help: str = "Output machine-readable JSON.",
) -> argparse.Action:
    """Register the standard ``--json`` boolean flag on a subparser."""
    return parser.add_argument("--json", action="store_true", help=help)


def add_fps_argument(
    parser: argparse.ArgumentParser,
    *,
    default: Optional[float] = None,
    help: str = "Video frames per second.",
) -> argparse.Action:
    """Register the standard ``--fps`` float option on a subparser."""
    return parser.add_argument("--fps", type=float, default=default, help=help)


def add_pose_schema_argument(
    parser: argparse.ArgumentParser,
    *,
    default: Optional[str] = None,
    help: str = "Optional pose schema YAML/JSON path.",
) -> argparse.Action:
    """Register the standard ``--pose-schema`` option on a subparser."""
    return parser.add_argument("--pose-schema", default=default, help=help)


def add_behavior_schema_argument(
    parser: argparse.ArgumentParser,
    *,
    default: Optional[str] = None,
    help: str = "Optional project behavior schema YAML/JSON path.",
) -> argparse.Action:
    """Register the standard ``--schema`` option on a behavior subparser."""
    return parser.add_argument("--schema", default=default, help=help)


def add_output_dir_argument(
    parser: argparse.ArgumentParser,
    *,
    default: Optional[str] = None,
    help: str = "Output directory for generated artifacts.",
) -> argparse.Action:
    """Register the standard ``--output-dir`` option on a subparser."""
    return parser.add_argument("--output-dir", default=default, help=help)


def add_out_json_argument(
    parser: argparse.ArgumentParser,
    *,
    default: Optional[str] = None,
    help: str = "Optional path to write JSON output.",
) -> argparse.Action:
    """Register the standard ``--out-json`` option on a subparser."""
    return parser.add_argument("--out-json", default=default, help=help)


def add_start_frame_argument(
    parser: argparse.ArgumentParser,
    *,
    default: Any = None,
    help: str = "Optional inclusive start frame index.",
) -> argparse.Action:
    """Register the standard ``--start-frame`` integer option on a subparser."""
    return parser.add_argument("--start-frame", type=int, default=default, help=help)


def add_end_frame_argument(
    parser: argparse.ArgumentParser,
    *,
    default: Any = None,
    help: str = "Optional inclusive end frame index.",
) -> argparse.Action:
    """Register the standard ``--end-frame`` integer option on a subparser."""
    return parser.add_argument("--end-frame", type=int, default=default, help=help)


def add_frame_range_arguments(
    parser: argparse.ArgumentParser,
    *,
    start_default: Any = None,
    end_default: Any = None,
    start_help: str = "Optional inclusive start frame index.",
    end_help: str = "Optional inclusive end frame index.",
) -> tuple[argparse.Action, argparse.Action]:
    """Register paired ``--start-frame`` and ``--end-frame`` integer options."""
    return (
        add_start_frame_argument(parser, default=start_default, help=start_help),
        add_end_frame_argument(parser, default=end_default, help=end_help),
    )


def add_spatial_calibration_arguments(
    parser: argparse.ArgumentParser,
    *,
    px_per_cm_help: str = "Optional pixels-per-centimeter conversion factor.",
    calibration_help: str = "Optional calibration JSON path.",
    include_timestamps: bool = False,
    timestamps_help: str = "Optional frame timestamps CSV path.",
) -> tuple[argparse.Action, ...]:
    """Register ``--px-per-cm``, ``--calibration``, and optional ``--timestamps-csv``."""
    actions: list[argparse.Action] = [
        parser.add_argument(
            "--px-per-cm", type=float, default=None, help=px_per_cm_help
        ),
        parser.add_argument("--calibration", default=None, help=calibration_help),
    ]
    if include_timestamps:
        actions.append(
            parser.add_argument("--timestamps-csv", default=None, help=timestamps_help)
        )
    return tuple(actions)
