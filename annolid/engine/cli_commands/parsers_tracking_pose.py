"""Tracking QC, kinematics, zone, body-part, and pose analytics CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable, Optional

from annolid.engine.cli_commands.parsers_body_parts import (
    _register_body_part_subparsers,
    _register_vlm_keypoint_draft_subparsers,
)
from annolid.engine.cli_commands.parsers_pose import (
    _register_pose_processing_subparsers,
    _register_pose_render_bench_3d_subparsers,
)
from annolid.engine.cli_commands.parsers_tracking import (
    _register_classic_bgsub_subparser,
    _register_trajectory_export_subparsers,
    _register_zone_and_qc_subparsers,
)

__all__ = [
    "register_tracking_pose_subparsers",
]


def _default_resolve_handler() -> Callable[[str], Callable[..., Any]]:
    from annolid.engine.cli_commands.parser_builders import _make_handler_resolver

    return _make_handler_resolver()


def register_tracking_pose_subparsers(
    sub: Any,
    resolve_handler: Optional[Callable[[str], Callable[..., Any]]] = None,
) -> None:
    """Register tracking QC, kinematics, zone, body-part, and pose analytics subparsers."""
    resolve = resolve_handler or _default_resolve_handler()
    _register_trajectory_export_subparsers(sub, resolve)
    _register_zone_and_qc_subparsers(sub, resolve)
    _register_body_part_subparsers(sub, resolve)
    _register_pose_processing_subparsers(sub, resolve)
    _register_pose_render_bench_3d_subparsers(sub, resolve)
    _register_vlm_keypoint_draft_subparsers(sub, resolve)
    _register_classic_bgsub_subparser(sub, resolve)
