"""CLI handlers for optical-flow and motion commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def _expand_opt_path(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return str(Path(text).expanduser())


def _cmd_optical_flow(args: argparse.Namespace) -> int:
    from annolid.motion.flow_runner import process_video_flow

    video_path = str(Path(str(args.video)).expanduser())
    if not Path(video_path).is_file():
        print(f"[annolid-run] Video file not found: {video_path}", file=sys.stderr)
        return 2

    csv_path = _expand_opt_path(getattr(args, "csv", None))
    ndjson_path = _expand_opt_path(getattr(args, "ndjson", None))
    save_video_path = _expand_opt_path(getattr(args, "save_video", None))

    index_out: dict[str, Any] = {}
    try:
        process_video_flow(
            video_path=video_path,
            backend=str(getattr(args, "backend", "farneback") or "farneback"),
            dis_preset=getattr(args, "dis_preset", None),
            save_csv=csv_path,
            save_ndjson=ndjson_path,
            save_video=save_video_path,
            video_mode=str(getattr(args, "video_mode", "blend") or "blend"),
            draw_legend=bool(getattr(args, "legend", False)),
            sample_stride=max(1, int(getattr(args, "stride", 1) or 1)),
            visualization=str(getattr(args, "viz", "hsv") or "hsv"),
            raft_model=str(getattr(args, "raft_model", "small") or "small"),
            raft_iters=getattr(args, "raft_iters", None),
            opacity=int(getattr(args, "opacity", 70)),
            quiver_step=int(getattr(args, "quiver_step", 16)),
            quiver_gain=float(getattr(args, "quiver_gain", 1.0)),
            stable_hsv=bool(getattr(args, "stable_hsv", True)),
            smooth=bool(getattr(args, "smooth", False)),
            smooth_kernel=int(getattr(args, "smooth_kernel", 3)),
            quantize=bool(getattr(args, "quantize", True)),
            scale=float(getattr(args, "scale", 1.0)),
            max_dim=getattr(args, "max_dim", None),
            torch_device=getattr(args, "device", None),
            start_frame=int(getattr(args, "start_frame", 0) or 0),
            end_frame=getattr(args, "end_frame", None),
            index_out=index_out if ndjson_path else None,
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    payload: dict[str, Any] = {
        "video": str(Path(video_path).resolve()),
        "backend": str(getattr(args, "backend", "farneback") or "farneback"),
        "csv": csv_path,
        "ndjson": ndjson_path,
        "save_video": save_video_path,
        "indexed_frames": len(index_out.get("offsets") or {}),
    }
    if bool(getattr(args, "json", False)):
        print(json.dumps(payload, indent=2))
    else:
        print(f"Optical flow complete ({payload['backend']}): {payload['video']}")
        if payload["ndjson"]:
            print(f"  NDJSON: {payload['ndjson']} ({payload['indexed_frames']} frames)")
        if payload["csv"]:
            print(f"  CSV:    {payload['csv']}")
        if payload["save_video"]:
            print(f"  Video:  {payload['save_video']}")
    return 0
