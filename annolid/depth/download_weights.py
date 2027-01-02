"""Download Video-Depth-Anything checkpoints on demand."""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Optional, Sequence

from annolid.utils.cancellation import InferenceCancelledError, is_stop_requested
from annolid.utils.logger import logger

MODEL_SPECS: Mapping[str, Mapping[str, str]] = {
    "video_depth_anything_vits": {
        "repo_id": "depth-anything/Video-Depth-Anything-Small",
        "filename": "video_depth_anything_vits.pth",
    },
    "video_depth_anything_vitb": {
        "repo_id": "depth-anything/Video-Depth-Anything-Base",
        "filename": "video_depth_anything_vitb.pth",
    },
    "video_depth_anything_vitl": {
        "repo_id": "depth-anything/Video-Depth-Anything-Large",
        "filename": "video_depth_anything_vitl.pth",
    },
    "metric_video_depth_anything_vits": {
        "repo_id": "depth-anything/Metric-Video-Depth-Anything-Small",
        "filename": "metric_video_depth_anything_vits.pth",
    },
    "metric_video_depth_anything_vitb": {
        "repo_id": "depth-anything/Metric-Video-Depth-Anything-Base",
        "filename": "metric_video_depth_anything_vitb.pth",
    },
    "metric_video_depth_anything_vitl": {
        "repo_id": "depth-anything/Metric-Video-Depth-Anything-Large",
        "filename": "metric_video_depth_anything_vitl.pth",
    },
}


def _is_nonempty_checkpoint(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _import_hf_hub_download() -> Any:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Downloading Video-Depth-Anything checkpoints requires `huggingface-hub`. "
            'Install it with `pip install "annolid[ml]"` or `pip install huggingface-hub`.'
        ) from exc
    return hf_hub_download


def _move_downloaded_file(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve():
        return
    try:
        os.replace(src, dst)
    except OSError:
        tmp_dst = dst.with_name(f".{dst.name}.tmp")
        try:
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
            src.unlink(missing_ok=True)
        finally:
            tmp_dst.unlink(missing_ok=True)


def _download_checkpoint(
    repo_id: str,
    filename: str,
    target: Path,
    *,
    stop_event: Any = None,
) -> None:
    if is_stop_requested(stop_event):
        raise InferenceCancelledError("Checkpoint download cancelled.")

    target.parent.mkdir(parents=True, exist_ok=True)
    if _is_nonempty_checkpoint(target):
        logger.info("Skipping %s because it already exists.", target.name)
        return
    if target.exists():
        # Clean up 0-byte truncated artifact from a prior failed download.
        target.unlink(missing_ok=True)

    hf_hub_download = _import_hf_hub_download()
    download_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "local_dir": str(target.parent),
        "repo_type": "model",
        "revision": "main",
        "cache_dir": None,
    }
    try:
        params = inspect.signature(hf_hub_download).parameters
        if "local_dir_use_symlinks" in params:
            download_kwargs["local_dir_use_symlinks"] = False
    except (TypeError, ValueError):
        pass

    try:
        output_path = Path(hf_hub_download(**download_kwargs))
        if is_stop_requested(stop_event):
            raise InferenceCancelledError("Checkpoint download cancelled.")
        if not _is_nonempty_checkpoint(output_path):
            raise RuntimeError(
                f"Downloaded checkpoint {output_path} is missing or empty."
            )
        _move_downloaded_file(output_path, target)
    except InferenceCancelledError:
        raise
    except Exception as exc:  # pragma: no cover - runtime failure
        raise RuntimeError(f"Failed to download {filename} from {repo_id}") from exc


def ensure_checkpoints(
    models: Sequence[str],
    *,
    dest: Optional[Path] = None,
    stop_event: Any = None,
) -> None:
    """Download the requested checkpoints if they are missing or empty."""
    if is_stop_requested(stop_event):
        raise InferenceCancelledError("Checkpoint download cancelled.")

    if dest is None:
        dest = Path(__file__).resolve().parent / "checkpoints"
    dest.mkdir(parents=True, exist_ok=True)

    invalid = [m for m in models if m not in MODEL_SPECS]
    if invalid:
        raise ValueError(
            f"Unknown model(s): {', '.join(invalid)}. Available: {', '.join(MODEL_SPECS)}"
        )

    for model in models:
        if is_stop_requested(stop_event):
            raise InferenceCancelledError("Checkpoint download cancelled.")
        spec = MODEL_SPECS[model]
        checkpoint_path = dest / f"{model}.pth"
        if _is_nonempty_checkpoint(checkpoint_path):
            logger.info("Checkpoint already present: %s", checkpoint_path.name)
            continue
        logger.info("Downloading depth checkpoint %s...", model)
        _download_checkpoint(
            spec["repo_id"],
            spec["filename"],
            checkpoint_path,
            stop_event=stop_event,
        )


def _normalize_selection(items: Sequence[str]) -> Sequence[str]:
    lower = {name.lower(): name for name in MODEL_SPECS}
    selected = []
    for entry in items:
        key = entry.lower()
        if key not in lower:
            raise ValueError(
                f"Unknown model {entry!r}. Available: {', '.join(MODEL_SPECS)}"
            )
        selected.append(lower[key])
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download Video-Depth-Anything checkpoints."
    )
    parser.add_argument(
        "-m",
        "--model",
        action="append",
        help="Checkpoint to download (can be repeated). Case insensitive.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all checkpoints (only missing files are fetched).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available checkpoints and exit.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints",
        help="Directory to save checkpoints.",
    )

    args = parser.parse_args(argv)
    if args.list:
        print("Available checkpoints:")
        for name in MODEL_SPECS:
            print(f"  - {name}")
        return 0

    if args.all:
        selected = list(MODEL_SPECS)
    else:
        if not args.model:
            parser.error("No model requested. Use --model or --all.")
        try:
            selected = _normalize_selection(args.model)
        except ValueError as exc:
            parser.error(str(exc))

    ensure_checkpoints(selected, dest=args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
