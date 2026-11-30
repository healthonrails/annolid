"""Headless CLI for Annolid's OCRia-nano-1 OCR features (images, video frames, PDFs).

Invoked via ``annolid-run ocr <subcommand> ...``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from annolid.domain.ocr import OCRIA_SCRIPT_GROUPS, OCROptions, parse_roi
from annolid.services.ocr_service import (
    download_ocria_nano_models,
    export_ocr_result,
    ocr_image,
    ocr_path,
    ocr_pdf,
    ocr_status,
    ocr_video,
)


def _add_common_ocr_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory holding OCRia-nano-1 ONNX weights (default: ~/.annolid/models/ocria_nano_1).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "onnx", "liteparse"),
        default="auto",
        help="OCR runtime backend ('onnx' uses native ONNX Runtime directly).",
    )
    parser.add_argument(
        "--latin-only",
        action="store_true",
        help="Load/download only the compact Latin recognizer (~1.45 MB instead of ~13.3 MB).",
    )
    parser.add_argument(
        "--roi",
        default=None,
        help="Crop region of interest before OCR as x1,y1,x2,y2 (coordinates mapped back to full frame).",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.0,
        help="Minimum line confidence threshold in [0.0, 1.0].",
    )
    parser.add_argument(
        "--det-long-side",
        type=int,
        default=1600,
        help="Long-side resize target for the first detection pass.",
    )
    parser.add_argument(
        "--tiling",
        action="store_true",
        help="Enable dense large-page tiling for huge high-resolution scans (>3200 px).",
    )
    parser.add_argument(
        "--layout",
        action="store_true",
        help=(
            "Enable native ONNX LayoutNet (tablenet.onnx) for spanning-cell tables "
            "and 13-class semantic layout blocks."
        ),
    )
    parser.add_argument(
        "--no-orient",
        action="store_true",
        help="Disable automatic sideways/upside-down page orientation detection.",
    )
    parser.add_argument(
        "--no-gutters",
        action="store_true",
        help="Disable multi-column gutter splitting.",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable second high-resolution detection pass for small print.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not auto-download missing OCRia-nano-1 weights from HuggingFace.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="ONNX Runtime intra-op threads (0 = runtime default).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output file or directory path for exported OCR results.",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=(
            "auto",
            "markdown",
            "txt",
            "json",
            "csv",
            "srt",
            "labelme",
            "ndjson",
        ),
        default="auto",
        help="Export format when writing --output (or stdout rendering).",
    )
    parser.add_argument(
        "--label-mode",
        choices=("fixed", "text", "prefix"),
        default="fixed",
        help="Label naming strategy for LabelMe export.",
    )
    parser.add_argument(
        "--label-prefix",
        default="ocr_text",
        help="Base label name for LabelMe export (default: ocr_text).",
    )
    parser.add_argument(
        "--shape-type",
        choices=("polygon", "rectangle"),
        default="polygon",
        help="Shape geometry for LabelMe export.",
    )
    parser.add_argument(
        "--replace-existing-ocr",
        action="store_true",
        help="When merging into an existing LabelMe JSON, replace prior OCR shapes.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON summary to stdout.",
    )


def _options_from_args(args: argparse.Namespace) -> OCROptions:
    scripts = ("latin",) if getattr(args, "latin_only", False) else OCRIA_SCRIPT_GROUPS
    return OCROptions(
        model_dir=getattr(args, "model_dir", None),
        backend=getattr(args, "backend", "auto"),
        scripts=scripts,
        det_long_side=int(getattr(args, "det_long_side", 1600) or 1600),
        adaptive_small_print=not bool(getattr(args, "no_adaptive", False)),
        split_gutters=not bool(getattr(args, "no_gutters", False)),
        auto_orient=not bool(getattr(args, "no_orient", False)),
        enable_tiling=bool(getattr(args, "tiling", False)),
        enable_layout=bool(getattr(args, "layout", False)),
        min_confidence=float(getattr(args, "min_conf", 0.0) or 0.0),
        threads=int(getattr(args, "threads", 0) or 0),
        roi=parse_roi(getattr(args, "roi", None)),
        auto_download=not bool(getattr(args, "no_download", False)),
    )


def _emit_result(result: object, args: argparse.Namespace) -> int:
    written_paths: list[Path] = []
    if getattr(args, "output", None):
        written_paths = export_ocr_result(
            result,  # type: ignore[arg-type]
            args.output,
            fmt=getattr(args, "output_format", "auto"),
            label_mode=getattr(args, "label_mode", "fixed"),
            label_prefix=getattr(args, "label_prefix", "ocr_text"),
            shape_type=getattr(args, "shape_type", "polygon"),
            min_confidence=float(getattr(args, "min_conf", 0.0) or 0.0),
            replace_existing_ocr=bool(getattr(args, "replace_existing_ocr", False)),
        )

    payload = result.to_dict()  # type: ignore[attr-defined]
    if written_paths:
        payload["written_paths"] = [str(p) for p in written_paths]

    if getattr(args, "json", False) or getattr(args, "output_format", "auto") == "json":
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if written_paths:
        print(
            f"OCR complete ({payload.get('backend')}, {payload.get('total_lines', payload.get('line_count', 0))} lines). "
            f"Wrote {len(written_paths)} file(s): {written_paths[0]}"
        )
        return 0

    fmt = getattr(args, "output_format", "auto")
    if fmt == "txt":
        print(payload.get("text", ""))
    else:
        print(payload.get("markdown") or payload.get("text", ""))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    scripts = ("latin",) if args.latin_only else OCRIA_SCRIPT_GROUPS
    info = ocr_status(
        args.model_dir,
        scripts=scripts,
        include_layout=bool(getattr(args, "with_layout", False)),
        verify_checksums=bool(args.verify),
    )
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    print(f"Model         : {info['model_id']}")
    print(f"Active Backend: {info['active_backend']}")
    print(f"Ready         : {'yes' if info['ready'] else 'no'}")
    print(f"LayoutNet     : {'ready' if info.get('layout_ready') else 'not installed'}")
    models = info["models"]
    print(f"Model Dir     : {models['model_dir']}")
    print(
        f"Scripts       : {', '.join(models['installed_scripts']) or '(none installed)'}"
    )
    if models["missing_files"]:
        print(f"Missing Files : {', '.join(models['missing_files'])}")
    print("\nRuntimes:")
    for key, rt in info["runtimes"].items():
        state = "ready" if rt["available"] else f"missing ({rt['install_hint']})"
        print(f"  - {key:12s}: {state}")
    for warn in info.get("warnings") or []:
        print(f"Warning       : {warn}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    scripts = ("latin",) if args.latin_only else OCRIA_SCRIPT_GROUPS

    def _on_progress(step: int, total: int | None, msg: str) -> None:
        if not args.json:
            prefix = f"[{step}/{total}] " if total else f"[{step}] "
            print(f"{prefix}{msg}", flush=True)

    status = download_ocria_nano_models(
        args.model_dir,
        scripts=scripts,
        include_layout=bool(getattr(args, "with_layout", False)),
        force=bool(args.force),
        verify_checksums=not bool(args.no_verify),
        progress_callback=_on_progress,
    )
    if args.json:
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0
    print(
        f"OCRia-nano-1 ready in {status['model_dir']} "
        f"(downloaded={len(status.get('downloaded_files', []))}, "
        f"reused={len(status.get('reused_files', []))}, "
        f"scripts={','.join(status.get('installed_scripts', []))}, "
        f"layout={'yes' if status.get('layout_ready') else 'no'})"
    )
    return 0


def _parse_frame_list(raw: str | None) -> list[int] | None:
    if not raw or not str(raw).strip():
        return None
    frames: list[int] = []
    for tok in str(raw).split(","):
        cleaned = tok.strip()
        if not cleaned:
            continue
        try:
            idx = int(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"Invalid frame index {cleaned!r} in --frames; expected non-negative integers."
            ) from exc
        if idx < 0:
            raise ValueError(
                f"Frame indices must be non-negative integers, got {idx} in --frames."
            )
        frames.append(idx)
    return frames or None


def _cmd_run(args: argparse.Namespace) -> int:
    opts = _options_from_args(args)

    def _on_progress(step: int, total: int | None, msg: str) -> None:
        if not args.json:
            prefix = f"[{step}/{total}] " if total else f"[{step}] "
            print(f"{prefix}{msg}", file=sys.stderr, flush=True)

    result = ocr_path(
        args.input,
        options=opts,
        start_page=int(args.start_page),
        end_page=args.end_page,
        max_pages=args.max_pages,
        dpi=int(args.dpi),
        pdf_mode=args.pdf_mode,
        start_frame=int(args.start_frame),
        end_frame=int(args.end_frame),
        step=int(args.step),
        frame_indices=_parse_frame_list(args.frames),
        deduplicate=not bool(args.no_dedup),
        recursive=bool(args.recursive),
        progress_callback=_on_progress,
    )
    return _emit_result(result, args)


def _cmd_image(args: argparse.Namespace) -> int:
    opts = _options_from_args(args)
    result = ocr_image(args.input, options=opts)
    return _emit_result(result, args)


def _cmd_pdf(args: argparse.Namespace) -> int:
    opts = _options_from_args(args)

    def _on_progress(step: int, total: int | None, msg: str) -> None:
        if not args.json:
            prefix = f"[{step}/{total}] " if total else f"[{step}] "
            print(f"{prefix}{msg}", file=sys.stderr, flush=True)

    result = ocr_pdf(
        args.input,
        start_page=int(args.start_page),
        end_page=args.end_page,
        max_pages=args.max_pages,
        dpi=int(args.dpi),
        mode=args.pdf_mode,
        options=opts,
        progress_callback=_on_progress,
    )
    return _emit_result(result, args)


def _cmd_video(args: argparse.Namespace) -> int:
    opts = _options_from_args(args)

    def _on_progress(step: int, total: int | None, msg: str) -> None:
        if not args.json:
            prefix = f"[{step}/{total}] " if total else f"[{step}] "
            print(f"{prefix}{msg}", file=sys.stderr, flush=True)

    result = ocr_video(
        args.input,
        start_frame=int(args.start_frame),
        end_frame=int(args.end_frame),
        step=int(args.step),
        frame_indices=_parse_frame_list(args.frames),
        deduplicate=not bool(args.no_dedup),
        options=opts,
        progress_callback=_on_progress,
    )
    return _emit_result(result, args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annolid-run ocr",
        description=(
            "Run local CPU OCR powered by llamaindex/OCRia-nano-1 on images, "
            "video frames, PDFs, and image directories."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_status = sub.add_parser(
        "status", help="Inspect OCRia-nano-1 models and runtimes."
    )
    p_status.add_argument("--model-dir", default=None)
    p_status.add_argument("--latin-only", action="store_true")
    p_status.add_argument(
        "--with-layout",
        action="store_true",
        help="Also verify LayoutNet (tablenet.onnx) table/layout weights.",
    )
    p_status.add_argument(
        "--verify", action="store_true", help="Verify SHA-256 checksums."
    )
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=_cmd_status)

    p_dl = sub.add_parser(
        "download",
        help="Download and SHA-256 verify OCRia-nano-1 ONNX weights from HuggingFace.",
    )
    p_dl.add_argument("--model-dir", default=None)
    p_dl.add_argument(
        "--latin-only",
        action="store_true",
        help="Download only detector + router + Latin recognizer (~1.45 MB).",
    )
    p_dl.add_argument(
        "--with-layout",
        action="store_true",
        help="Also download LayoutNet (tablenet.onnx, ~17.2 MB) for table & layout parsing.",
    )
    p_dl.add_argument(
        "--force", action="store_true", help="Re-download existing files."
    )
    p_dl.add_argument(
        "--no-verify", action="store_true", help="Skip SHA-256 verification."
    )
    p_dl.add_argument("--json", action="store_true")
    p_dl.set_defaults(func=_cmd_download)

    p_run = sub.add_parser(
        "run",
        help="Auto-detect input type (image, PDF, video, or folder) and run OCRia-nano-1.",
    )
    p_run.add_argument(
        "input", help="Path to an image, PDF, video, or image directory."
    )
    p_run.add_argument("--start-page", type=int, default=1)
    p_run.add_argument("--end-page", type=int, default=None)
    p_run.add_argument("--max-pages", type=int, default=None)
    p_run.add_argument("--dpi", type=int, default=200)
    p_run.add_argument(
        "--pdf-mode",
        choices=("auto", "ocr_only", "hybrid"),
        default="auto",
    )
    p_run.add_argument("--start-frame", type=int, default=0)
    p_run.add_argument("--end-frame", type=int, default=-1)
    p_run.add_argument("--step", type=int, default=30)
    p_run.add_argument(
        "--frames", default=None, help="Comma-separated video frame indices."
    )
    p_run.add_argument("--no-dedup", action="store_true")
    p_run.add_argument("--recursive", action="store_true")
    _add_common_ocr_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_img = sub.add_parser("image", help="Run OCRia-nano-1 on a single raster image.")
    p_img.add_argument("input", help="Image file path.")
    _add_common_ocr_args(p_img)
    p_img.set_defaults(func=_cmd_image)

    p_pdf = sub.add_parser("pdf", help="Run OCRia-nano-1 on a PDF document.")
    p_pdf.add_argument("input", help="PDF file path.")
    p_pdf.add_argument("--start-page", type=int, default=1)
    p_pdf.add_argument("--end-page", type=int, default=None)
    p_pdf.add_argument("--max-pages", type=int, default=None)
    p_pdf.add_argument("--dpi", type=int, default=200)
    p_pdf.add_argument(
        "--pdf-mode",
        choices=("auto", "ocr_only", "hybrid"),
        default="auto",
    )
    _add_common_ocr_args(p_pdf)
    p_pdf.set_defaults(func=_cmd_pdf)

    p_vid = sub.add_parser(
        "video", help="Run OCRia-nano-1 across sampled video frames."
    )
    p_vid.add_argument("input", help="Video file path.")
    p_vid.add_argument("--start-frame", type=int, default=0)
    p_vid.add_argument("--end-frame", type=int, default=-1)
    p_vid.add_argument("--step", type=int, default=30)
    p_vid.add_argument(
        "--frames", default=None, help="Comma-separated video frame indices."
    )
    p_vid.add_argument("--no-dedup", action="store_true")
    _add_common_ocr_args(p_vid)
    p_vid.set_defaults(func=_cmd_video)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
