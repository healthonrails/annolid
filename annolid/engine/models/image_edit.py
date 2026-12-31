"""CLI plugin ``annolid-run predict image-edit`` powered by ByteDance/DreamLite2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

from annolid.engine.registry import ModelPluginBase, register_model


@register_model
class ImageEditPlugin(ModelPluginBase):
    name = "image-edit"
    description = (
        "Image generation, instruction-guided editing, mask inpainting, and "
        "multi-reference composition powered by ByteDance/DreamLite2 (0.39B Hybrid DiT)."
    )
    predict_help_sections = (
        (
            "Required inputs",
            (
                "--prompt",
                "--mode",
                "--init-img",
                "--mask",
                "--ref-image",
                "--list-variants",
            ),
        ),
        (
            "DreamLite2 model & runtime",
            (
                "--variant",
                "--model-id",
                "--runtime",
                "--onnx-provider",
                "--device",
                "--dtype",
                "--local-files-only",
            ),
        ),
        (
            "ONNX optimization & conversion",
            (
                "--export-onnx",
                "--precision",
                "--opset",
                "--skip-text-encoder",
                "--verify-onnx",
                "--benchmark-onnx",
            ),
        ),
        (
            "Outputs and run location",
            (
                "--output",
                "--num-images",
            ),
        ),
        (
            "Generation, guidance, and mask controls",
            (
                "--width",
                "--height",
                "--steps",
                "--cfg-scale",
                "--text-guidance-scale",
                "--image-guidance-scale",
                "--seed",
                "--negative-prompt",
                "--mask-dilate",
                "--mask-feather",
                "--preserve-unmasked",
            ),
        ),
    )

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--variant",
            choices=("mobile", "base"),
            default=None,
            help=(
                "DreamLite2 checkpoint variant: 'mobile' (4-step CFG-free, default) "
                "or 'base' (20-step dual-CFG). Inferred automatically if --model-id "
                "points to DreamLite2-base or DreamLite2-mobile."
            ),
        )
        parser.add_argument(
            "--model-id",
            default=None,
            help=(
                "Hugging Face repo id (default: ByteDance/DreamLite2), "
                "repo/subfolder (e.g. ByteDance/DreamLite2/DreamLite2-base), "
                "or local DreamLite2 directory (or set ANNOLID_DREAMLITE2_MODEL_ID)."
            ),
        )
        parser.add_argument(
            "--list-variants",
            action="store_true",
            help="Print available ByteDance/DreamLite2 variants as JSON and exit.",
        )
        parser.add_argument(
            "--mode",
            choices=("text_to_image", "image_to_image", "inpaint", "ref_image_edit"),
            default=None,
            help="Edit mode (default: inferred from provided inputs).",
        )
        parser.add_argument(
            "--prompt",
            default=None,
            help="Text prompt or edit instruction (required unless --list-variants).",
        )
        parser.add_argument(
            "--negative-prompt",
            default="",
            help="Optional negative prompt (used by the 'base' CFG variant).",
        )
        parser.add_argument(
            "--width",
            type=int,
            default=None,
            help="Output width in pixels (default: 1024 for T2I, source size for edit).",
        )
        parser.add_argument(
            "--height",
            type=int,
            default=None,
            help="Output height in pixels (default: 1024 for T2I, source size for edit).",
        )
        parser.add_argument(
            "--steps",
            type=int,
            default=None,
            help="Denoising steps (default: 4 for mobile, 20 for base).",
        )
        parser.add_argument(
            "--cfg-scale",
            type=float,
            default=None,
            help="Text-to-image CFG scale for 'base' variant (default: 7.5).",
        )
        parser.add_argument(
            "--text-guidance-scale",
            type=float,
            default=None,
            help="Edit/compose text CFG scale for 'base' variant (default: 4.0).",
        )
        parser.add_argument(
            "--image-guidance-scale",
            type=float,
            default=None,
            help="Edit/compose image CFG scale for 'base' variant (default: 1.5).",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            help="Random seed; omit for a random seed.",
        )
        parser.add_argument(
            "--num-images",
            type=int,
            default=1,
            help="Number of images to generate (default: 1).",
        )
        parser.add_argument(
            "--output",
            default="output.png",
            help="Output image path (default: output.png). Multiple images get a numeric suffix.",
        )

        parser.add_argument(
            "--init-img",
            default=None,
            help="Source image path for image_to_image, inpaint, or ref_image_edit.",
        )
        parser.add_argument(
            "--mask",
            default=None,
            help="Mask image path for inpaint mode (white = edit, black = preserve).",
        )
        parser.add_argument(
            "--mask-dilate",
            type=int,
            default=0,
            help="Dilate inpaint mask by N pixels before compositing (default: 0).",
        )
        parser.add_argument(
            "--mask-feather",
            type=int,
            default=0,
            help="Feather inpaint mask edges with Gaussian radius N px (default: 0).",
        )
        parser.add_argument(
            "--preserve-unmasked",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Composite inpaint outputs strictly inside the mask (default: enabled).",
        )
        parser.add_argument(
            "--ref-image",
            action="append",
            default=[],
            help="Reference image path (repeatable, up to 3) for multi-image composition.",
        )

        parser.add_argument(
            "--runtime",
            choices=("auto", "pytorch", "onnx"),
            default="auto",
            help=(
                "Execution runtime: auto (uses ONNX automatically when --model-id points "
                "to an ONNX bundle, else PyTorch), pytorch, or onnx (default: auto)."
            ),
        )
        parser.add_argument(
            "--onnx-provider",
            default="auto",
            help="ONNX Runtime Execution Provider: auto|cpu|cuda|coreml|dml (default: auto).",
        )
        parser.add_argument(
            "--device",
            default="auto",
            help="Inference device: auto|cuda|mps|cpu|ascend (default: auto).",
        )
        parser.add_argument(
            "--dtype",
            default="auto",
            help="Inference precision: auto|bfloat16|float16|float32 (default: auto).",
        )
        parser.add_argument(
            "--local-files-only",
            action="store_true",
            help="Use only locally cached Hugging Face Hub files without network downloads.",
        )

        # ONNX conversion & optimization flags
        parser.add_argument(
            "--export-onnx",
            default=None,
            help=(
                "Export and optimize DreamLite2 into the specified ONNX bundle directory "
                "(e.g. ./dreamlite2_mobile_onnx) and exit."
            ),
        )
        parser.add_argument(
            "--precision",
            choices=("fp32", "fp16", "int8", "hybrid"),
            default="int8",
            help=(
                "ONNX optimization profile for --export-onnx: "
                "int8 (leaf-protected dynamic INT8 + FP16 embeddings, recommended CPU), "
                "fp16 (safe mixed-precision FP16), hybrid (INT8 text + FP16 DiT), or fp32."
            ),
        )
        parser.add_argument(
            "--opset",
            type=int,
            default=17,
            help="ONNX opset version for --export-onnx (default: 17).",
        )
        parser.add_argument(
            "--skip-text-encoder",
            action="store_true",
            help="Export only VAE + Transformer subgraphs (skip Qwen3.5 text_encoder.onnx).",
        )
        parser.add_argument(
            "--verify-onnx",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Verify ONNX vs. PyTorch numerical parity after export (default: enabled).",
        )
        parser.add_argument(
            "--benchmark-onnx",
            action="store_true",
            help="Run a PyTorch vs. ONNX latency benchmark after --export-onnx.",
        )

        # Deprecated compatibility shims for pre-DreamLite2 scripts.
        parser.add_argument(
            "--backend",
            default=None,
            help=argparse.SUPPRESS,
        )
        parser.add_argument(
            "--list-backends",
            action="store_true",
            help=argparse.SUPPRESS,
        )
        parser.add_argument(
            "--strength",
            type=float,
            default=None,
            help=argparse.SUPPRESS,
        )

    def predict(self, args: argparse.Namespace) -> int:
        from annolid.image_editing.backend import create_backend, list_backends
        from annolid.image_editing.errors import ImageEditingError
        from annolid.image_editing.hub import list_variants
        from annolid.image_editing.types import (
            DREAMLITE2_REPO_ID,
            DREAMLITE2_REPO_URL,
            DREAMLITE2_WEIGHTS_LICENSE,
            ImageEditRequest,
        )

        if getattr(args, "list_backends", False):
            print(
                "Warning: --list-backends is deprecated; use --list-variants instead.",
                file=sys.stderr,
            )
            print(
                json.dumps(
                    {
                        "backends": list_backends(),
                        "default": "dreamlite2",
                        "repo_id": DREAMLITE2_REPO_ID,
                        "variants": [spec.name for spec in list_variants()],
                    },
                    indent=2,
                )
            )
            return 0

        if getattr(args, "list_variants", False):
            payload = {
                "repo_id": DREAMLITE2_REPO_ID,
                "repo_url": DREAMLITE2_REPO_URL,
                "weights_license": DREAMLITE2_WEIGHTS_LICENSE,
                "variants": [
                    {
                        "name": spec.name,
                        "label": spec.label,
                        "subfolder": spec.subfolder,
                        "default_steps": spec.default_steps,
                        "cfg_free": spec.cfg_free,
                        "default_guidance_scale": spec.default_guidance_scale,
                        "default_text_guidance_scale": spec.default_text_guidance_scale,
                        "default_image_guidance_scale": spec.default_image_guidance_scale,
                        "description": spec.description,
                    }
                    for spec in list_variants()
                ],
            }
            print(json.dumps(payload, indent=2))
            return 0

        if getattr(args, "export_onnx", None):
            from annolid.image_editing.dreamlite2.onnx_export import (
                DreamLite2OnnxExportConfig,
                export_dreamlite2_to_onnx,
            )
            from annolid.infrastructure.capabilities import ensure_capability

            ensure_capability(
                "image_editing",
                reason="annolid-run predict image-edit --export-onnx (DreamLite2 ONNX conversion)",
            )
            try:
                export_cfg = DreamLite2OnnxExportConfig(
                    model_id=str(getattr(args, "model_id", None) or DREAMLITE2_REPO_ID),
                    variant=getattr(args, "variant", None),
                    output_dir=str(args.export_onnx),
                    precision=str(getattr(args, "precision", "int8")),
                    opset=int(getattr(args, "opset", 17)),
                    include_text_encoder=not bool(
                        getattr(args, "skip_text_encoder", False)
                    ),
                    verify=bool(getattr(args, "verify_onnx", True)),
                    benchmark=bool(getattr(args, "benchmark_onnx", False)),
                    local_files_only=bool(getattr(args, "local_files_only", False)),
                )
                report = export_dreamlite2_to_onnx(export_cfg)
            except (ImageEditingError, ValueError, FileNotFoundError) as exc:
                print(str(exc), file=sys.stderr)
                return 1
            print(json.dumps(report.to_dict(), indent=2))
            return 0

        if not (getattr(args, "prompt", None) or "").strip():
            print("Error: --prompt is required.", file=sys.stderr)
            return 2

        legacy_backend = getattr(args, "backend", None)
        if legacy_backend is not None:
            key = str(legacy_backend).strip().lower()
            if key in {"auto", "diffusers"}:
                print(
                    f"Warning: --backend {legacy_backend!r} is deprecated; "
                    "routing to ByteDance/DreamLite2.",
                    file=sys.stderr,
                )
            elif key not in {"", "dreamlite2", "dreamlite"}:
                print(
                    f"Error: legacy backend {legacy_backend!r} has been replaced by "
                    "ByteDance/DreamLite2. Omit --backend and use --variant mobile|base.",
                    file=sys.stderr,
                )
                return 2

        if getattr(args, "strength", None) is not None:
            print(
                "Warning: --strength is deprecated and ignored by DreamLite2 "
                "(use --text-guidance-scale / --image-guidance-scale with --variant base).",
                file=sys.stderr,
            )

        from annolid.image_editing.backend import (
            _is_onnx_runtime_importable,
            resolve_dreamlite2_onnx_source,
        )
        from annolid.image_editing.hub import parse_model_source
        from annolid.image_editing.onnx_hub import (
            has_published_dreamlite2_onnx_release,
            is_onnx_auto_download_enabled,
        )

        req_runtime = str(getattr(args, "runtime", "auto") or "auto").strip().lower()
        req_model_id = str(getattr(args, "model_id", None) or DREAMLITE2_REPO_ID)
        req_variant = getattr(args, "variant", None)
        req_local_only = bool(getattr(args, "local_files_only", False))
        resolved_onnx = resolve_dreamlite2_onnx_source(
            req_model_id, variant=req_variant, runtime=req_runtime
        )
        repo_or_path, norm_variant, _ = parse_model_source(
            req_model_id, variant=req_variant
        )
        can_auto_download_onnx = (
            resolved_onnx is None
            and req_runtime in {"auto", "onnx"}
            and not req_local_only
            and repo_or_path.lower() == DREAMLITE2_REPO_ID.lower()
            and is_onnx_auto_download_enabled()
            and has_published_dreamlite2_onnx_release(norm_variant)
            and (req_runtime == "onnx" or _is_onnx_runtime_importable())
        )
        using_onnx = (
            req_runtime == "onnx"
            or (req_runtime == "auto" and resolved_onnx is not None)
            or can_auto_download_onnx
        )
        from annolid.infrastructure.capabilities import ensure_capability

        if using_onnx:
            ensure_capability(
                "image_editing_onnx",
                reason="annolid-run predict image-edit (DreamLite2 ONNX Runtime)",
            )
        else:
            ensure_capability(
                "image_editing",
                reason="annolid-run predict image-edit (ByteDance/DreamLite2)",
            )

        mode = args.mode
        if not mode:
            if args.mask:
                mode = "inpaint"
            elif args.ref_image:
                mode = "ref_image_edit"
            elif args.init_img:
                mode = "image_to_image"
            else:
                mode = "text_to_image"

        try:
            init_image = (
                _load_pil_image(args.init_img, mode="RGB") if args.init_img else None
            )
            mask_image = _load_pil_image(args.mask, mode="L") if args.mask else None
            ref_images = (
                [_load_pil_image(p, mode="RGB") for p in args.ref_image]
                if args.ref_image
                else None
            )

            request = ImageEditRequest(
                mode=mode,
                prompt=str(args.prompt),
                negative_prompt=str(args.negative_prompt or ""),
                width=(int(args.width) if args.width is not None else None),
                height=(int(args.height) if args.height is not None else None),
                steps=(int(args.steps) if args.steps is not None else None),
                cfg_scale=(
                    float(args.cfg_scale) if args.cfg_scale is not None else None
                ),
                text_guidance_scale=(
                    float(args.text_guidance_scale)
                    if args.text_guidance_scale is not None
                    else None
                ),
                image_guidance_scale=(
                    float(args.image_guidance_scale)
                    if args.image_guidance_scale is not None
                    else None
                ),
                seed=(int(args.seed) if args.seed is not None else None),
                init_image=init_image,
                mask_image=mask_image,
                ref_images=ref_images,
                num_images=int(args.num_images),
                mask_dilate=int(getattr(args, "mask_dilate", 0) or 0),
                mask_feather=int(getattr(args, "mask_feather", 0) or 0),
                preserve_unmasked=bool(getattr(args, "preserve_unmasked", True)),
            )

            backend = create_backend(
                variant=getattr(args, "variant", None),
                model_id=getattr(args, "model_id", None),
                device=str(args.device),
                dtype=str(args.dtype),
                local_files_only=bool(args.local_files_only),
                runtime=req_runtime,
                onnx_provider=str(getattr(args, "onnx_provider", "auto") or "auto"),
            )
            result = backend.run(request)
        except (ImageEditingError, ValueError, FileNotFoundError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

        out_paths = _save_images(
            result.images,
            output=Path(str(args.output)).expanduser().resolve(),
        )
        summary = {
            "backend": getattr(backend, "name", "dreamlite2"),
            "mode": mode,
            "outputs": [str(p) for p in out_paths],
            "meta": dict(getattr(result, "meta", {}) or {}),
        }
        print(json.dumps(summary, indent=2))
        return 0


def _load_pil_image(path: str, *, mode: str):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert(mode).copy()


def _save_image_atomic(image, dest: Path) -> None:
    from annolid.utils.atomic_io import atomic_save_pil_image

    atomic_save_pil_image(image, dest)


def _save_images(images, *, output: Path) -> List[Path]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(images) == 1:
        _save_image_atomic(images[0], output)
        return [output]

    stem = output.stem
    suffix = output.suffix or ".png"
    out_paths: List[Path] = []
    for idx, img in enumerate(images):
        path = output.with_name(f"{stem}_{idx:03d}{suffix}")
        _save_image_atomic(img, path)
        out_paths.append(path)
    return out_paths
