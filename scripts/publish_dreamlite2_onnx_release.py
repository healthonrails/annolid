#!/usr/bin/env python3
"""Publish an exported DreamLite2 ONNX bundle to a GitHub Release on healthonrails/annolid.

Uploads individual ONNX & tokenizer files with a clean bundle-name prefix so
Annolid clients can download files incrementally, resume interrupted downloads,
and verify per-file SHA-256 checksums without requiring 2x disk space for archive
extraction.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List

DEFAULT_REPO = "healthonrails/annolid"
DEFAULT_TAG = "dreamlite2-onnx-v1"
DEFAULT_TARGET_BRANCH = "main"

BUNDLE_RELATIVE_FILES: tuple[str, ...] = (
    "onnx_manifest.json",
    "vae_encoder.onnx",
    "vae_decoder.onnx",
    "transformer_down.onnx",
    "transformer_core.onnx",
    "text_encoder.onnx",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_notes(
    *,
    bundle_name: str,
    tag: str,
    repo: str,
    manifest: Dict[str, Any],
    entries: List[Dict[str, Any]],
) -> str:
    total_mb = sum(int(e["size_bytes"]) for e in entries) / (1024.0 * 1024.0)
    lines = [
        f"## DreamLite2 Pre-Converted ONNX Runtime Bundle (`{bundle_name}`)",
        "",
        "Pre-converted, quantized, and parity-verified ONNX Runtime weights for **Annolid Canvas Video Frame Editing**.",
        "Annolid automatically downloads, SHA-256 verifies, and caches these files in `~/.annolid/models/` on first use—no PyTorch, Diffusers, or Hugging Face download required at runtime.",
        "",
        "### Architecture & Measured Parity",
        f"- **Variant**: `{manifest.get('variant', 'mobile')}` (`{manifest.get('default_num_inference_steps', 4)}`-step, CFG-free={manifest.get('cfg_free', True)})",
        f"- **Optimization**: `{manifest.get('precision', 'int8')}` — FP32 TAEF2 VAE, leaf-protected `A8W8` INT8 U-DiT, weight-only `W8A32` per-channel INT8 + FP16-embedding Qwen3.5-0.8B (recursive 2×2 block unit-lower-triangular solver, zero custom ONNX ops)",
        f"- **Total Download Size**: `{total_mb:.1f} MB` (`{len(entries)}` individual SHA-256-verified files, resumable)",
        "- **Upstream Attribution & License**: Converted from [ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2), licensed under **CC BY-NC 4.0 (non-commercial research use only)**. Modifications: exported to ONNX opset 17 and quantized for CPU/edge ONNX Runtime inference.",
        "",
        "### Assets & SHA-256 Checksums",
        "",
        "| Asset | Target Path | Size (MB) | SHA-256 |",
        "| --- | --- | ---: | --- |",
    ]
    for e in entries:
        mb = int(e["size_bytes"]) / (1024.0 * 1024.0)
        lines.append(
            f"| `{e['asset_name']}` | `{e['relative_path']}` | {mb:.2f} | `{e['sha256']}` |"
        )
    lines.extend(
        [
            "",
            f"Base URL: `https://github.com/{repo}/releases/download/{tag}/`",
        ]
    )
    return "\n".join(lines) + "\n"


def _stage_bundle_assets(
    bundle_dir: Path,
    stage_dir: Path,
    *,
    bundle_name: str,
) -> tuple[Dict[str, Any], List[Dict[str, Any]], List[Path]]:
    manifest_src = bundle_dir / "onnx_manifest.json"
    if not manifest_src.is_file():
        raise FileNotFoundError(f"Missing onnx_manifest.json in {bundle_dir}")

    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    # Guarantee zero machine-local paths in published metadata.
    manifest["source_bundle_dir"] = None
    staged_manifest = stage_dir / f"{bundle_name}--onnx_manifest.json"
    if manifest_src.read_text(encoding="utf-8").find("source_bundle_dir") >= 0:
        # Preserve original bytes when source_bundle_dir is already null so local
        # SHA-256 matches the published file identically.
        raw_orig = json.loads(manifest_src.read_text(encoding="utf-8"))
        if raw_orig.get("source_bundle_dir") is None:
            shutil.copy2(manifest_src, staged_manifest)
        else:
            staged_manifest.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
    else:
        shutil.copy2(manifest_src, staged_manifest)

    entries: List[Dict[str, Any]] = []
    upload_paths: List[Path] = []

    for rel in BUNDLE_RELATIVE_FILES:
        src = bundle_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required bundle file missing: {src}")
        if src.with_name(f"{src.name}.data").is_file():
            raise RuntimeError(
                f"External data shard detected for {src.name}; publish only self-contained ONNX files."
            )
        leaf = Path(rel).name
        asset_name = f"{bundle_name}--{leaf}"
        staged = stage_dir / asset_name
        if rel != "onnx_manifest.json":
            # Hardlink (zero extra disk space) with symlink fallback across filesystems.
            try:
                os.link(src.resolve(), staged)
            except OSError:
                staged.symlink_to(src.resolve())
        real_path = staged.resolve()
        size_bytes = real_path.stat().st_size
        digest = _sha256_file(real_path)
        entries.append(
            {
                "asset_name": asset_name,
                "relative_path": rel,
                "size_bytes": int(size_bytes),
                "sha256": digest,
            }
        )
        upload_paths.append(staged)

    checksums_name = f"{bundle_name}--checksums.json"
    checksums_path = stage_dir / checksums_name
    checksums_payload = {
        "schema_version": 1,
        "bundle_name": bundle_name,
        "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "variant": manifest.get("variant", "mobile"),
        "precision": manifest.get("precision", "int8"),
        "upstream_repo": "https://huggingface.co/ByteDance/DreamLite2",
        "license": "CC BY-NC 4.0 (non-commercial use only)",
        "files": entries,
    }
    checksums_path.write_text(
        json.dumps(checksums_payload, indent=2) + "\n", encoding="utf-8"
    )
    upload_paths.append(checksums_path)
    return manifest, entries, upload_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Upload a DreamLite2 ONNX bundle to GitHub Releases."
    )
    parser.add_argument(
        "--bundle-dir",
        required=True,
        help="Path to the local exported DreamLite2 ONNX bundle directory.",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"GitHub repository owner/name (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--tag",
        default=DEFAULT_TAG,
        help=f"GitHub Release tag (default: {DEFAULT_TAG}).",
    )
    parser.add_argument(
        "--target",
        default=DEFAULT_TARGET_BRANCH,
        help=f"Target branch/commit if creating the release (default: {DEFAULT_TARGET_BRANCH}).",
    )
    parser.add_argument(
        "--bundle-name",
        default=None,
        help="Asset prefix name (default: bundle directory basename).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute checksums and print release metadata without uploading.",
    )
    args = parser.parse_args(argv)

    bundle_dir = Path(args.bundle_dir).expanduser().resolve()
    bundle_name = (args.bundle_name or bundle_dir.name).strip()

    with tempfile.TemporaryDirectory(prefix="dreamlite2_gh_stage_") as tmp:
        stage_dir = Path(tmp)
        manifest, entries, upload_paths = _stage_bundle_assets(
            bundle_dir, stage_dir, bundle_name=bundle_name
        )
        notes = _release_notes(
            bundle_name=bundle_name,
            tag=args.tag,
            repo=args.repo,
            manifest=manifest,
            entries=entries,
        )
        if args.dry_run:
            print(notes)
            print(json.dumps(entries, indent=2))
            return 0

        notes_file = stage_dir / "release_notes.md"
        notes_file.write_text(notes, encoding="utf-8")

        # Check whether release tag already exists
        view = subprocess.run(
            ["gh", "release", "view", args.tag, "--repo", args.repo],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if view.returncode != 0:
            print(
                f"Creating GitHub release {args.tag} on {args.repo} (latest=false)...",
                flush=True,
            )
            subprocess.run(
                [
                    "gh",
                    "release",
                    "create",
                    args.tag,
                    "--repo",
                    args.repo,
                    "--target",
                    args.target,
                    "--title",
                    "DreamLite2 ONNX Model Assets (v1)",
                    "--notes-file",
                    str(notes_file),
                    "--latest=false",
                ],
                check=True,
                timeout=120,
            )
        else:
            print(f"Updating existing release notes on {args.tag}...", flush=True)
            subprocess.run(
                [
                    "gh",
                    "release",
                    "edit",
                    args.tag,
                    "--repo",
                    args.repo,
                    "--notes-file",
                    str(notes_file),
                    "--latest=false",
                ],
                check=True,
                timeout=120,
            )

        # Upload assets one at a time for clear progress and reliable large uploads
        for idx, asset_path in enumerate(upload_paths, start=1):
            size_mb = asset_path.resolve().stat().st_size / (1024.0 * 1024.0)
            print(
                f"[{idx}/{len(upload_paths)}] Uploading {asset_path.name} ({size_mb:.2f} MB)...",
                flush=True,
            )
            subprocess.run(
                [
                    "gh",
                    "release",
                    "upload",
                    args.tag,
                    str(asset_path),
                    "--repo",
                    args.repo,
                    "--clobber",
                ],
                check=True,
                timeout=1800,
            )

        print(
            f"Published {len(upload_paths)} assets to https://github.com/{args.repo}/releases/tag/{args.tag}",
            flush=True,
        )
        print(json.dumps(entries, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
