from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from PIL import Image

from annolid.image_editing.backends.base import ImageEditingBackend
from annolid.image_editing.errors import ExternalCommandError, InvalidRequestError
from annolid.image_editing.mask_utils import (
    composite_inpaint_result,
    prepare_edit_mask,
)
from annolid.image_editing.types import ImageEditRequest, ImageEditResult

logger = logging.getLogger(__name__)


def _ensure_file(path: str, label: str) -> str:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"{label} not found: {p}")
    return str(p)


def resolve_sd_cli_binary(sd_cli_path: Optional[str]) -> str:
    """Resolve an explicit ``sd-cli`` path or discover it on ``PATH``."""
    raw = (sd_cli_path or "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.exists():
            return str(candidate.resolve())
        found = shutil.which(raw)
        if found:
            return str(Path(found).resolve())
        raise FileNotFoundError(f"sd-cli not found: {candidate}")

    for name in ("sd-cli", "sd"):
        found = shutil.which(name)
        if found:
            return str(Path(found).resolve())
    raise FileNotFoundError(
        "sd-cli binary not found on PATH; pass sd_cli_path explicitly."
    )


@dataclass
class StableDiffusionCppBackend(ImageEditingBackend):
    """Model-agnostic backend delegating to stable-diffusion.cpp's ``sd-cli`` binary."""

    sd_cli_path: Optional[str] = None

    # Either provide a monolithic checkpoint via --model, or split weights.
    model_path: Optional[str] = None
    diffusion_model_path: Optional[str] = None
    vae_path: Optional[str] = None
    clip_l_path: Optional[str] = None
    clip_g_path: Optional[str] = None
    t5xxl_path: Optional[str] = None
    llm_path: Optional[str] = None
    llm_vision_path: Optional[str] = None

    offload_to_cpu: bool = True
    mmap: bool = True
    timeout_s: Optional[float] = 600.0
    extra_args: Tuple[str, ...] = ()

    name: str = "stable-diffusion.cpp"

    _proc_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _active_proc: Optional[subprocess.Popen[str]] = field(
        default=None, init=False, repr=False
    )
    _cancel_requested: bool = field(default=False, init=False, repr=False)

    def cancel(self) -> None:
        self._cancel_requested = True
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except (OSError, subprocess.SubprocessError, RuntimeError):
                logger.debug(
                    "Failed to terminate stable-diffusion.cpp subprocess during cancel",
                    exc_info=True,
                )

    def run(self, request: ImageEditRequest) -> ImageEditResult:
        self._cancel_requested = False
        sd_cli = resolve_sd_cli_binary(self.sd_cli_path)
        ctx_args = self._build_context_args()

        with tempfile.TemporaryDirectory(prefix="annolid_sdcpp_") as tmp_dir:
            tmp = Path(tmp_dir)
            init_img_path = None
            mask_img_path = None
            ref_img_paths: List[str] = []
            init_rgb: Optional[Image.Image] = None
            prepared_mask: Optional[Image.Image] = None

            if request.init_image is not None:
                init_rgb = request.init_image.convert("RGB")
                init_img_path = str(tmp / "init.png")
                init_rgb.save(init_img_path)
            if request.mask_image is not None:
                target_sz = (
                    init_rgb.size
                    if init_rgb is not None
                    else (int(request.width), int(request.height))
                )
                prepared_mask = prepare_edit_mask(
                    request.mask_image,
                    target_sz,
                    dilate_px=request.mask_dilate,
                    feather_px=request.mask_feather,
                )
                mask_img_path = str(tmp / "mask.png")
                prepared_mask.save(mask_img_path)
            if request.ref_images:
                for idx, img in enumerate(request.ref_images):
                    path = str(tmp / f"ref_{idx}.png")
                    img.convert("RGB").save(path)
                    ref_img_paths.append(path)

            output_pattern = str(tmp / "output_%03d.png")
            cmd = self.build_command(
                request,
                sd_cli=sd_cli,
                ctx_args=ctx_args,
                output=output_pattern,
                init_img=init_img_path,
                mask_img=mask_img_path,
                ref_imgs=tuple(ref_img_paths),
            )

            stdout, stderr, returncode = self._run_subprocess(cmd)

            if self._cancel_requested:
                raise ExternalCommandError(
                    "stable-diffusion.cpp generation cancelled",
                    command=cmd,
                    stdout=stdout,
                    stderr=stderr,
                    returncode=returncode,
                )

            if returncode != 0:
                hint = ""
                if (
                    "unsupported op 'DIAG_MASK_INF'" in stderr
                    and "ggml_metal" in stderr
                ):
                    hint = (
                        "Metal backend crash: ggml-metal does not support DIAG_MASK_INF for this build.\n"
                        "Fix: update/rebuild stable-diffusion.cpp from a newer commit, or build a CPU-only sd-cli "
                        "by disabling Metal (e.g. `cmake -B build-cpu -DGGML_METAL=OFF`), then point Annolid to that sd-cli.\n"
                    )
                raise ExternalCommandError(
                    hint + "stable-diffusion.cpp failed",
                    command=cmd,
                    stdout=stdout,
                    stderr=stderr,
                    returncode=returncode,
                )

            images = self._collect_outputs(
                tmp=tmp,
                output_pattern=output_pattern,
                count=int(request.num_images),
                cmd=cmd,
                stdout=stdout,
                stderr=stderr,
                returncode=returncode,
            )

            if (
                request.mode == "inpaint"
                and request.preserve_unmasked
                and init_rgb is not None
                and prepared_mask is not None
            ):
                images = [
                    composite_inpaint_result(init_rgb, img, prepared_mask)
                    for img in images
                ]

            return ImageEditResult(
                images=images,
                meta={
                    "backend": self.name,
                    "mode": request.mode,
                    "command": cmd,
                },
            )

    def _run_subprocess(self, cmd: List[str]) -> Tuple[str, str, int]:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=os.environ.copy(),
        )
        with self._proc_lock:
            self._active_proc = proc
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_s)
            return stdout or "", stderr or "", int(proc.returncode or 0)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            out, err = proc.communicate()
            raise ExternalCommandError(
                f"stable-diffusion.cpp timed out after {self.timeout_s}s",
                command=cmd,
                stdout=out,
                stderr=err,
                returncode=proc.returncode,
            ) from exc
        finally:
            with self._proc_lock:
                self._active_proc = None

    @staticmethod
    def _collect_outputs(
        *,
        tmp: Path,
        output_pattern: str,
        count: int,
        cmd: List[str],
        stdout: str,
        stderr: str,
        returncode: int,
    ) -> List[Image.Image]:
        images: List[Image.Image] = []
        for i in range(count):
            candidates = [
                Path(output_pattern % i),
                tmp / f"output_{i}.png",
            ]
            if count == 1 and i == 0:
                candidates.append(Path(output_pattern))
                candidates.append(tmp / "output.png")
            found = next((p for p in candidates if p.exists()), None)
            if found is None:
                raise ExternalCommandError(
                    f"Expected output image not found: {candidates[0]}",
                    command=cmd,
                    stdout=stdout,
                    stderr=stderr,
                    returncode=returncode,
                )
            with Image.open(found) as im:
                images.append(im.convert("RGB").copy())
        return images

    def _build_context_args(self) -> List[str]:
        args: List[str] = []

        if self.model_path:
            args.extend(["--model", _ensure_file(self.model_path, "model")])
            if self.vae_path:
                args.extend(["--vae", _ensure_file(self.vae_path, "vae")])
        else:
            if not self.diffusion_model_path:
                raise InvalidRequestError(
                    "StableDiffusionCppBackend requires either model_path or diffusion_model_path"
                )
            args.extend(
                [
                    "--diffusion-model",
                    _ensure_file(self.diffusion_model_path, "diffusion model"),
                ]
            )
            if self.vae_path:
                args.extend(["--vae", _ensure_file(self.vae_path, "vae")])
            if self.clip_l_path:
                args.extend(["--clip_l", _ensure_file(self.clip_l_path, "clip_l")])
            if self.clip_g_path:
                args.extend(["--clip_g", _ensure_file(self.clip_g_path, "clip_g")])
            if self.t5xxl_path:
                args.extend(["--t5xxl", _ensure_file(self.t5xxl_path, "t5xxl")])
            if self.llm_path:
                args.extend(["--llm", _ensure_file(self.llm_path, "llm")])
            if self.llm_vision_path:
                args.extend(
                    ["--llm_vision", _ensure_file(self.llm_vision_path, "llm_vision")]
                )

        if self.offload_to_cpu:
            args.append("--offload-to-cpu")
        if self.mmap:
            args.append("--mmap")
        args.extend(list(self.extra_args or ()))
        return args

    @staticmethod
    def build_command(
        request: ImageEditRequest,
        *,
        sd_cli: str,
        ctx_args: Sequence[str],
        output: str,
        init_img: Optional[str],
        mask_img: Optional[str],
        ref_imgs: Sequence[str],
    ) -> List[str]:
        cmd: List[str] = [sd_cli, *list(ctx_args)]

        cmd.extend(["--output", str(output)])
        cmd.extend(["--output-begin-idx", "0"])
        cmd.extend(["--batch-count", str(int(request.num_images))])

        cmd.extend(["--prompt", request.prompt])
        if request.negative_prompt:
            cmd.extend(["--negative-prompt", request.negative_prompt])

        cmd.extend(["--height", str(int(request.height))])
        cmd.extend(["--width", str(int(request.width))])
        cmd.extend(["--steps", str(int(request.steps))])
        cmd.extend(["--cfg-scale", str(float(request.cfg_scale))])

        if request.seed is None:
            cmd.extend(["--seed", "-1"])
        else:
            cmd.extend(["--seed", str(int(request.seed))])

        if request.mode in ("image_to_image", "inpaint"):
            if not init_img:
                raise InvalidRequestError(
                    "init_img is required for image_to_image/inpaint"
                )
            cmd.extend(["--init-img", init_img])
            cmd.extend(["--strength", str(float(request.strength))])

        if request.mode == "inpaint":
            if not mask_img:
                raise InvalidRequestError("mask_img is required for inpaint")
            cmd.extend(["--mask", mask_img])

        if request.mode == "ref_image_edit":
            if not ref_imgs:
                raise InvalidRequestError("ref_imgs is required for ref_image_edit")
            for path in ref_imgs:
                cmd.extend(["--ref-image", path])

        return cmd
