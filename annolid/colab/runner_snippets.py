"""Shared remote-execution Python code snippets for Colab runner scripts and notebooks.

Both `annolid.colab.packaging` (remote runner script generator) and
`annolid.colab.notebooks` (Colab `.ipynb` notebook generator) import these
snippets so archive safety, YOLO YAML path normalization, CLI flag filtering,
legacy `yolo_labelme` Qt probing, and output zipping live in one source of truth.
"""

from __future__ import annotations

SNIPPET_SAFE_EXTRACT_ZIP = """\
def safe_extract_zip(
    archive_path: Path,
    target_dir: Path,
    *,
    max_entries: int = 100000,
    max_total_bytes: int = 20 * 1024 * 1024 * 1024,
) -> None:
    import stat

    target_root = target_dir.resolve()
    total_extracted = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ValueError(f"Archive contains too many entries ({len(infos)} > {max_entries})")
        for info in infos:
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Refusing to extract symlink from archive: {info.filename}")
            raw_name = str(info.filename or "").replace("\\\\", "/")
            if (
                "\\x00" in raw_name
                or raw_name.startswith("/")
                or (len(raw_name) >= 2 and raw_name[1] == ":")
            ):
                raise ValueError(f"Unsafe archive entry: {info.filename}")
            rel = Path(raw_name)
            if rel.is_absolute() or rel.drive or ".." in rel.parts:
                raise ValueError(f"Unsafe archive entry: {info.filename}")
            probe = target_root
            for part in rel.parts:
                if part in {"", "."}:
                    continue
                probe = probe / part
                if probe.is_symlink():
                    raise ValueError(f"Refusing to overwrite symlink: {info.filename}")
            dest = (target_root / rel).resolve()
            if target_root != dest and target_root not in dest.parents:
                raise ValueError(f"Unsafe archive entry: {info.filename}")
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                while True:
                    chunk = src_f.read(256 * 1024)
                    if not chunk:
                        break
                    total_extracted += len(chunk)
                    if total_extracted > max_total_bytes:
                        raise ValueError(
                            f"Archive exceeded max uncompressed size ({max_total_bytes} bytes)"
                        )
                    dst_f.write(chunk)
"""

SNIPPET_NORMALIZE_YOLO_YAML = """\
def normalize_extracted_yolo_yaml_paths(input_dir: Path, log_fn=None) -> None:
    try:
        import yaml as _yaml

        for _yml in sorted(input_dir.rglob("data.yaml")):
            _cfg = _yaml.safe_load(_yml.read_text(encoding="utf-8"))
            if isinstance(_cfg, dict):
                _raw_p = str(_cfg.get("path", "")).strip()
                if _raw_p in {"", "."} or (
                    Path(_raw_p).is_absolute() and not Path(_raw_p).exists()
                ):
                    _cfg["path"] = str(_yml.parent.resolve())
                    _yml.write_text(_yaml.safe_dump(_cfg, sort_keys=False), encoding="utf-8")
                    if log_fn is not None:
                        log_fn(f"Resolved dataset YAML path -> {_cfg['path']}")
    except Exception as _yaml_exc:
        if log_fn is not None:
            log_fn(f"[WARN] Could not normalize extracted data.yaml path: {_yaml_exc}")
"""

SNIPPET_FILTER_SUPPORTED_CLI_FLAGS = """\
def filter_supported_cli_flags(cmd: list[str], log_fn=print) -> list[str]:
    if len(cmd) < 3:
        return cmd
    sub_idx = -1
    for idx, tok in enumerate(cmd[:-1]):
        if tok in {"train", "predict"}:
            sub_idx = idx
            break
    if sub_idx == -1 or sub_idx + 1 >= len(cmd):
        return cmd
    help_cmd = [*cmd[: sub_idx + 2], "--help-model"]
    try:
        proc = subprocess.run(help_cmd, capture_output=True, text=True, timeout=30)
        help_text = (proc.stdout or "") + "\\n" + (proc.stderr or "")
    except Exception:
        return cmd
    if proc.returncode != 0 or "--help" not in help_text:
        return cmd
    supported = set(re.findall(r"--[a-z0-9][a-z0-9-]*", help_text))
    optional_value_flags = {
        "--name",
        "--preset",
        "--conf",
        "--iou",
        "--imgsz",
        "--batch",
        "--save-video",
        "--init-weights",
        "--score-threshold",
        "--input-size",
        "--backbone",
        "--variant",
        "--mode",
        "--distill-cwd-weight",
        "--pose-rescore-alpha",
        "--lr0",
        "--patience",
        "--freeze",
        "--optimizer",
        "--cache",
        "--override",
    }
    optional_bool_flags = {
        "--resume",
        "--save-csv",
        "--plots",
        "--temporal-smooth",
        "--appearance-reid",
        "--no-onnx",
        "--pretrained",
        "--cos-lr",
    }
    filtered = list(cmd[: sub_idx + 2])
    i = sub_idx + 2
    while i < len(cmd):
        tok = cmd[i]
        flag_name, has_eq, _inline_val = tok.partition("=")
        if flag_name in optional_value_flags and flag_name not in supported:
            log_fn(
                f"[WARN] Installed remote annolid does not support {flag_name}; skipping "
                "(pass --annolid-spec git+https://github.com/healthonrails/annolid.git for latest CLI flags)."
            )
            if has_eq:
                i += 1
            else:
                next_is_flag = (
                    i + 1 < len(cmd)
                    and (
                        cmd[i + 1].startswith("--")
                        or bool(re.match(r"^-[A-Za-z]", cmd[i + 1]))
                    )
                )
                i += 2 if i + 1 < len(cmd) and not next_is_flag else 1
            continue
        if flag_name in optional_bool_flags and flag_name not in supported:
            log_fn(
                f"[WARN] Installed remote annolid does not support {flag_name}; skipping "
                "(pass --annolid-spec git+https://github.com/healthonrails/annolid.git for latest CLI flags)."
            )
            i += 1
            continue
        filtered.append(tok)
        i += 1
    return filtered
"""

SNIPPET_ENSURE_YOLO_LABELME_QT = """\
def ensure_yolo_labelme_qt_bindings(model_name: str, install_fn, log_fn=None) -> None:
    if model_name != "yolo_labelme":
        return
    qt_probe = subprocess.run(
        [sys.executable, "-c", "import annolid.segmentation.yolos"],
        capture_output=True,
        text=True,
    )
    if qt_probe.returncode != 0 and "QtBindingsNotFoundError" in (
        (qt_probe.stderr or "") + (qt_probe.stdout or "")
    ):
        if log_fn is not None:
            log_fn(
                "Installed Annolid build requires Qt bindings for yolo_labelme; "
                "installing PySide6-Essentials..."
            )
        install_fn("PySide6-Essentials>=6.7.0")
"""

SNIPPET_PACKAGE_OUTPUT_DIR = """\
def package_output_dir(output_dir: Path, output_archive: Path) -> list[str]:
    import os as _os

    artifacts: list[str] = []
    output_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = output_archive.with_name(f".{output_archive.name}.tmp")
    try:
        with zipfile.ZipFile(tmp_archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(output_dir.rglob("*")):
                if path.is_symlink() and not path.exists():
                    continue
                if not path.is_file():
                    continue
                if path.name.endswith(".tmp"):
                    continue
                rel = path.relative_to(output_dir).as_posix()
                zf.write(path, rel)
                artifacts.append(rel)
        _os.replace(str(tmp_archive), str(output_archive))
    except Exception:
        try:
            if tmp_archive.exists():
                tmp_archive.unlink()
        except OSError:
            pass
        raise
    return artifacts
"""

SNIPPET_ATOMIC_COPY_TO_DRIVE = """\
def atomic_copy_to_drive(src: Path, dst: Path) -> None:
    import os as _os

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp")
    try:
        shutil.copy2(src, tmp_dst)
        _os.replace(str(tmp_dst), str(dst))
    except Exception:
        try:
            if tmp_dst.exists():
                tmp_dst.unlink()
        except OSError:
            pass
        raise
"""

__all__ = [
    "SNIPPET_ATOMIC_COPY_TO_DRIVE",
    "SNIPPET_ENSURE_YOLO_LABELME_QT",
    "SNIPPET_FILTER_SUPPORTED_CLI_FLAGS",
    "SNIPPET_NORMALIZE_YOLO_YAML",
    "SNIPPET_PACKAGE_OUTPUT_DIR",
    "SNIPPET_SAFE_EXTRACT_ZIP",
]
