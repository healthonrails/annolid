"""Atomic file-writing utilities to protect user annotations and configs."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Tuple, Union


def _json_scalar_default(value: Any) -> Any:
    """Convert NumPy scalar values to native Python primitives for JSON."""
    if type(value).__module__.split(".", 1)[0] == "numpy":
        import numpy as np

        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@contextmanager
def atomic_write_file(
    path: Union[str, Path],
    *,
    mode: str = "w",
    encoding: Optional[str] = "utf-8",
    newline: Optional[str] = None,
    file_mode: Optional[int] = None,
) -> Iterator[Any]:
    """Yield a sibling temporary file handle and atomically replace ``path`` on clean exit."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    existing_mode: Optional[int] = None
    if file_mode is None:
        try:
            if target.exists():
                existing_mode = target.stat().st_mode & 0o777
        except OSError:
            existing_mode = None

    tmp_kwargs: dict[str, Any] = {
        "mode": mode,
        "dir": str(target.parent),
        "prefix": f".{target.name}.",
        "suffix": ".tmp",
        "delete": False,
    }
    if "b" not in mode:
        tmp_kwargs["encoding"] = encoding
        if newline is not None:
            tmp_kwargs["newline"] = newline

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(**tmp_kwargs) as fh:
            tmp_path = Path(fh.name)
            yield fh
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                # Some virtual or network filesystems do not support fsync.
                pass

        target_mode = file_mode if file_mode is not None else existing_mode
        if target_mode is not None:
            try:
                os.chmod(tmp_path, target_mode)
            except OSError:
                pass

        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def atomic_write_text(
    path: Union[str, Path],
    text: str,
    *,
    encoding: str = "utf-8",
    mode: Optional[int] = None,
) -> None:
    """Atomically write text to ``path`` via a synced sibling temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    existing_mode: Optional[int] = None
    if mode is None:
        try:
            if target.exists():
                existing_mode = target.stat().st_mode & 0o777
        except OSError:
            existing_mode = None

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                # Some virtual or network filesystems do not support fsync.
                pass

        target_mode = mode if mode is not None else existing_mode
        if target_mode is not None:
            try:
                os.chmod(tmp_path, target_mode)
            except OSError:
                pass

        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def atomic_write_bytes(
    path: Union[str, Path],
    data: Union[bytes, bytearray, memoryview],
    *,
    mode: Optional[int] = None,
) -> None:
    """Atomically write binary bytes to ``path`` via a synced sibling temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    existing_mode: Optional[int] = None
    if mode is None:
        try:
            if target.exists():
                existing_mode = target.stat().st_mode & 0o777
        except OSError:
            existing_mode = None

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                # Some virtual or network filesystems do not support fsync.
                pass

        target_mode = mode if mode is not None else existing_mode
        if target_mode is not None:
            try:
                os.chmod(tmp_path, target_mode)
            except OSError:
                pass

        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def atomic_write_json(
    path: Union[str, Path],
    payload: Any,
    *,
    indent: Optional[int] = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    separators: Optional[Tuple[str, str]] = None,
    default: Optional[Callable[[Any], Any]] = None,
    allow_nan: bool = True,
    encoding: str = "utf-8",
    mode: Optional[int] = None,
    trailing_newline: bool = False,
) -> None:
    """Serialize ``payload`` to JSON first, then atomically replace ``path``."""
    serialized = json.dumps(
        payload,
        indent=indent,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
        separators=separators,
        allow_nan=allow_nan,
        default=_json_scalar_default if default is None else default,
    )
    if trailing_newline:
        serialized += "\n"
    atomic_write_text(path, serialized, encoding=encoding, mode=mode)


def atomic_write_private_text(
    path: Union[str, Path],
    text: str,
    *,
    encoding: str = "utf-8",
    file_mode: int = 0o600,
    dir_mode: int = 0o700,
) -> None:
    """Atomically write private text with restrictive directory/file permissions."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, dir_mode)
    except OSError:
        pass
    atomic_write_text(target, text, encoding=encoding, mode=file_mode)
    try:
        os.chmod(target, file_mode)
    except OSError:
        pass


def atomic_write_private_json(
    path: Union[str, Path],
    payload: Any,
    *,
    indent: Optional[int] = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    separators: Optional[Tuple[str, str]] = None,
    default: Optional[Callable[[Any], Any]] = None,
    allow_nan: bool = True,
    encoding: str = "utf-8",
    trailing_newline: bool = False,
    file_mode: int = 0o600,
    dir_mode: int = 0o700,
) -> None:
    """Serialize ``payload`` to JSON and atomically write with private permissions."""
    serialized = json.dumps(
        payload,
        indent=indent,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
        separators=separators,
        allow_nan=allow_nan,
        default=_json_scalar_default if default is None else default,
    )
    if trailing_newline:
        serialized += "\n"
    atomic_write_private_text(
        path,
        serialized,
        encoding=encoding,
        file_mode=file_mode,
        dir_mode=dir_mode,
    )


def atomic_write_dataframe_csv(
    path: Union[str, Path],
    dataframe: Any,
    *,
    index: bool = False,
    encoding: str = "utf-8",
    mode: Optional[int] = None,
    **to_csv_kwargs: Any,
) -> None:
    """Atomically write a pandas-like DataFrame to CSV via a sibling temp file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    existing_mode: Optional[int] = None
    if mode is None:
        try:
            if target.exists():
                existing_mode = target.stat().st_mode & 0o777
        except OSError:
            existing_mode = None

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            newline="",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            dataframe.to_csv(fh, index=index, **to_csv_kwargs)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass

        target_mode = mode if mode is not None else existing_mode
        if target_mode is not None:
            try:
                os.chmod(tmp_path, target_mode)
            except OSError:
                pass

        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def atomic_save_pil_image(
    image: Any, dest: Union[str, Path], **save_kwargs: Any
) -> Path:
    """Atomically save a Pillow image to ``dest`` via a sibling temp file."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".png"
    tmp_path = target.with_name(
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp{suffix}"
    )
    try:
        image.save(tmp_path, **save_kwargs)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _atomic_copy2(src_path: Path, dst_path: Path) -> None:
    """Copy ``src_path`` to ``dst_path`` atomically via a synced sibling temp file."""
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dst_path.parent),
            prefix=f".{dst_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as dst_fh:
            tmp_path = Path(dst_fh.name)
            with src_path.open("rb") as src_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            dst_fh.flush()
            try:
                os.fsync(dst_fh.fileno())
            except OSError:
                pass
        try:
            shutil.copystat(src_path, tmp_path)
        except OSError:
            pass
        os.replace(tmp_path, dst_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def install_file(
    src: Union[str, Path],
    dst: Union[str, Path],
    *,
    mode: str = "copy",
    overwrite: bool = True,
) -> None:
    """Install ``src`` at ``dst`` safely with samefile protection and atomic staging.

    Args:
        src: Existing source file path.
        dst: Destination file path (parent directories are created as needed).
        mode: One of ``"copy"``, ``"hardlink"``, or ``"symlink"``. Both
            ``"hardlink"`` and ``"symlink"`` fall back to an atomic copy when
            the underlying link operation fails with ``OSError``.
        overwrite: When ``False``, leave an existing destination untouched.
    """
    if mode not in {"copy", "symlink", "hardlink"}:
        raise ValueError(f"Unsupported install mode: {mode!r}")

    src_path = Path(src)
    dst_path = Path(dst)

    if dst_path.exists() or dst_path.is_symlink():
        try:
            if src_path.exists() and os.path.samefile(src_path, dst_path):
                return
        except OSError:
            pass
        if not overwrite:
            return

    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "copy":
        _atomic_copy2(src_path, dst_path)
        return

    tmp_link = dst_path.parent / (
        f".{dst_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        if mode == "hardlink":
            os.link(src_path, tmp_link)
        else:
            os.symlink(src_path.resolve(), tmp_link)
        os.replace(tmp_link, dst_path)
        return
    except OSError:
        try:
            tmp_link.unlink(missing_ok=True)
        except OSError:
            pass
        _atomic_copy2(src_path, dst_path)


__all__ = [
    "atomic_save_pil_image",
    "atomic_write_bytes",
    "atomic_write_dataframe_csv",
    "atomic_write_file",
    "atomic_write_json",
    "atomic_write_private_json",
    "atomic_write_private_text",
    "atomic_write_text",
    "install_file",
]
