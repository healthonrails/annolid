"""Security, caching, background prefetch, and CLI tests for Digital Twin asset packs."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import stat
import threading
import time
import zipfile

import pytest

from annolid.infrastructure import digital_twin_assets as infra_dt
from annolid.services import digital_twin_assets as svc_dt


def _make_zip_bytes(
    entries: dict[str, bytes],
    *,
    raw_infos: list[tuple[zipfile.ZipInfo, bytes]] | None = None,
    include_manifest_pack_id: str | None = None,
) -> tuple[bytes, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        manifest_files = []
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(filename=name)
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
            manifest_files.append(
                {
                    "path": name,
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        if include_manifest_pack_id:
            manifest_bytes = json.dumps(
                {
                    "schema_version": 1,
                    "pack_id": include_manifest_pack_id,
                    "version": "1.8.0",
                    "files": manifest_files,
                }
            ).encode("utf-8")
            minfo = zipfile.ZipInfo(filename="MANIFEST.json")
            minfo.external_attr = 0o644 << 16
            zf.writestr(minfo, manifest_bytes)
        for zinfo, data in raw_infos or ():
            zf.writestr(zinfo, data)
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


class _FakeHTTPResponse:
    def __init__(
        self,
        data: bytes,
        *,
        headers: dict[str, str] | None = None,
        delay_per_read: float = 0.0,
        chunk_cap: int | None = None,
    ) -> None:
        self._stream = io.BytesIO(data)
        self.headers = (
            dict(headers) if headers is not None else {"Content-Length": str(len(data))}
        )
        self._delay = float(delay_per_read)
        self._chunk_cap = chunk_cap

    def read(self, size: int = -1) -> bytes:
        if self._delay > 0:
            time.sleep(self._delay)
        if self._chunk_cap is not None and size > 0:
            size = min(size, self._chunk_cap)
        return self._stream.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stream.close()


def _runtime_pack_sample_files() -> dict[str, bytes]:
    spec = infra_dt.get_digital_twin_pack_spec("mouse_mujoco_runtime")
    return {
        name: f"content-for-{name}\n".encode("utf-8") for name in spec.required_files
    }


def _patch_pack_spec(
    monkeypatch: pytest.MonkeyPatch,
    pack_id: str,
    *,
    sha256: str,
    size_bytes: int,
    max_archive_bytes: int | None = None,
    max_uncompressed_bytes: int | None = None,
    max_files: int | None = None,
    url: str | None = None,
) -> infra_dt.DigitalTwinAssetPack:
    base = infra_dt.DIGITAL_TWIN_ASSET_CATALOG[pack_id]
    updated = infra_dt.DigitalTwinAssetPack(
        pack_id=base.pack_id,
        title=base.title,
        version=base.version,
        filename=base.filename,
        url=url or base.url,
        sha256=sha256,
        size_bytes=size_bytes,
        max_archive_bytes=(
            max_archive_bytes
            if max_archive_bytes is not None
            else base.max_archive_bytes
        ),
        max_uncompressed_bytes=(
            max_uncompressed_bytes
            if max_uncompressed_bytes is not None
            else base.max_uncompressed_bytes
        ),
        max_files=max_files if max_files is not None else base.max_files,
        allowed_extensions=base.allowed_extensions,
        required_files=base.required_files,
        description=base.description,
        species=base.species,
        bundled_fallback_kind=base.bundled_fallback_kind,
    )
    monkeypatch.setitem(infra_dt.DIGITAL_TWIN_ASSET_CATALOG, pack_id, updated)
    return updated


def test_download_verify_cache_tamper_detection_and_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ANNOLID_OFFLINE", raising=False)
    cache_dir = tmp_path / "dt_cache"

    raw_zip, digest = _make_zip_bytes(
        _runtime_pack_sample_files(),
        include_manifest_pack_id="mouse_mujoco_runtime",
    )
    _patch_pack_spec(
        monkeypatch, "mouse_mujoco_runtime", sha256=digest, size_bytes=len(raw_zip)
    )

    calls: list[str] = []
    progress_events: list[tuple[int, str]] = []

    def _fake_urlopen(req, timeout=30.0):
        _ = timeout
        calls.append(getattr(req, "full_url", str(req)))
        return _FakeHTTPResponse(raw_zip)

    installed = infra_dt.download_and_cache_pack(
        "mouse_mujoco_runtime",
        cache_dir=cache_dir,
        progress_callback=lambda pct, msg: progress_events.append((pct, msg)),
        urlopen_func=_fake_urlopen,
    )
    assert installed.is_dir()
    assert len(calls) == 1
    assert (installed / "mouse_body_skin.npz").is_file()
    assert (installed / infra_dt.PACK_RECEIPT_FILENAME).is_file()
    assert progress_events[-1][0] == 100

    # Second call reuses verified cache with zero network requests.
    installed_again = infra_dt.download_and_cache_pack(
        "mouse_mujoco_runtime",
        cache_dir=cache_dir,
        verify_existing=True,
        urlopen_func=_fake_urlopen,
    )
    assert installed_again == installed
    assert len(calls) == 1

    # Tampering with a cached file is caught by verify_cached_pack(verify_file_hashes=True).
    skin_file = installed / "mouse_body_skin.npz"
    skin_file.write_bytes(b"corrupted-by-user-or-bitrot")
    report = infra_dt.verify_cached_pack(
        "mouse_mujoco_runtime", cache_dir=cache_dir, verify_file_hashes=True
    )
    assert report["cached"] is True
    assert report["verified"] is False
    assert "mouse_body_skin.npz" in report["corrupted_files"]

    # Clearing removes the cached pack cleanly.
    removed = infra_dt.clear_cached_pack("mouse_mujoco_runtime", cache_dir=cache_dir)
    assert removed == [installed]
    assert not installed.exists()


def test_security_rejects_bad_urls_sha256_mismatch_and_malicious_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ANNOLID_OFFLINE", raising=False)
    cache_dir = tmp_path / "sec_cache"

    raw_zip, digest = _make_zip_bytes(
        _runtime_pack_sample_files(),
        include_manifest_pack_id="mouse_mujoco_runtime",
    )
    _patch_pack_spec(
        monkeypatch, "mouse_mujoco_runtime", sha256=digest, size_bytes=len(raw_zip)
    )

    def _ok_urlopen(req, timeout=30.0):
        _ = req, timeout
        return _FakeHTTPResponse(raw_zip)

    # 1. Plaintext HTTP rejected.
    with pytest.raises(ValueError, match="Unsupported URL scheme"):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            url_override="http://github.com/healthonrails/annolid/releases/download/v1.8.0/x.zip",
            urlopen_func=_ok_urlopen,
        )

    # 2. Untrusted external host rejected.
    with pytest.raises(ValueError, match="Untrusted host"):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            url_override="https://evil.example.com/payload.zip",
            urlopen_func=_ok_urlopen,
        )

    # 3. Private/loopback IP rejected even with allow_custom_host=True.
    with pytest.raises(ValueError, match="Blocked"):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            url_override="https://127.0.0.1/payload.zip",
            allow_custom_host=True,
            urlopen_func=_ok_urlopen,
        )

    # 4. SHA-256 mismatch rejected BEFORE extraction; no partial files remain.
    with pytest.raises(infra_dt.DigitalTwinIntegrityError, match="SHA-256"):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            expected_sha256_override="0" * 64,
            urlopen_func=_ok_urlopen,
        )
    assert (
        infra_dt.get_cached_pack_dir("mouse_mujoco_runtime", cache_dir=cache_dir)
        is None
    )
    assert not list(cache_dir.rglob("*.part"))

    # 5. Zip-slip traversal rejected even if attacker matches SHA-256.
    evil_entries = dict(_runtime_pack_sample_files())
    evil_entries["../escaped.png"] = b"pwn"
    slip_zip, slip_sha = _make_zip_bytes(evil_entries)
    _patch_pack_spec(
        monkeypatch, "mouse_mujoco_runtime", sha256=slip_sha, size_bytes=len(slip_zip)
    )
    with pytest.raises(infra_dt.DigitalTwinIntegrityError, match="traversal"):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            urlopen_func=lambda req, timeout=30.0: _FakeHTTPResponse(slip_zip),
        )
    assert not (cache_dir / "escaped.png").exists()

    # 6. Disallowed executable/script extension rejected.
    script_entries = dict(_runtime_pack_sample_files())
    script_entries["dropper.py"] = b"print('bad')"
    script_zip, script_sha = _make_zip_bytes(script_entries)
    _patch_pack_spec(
        monkeypatch,
        "mouse_mujoco_runtime",
        sha256=script_sha,
        size_bytes=len(script_zip),
    )
    with pytest.raises(
        infra_dt.DigitalTwinIntegrityError, match="disallowed extension"
    ):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            urlopen_func=lambda req, timeout=30.0: _FakeHTTPResponse(script_zip),
        )

    # 7. Symlink entry rejected.
    sym_info = zipfile.ZipInfo(filename="link.png")
    sym_info.external_attr = (stat.S_IFLNK | 0o777) << 16
    sym_zip, sym_sha = _make_zip_bytes(
        _runtime_pack_sample_files(), raw_infos=[(sym_info, b"/etc/passwd")]
    )
    _patch_pack_spec(
        monkeypatch, "mouse_mujoco_runtime", sha256=sym_sha, size_bytes=len(sym_zip)
    )
    with pytest.raises(infra_dt.DigitalTwinIntegrityError, match="symlink"):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            urlopen_func=lambda req, timeout=30.0: _FakeHTTPResponse(sym_zip),
        )

    # 8. Zip-bomb uncompressed byte cap enforced.
    bomb_entries = dict(_runtime_pack_sample_files())
    bomb_entries["mouse_body_skin.npz"] = b"A" * 4096
    bomb_zip, bomb_sha = _make_zip_bytes(bomb_entries)
    _patch_pack_spec(
        monkeypatch,
        "mouse_mujoco_runtime",
        sha256=bomb_sha,
        size_bytes=len(bomb_zip),
        max_uncompressed_bytes=1024,
    )
    with pytest.raises(infra_dt.DigitalTwinIntegrityError, match="uncompressed size"):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            urlopen_func=lambda req, timeout=30.0: _FakeHTTPResponse(bomb_zip),
        )


def test_offline_mode_cancellation_and_background_prefetch_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cache_dir = tmp_path / "bg_cache"

    raw_zip, digest = _make_zip_bytes(
        _runtime_pack_sample_files(),
        include_manifest_pack_id="mouse_mujoco_runtime",
    )
    _patch_pack_spec(
        monkeypatch, "mouse_mujoco_runtime", sha256=digest, size_bytes=len(raw_zip)
    )

    # Offline mode blocks network download cleanly.
    monkeypatch.setenv("ANNOLID_OFFLINE", "1")
    with pytest.raises(infra_dt.DigitalTwinOfflineError):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            urlopen_func=lambda *_a, **_kw: pytest.fail("Should not call urlopen"),
        )
    monkeypatch.delenv("ANNOLID_OFFLINE", raising=False)

    # Cooperative cancellation cleans up partial files.
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(InterruptedError):
        infra_dt.download_and_cache_pack(
            "mouse_mujoco_runtime",
            cache_dir=cache_dir,
            cancel_event=cancel_ev,
            urlopen_func=lambda req, timeout=30.0: _FakeHTTPResponse(raw_zip),
        )
    assert not list(cache_dir.rglob("*.part"))

    # Deduplicated background prefetch executes a single download for concurrent callers.
    monkeypatch.setattr(svc_dt, "default_bundled_mouse_mujoco_asset_dir", lambda: None)
    urlopen_count = 0
    count_lock = threading.Lock()
    completed_paths: list[Path] = []

    def _slow_urlopen(req, timeout=30.0):
        nonlocal urlopen_count
        _ = req, timeout
        with count_lock:
            urlopen_count += 1
        return _FakeHTTPResponse(raw_zip, delay_per_read=0.02, chunk_cap=128)

    f1 = svc_dt.prefetch_digital_twin_pack_async(
        "mouse_mujoco_runtime",
        cache_dir=cache_dir,
        on_complete=completed_paths.append,
        urlopen_func=_slow_urlopen,
    )
    f2 = svc_dt.prefetch_digital_twin_pack_async(
        "mouse_mujoco_runtime",
        cache_dir=cache_dir,
        urlopen_func=_slow_urlopen,
    )
    assert f1 is f2
    result_path = f1.result(timeout=10.0)
    assert result_path.is_dir()
    assert urlopen_count == 1
    assert result_path == f2.result(timeout=5.0)
    # Wait briefly for done callback delivery
    deadline = time.monotonic() + 2.0
    while not completed_paths and time.monotonic() < deadline:
        time.sleep(0.01)
    assert completed_paths == [result_path]


def test_digital_twins_cli_list_download_verify_path_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ANNOLID_OFFLINE", raising=False)
    cache_dir = tmp_path / "cli_cache"

    raw_zip, digest = _make_zip_bytes(
        _runtime_pack_sample_files(),
        include_manifest_pack_id="mouse_mujoco_runtime",
    )
    _patch_pack_spec(
        monkeypatch, "mouse_mujoco_runtime", sha256=digest, size_bytes=len(raw_zip)
    )
    monkeypatch.setattr(
        infra_dt,
        "safe_urlopen",
        lambda *a, **kw: _FakeHTTPResponse(raw_zip),
    )

    from annolid.engine import cli as engine_cli

    rc = engine_cli.main(
        ["digital-twins", "list", "--cache-dir", str(cache_dir), "--json"]
    )
    assert rc == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["cache_dir"] == str(cache_dir)
    assert {p["pack_id"] for p in listed["packs"]} == {
        "mouse_mujoco_runtime",
        "mouse_blender_studio",
    }

    rc = engine_cli.main(
        [
            "digital-twins",
            "download",
            "mouse_mujoco_runtime",
            "--cache-dir",
            str(cache_dir),
            "--json",
        ]
    )
    assert rc == 0
    dl = json.loads(capsys.readouterr().out)
    assert dl[0]["status"] == "cached"
    cached_path = Path(dl[0]["path"])
    assert (cached_path / "mouse_body_skin.npz").is_file()

    rc = engine_cli.main(
        [
            "digital-twins",
            "verify",
            "mouse_mujoco_runtime",
            "--cache-dir",
            str(cache_dir),
            "--json",
        ]
    )
    assert rc == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified[0]["verified"] is True

    rc = engine_cli.main(
        ["digital-twins", "path", "mouse_mujoco_runtime", "--cache-dir", str(cache_dir)]
    )
    assert rc == 0
    assert Path(capsys.readouterr().out.strip()) == cached_path

    rc = engine_cli.main(
        [
            "digital-twins",
            "clear",
            "mouse_mujoco_runtime",
            "--cache-dir",
            str(cache_dir),
            "--json",
        ]
    )
    assert rc == 0
    cleared = json.loads(capsys.readouterr().out)
    assert cleared["removed"] == [str(cached_path)]
    assert not cached_path.exists()
