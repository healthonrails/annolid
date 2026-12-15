#!/usr/bin/env python3
"""Fetch published open-source mouse connectome & in-vivo neural recording datasets.

Downloads verified public scientific datasets into
``output/open_datasets/mouse_neuroscience/`` with pinned SHA-256 verification:
1. Steinmetz et al. (2019) Nature — 39 Neuropixels sessions across CCFv3 mouse
   brain regions (~34k neurons) during visually-guided decision-making.
2. Stringer et al. (2019) Science — ~12k-neuron spontaneous mouse recording paired
   with running speed, pupil area, and high-dimensional facial/whisking SVDs.
3. Allen Mouse Brain Mesoscale Connectome (Oh et al., 2014 Nature; DOI
   10.1038/nature13186; plus Allen Brain Atlas CCFv3 Structure Ontology API).
4. Allen Mouse Cortical-Thalamic Hierarchy (Harris et al., 2019 Nature; DOI
   10.1038/s41586-019-1716-z; AllenInstitute/MouseBrainHierarchy).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlparse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from annolid.utils.atomic_io import atomic_write_json  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "output" / "open_datasets" / "mouse_neuroscience"
USER_AGENT = "Annolid-NeuroTwin-Research/1.0 (https://github.com/healthonrails/annolid)"
MAX_SINGLE_FILE_BYTES = 1024 * 1024 * 1024  # 1 GB safety cap per file
MAX_JSON_BYTES = 20 * 1024 * 1024  # 20 MB cap for JSON API responses
MAX_GITHUB_BLOB_BYTES = 25 * 1024 * 1024

# Pinned SHA-256 digests for all primary scientific binaries/tables.
# Verified BEFORE any np.load(..., allow_pickle=True) or spreadsheet parsing.
EXPECTED_SHA256: Dict[str, str] = {
    "steinmetz2019/steinmetz_part0.npz": "dd888b66b18cf23f01d22f2715d68adc99019276bba5d4a85605c9c4509b7779",
    "steinmetz2019/steinmetz_part1.npz": "2bb8c0ef44beec8d50f6dab068c3b1fb54f4f7f814c54926c04f77d411a96a8f",
    "steinmetz2019/steinmetz_part2.npz": "2da149af3bc70d223c03c3ca4b25d4425472a3031bc42e98bbccbdc8b0c4d1bd",
    "stringer2019/stringer_spontaneous.npy": "b92f153a965a6a25153c125ac88245f887f310b50285dc5af11f0b544ac3ba32",
    "allen_connectome/oh2014_nature13186_moesm71.xlsx": "eab971421b9597424d65547e3361e5b9d64c32bc15d21d51b94e5067482c5664",
    "allen_connectome/ccf_structures.json": "88b5c69d1e45054abe935c12da460ba5edcc24b8a501a3e21bf52e719321c9dd",
    "allen_hierarchy/hierarchy_summary_CreConf.xlsx": "4a86202ca1847a631ec4308ffa9a4d0ba8e4e93548f2bf8eba162366b711f076",
}


def _validate_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported or incomplete URL: {url!r}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_sha256(path: Path, rel_key: str) -> str:
    """Verify ``path`` against ``EXPECTED_SHA256[rel_key]`` before loading."""
    expected = EXPECTED_SHA256.get(rel_key)
    if expected is None:
        raise KeyError(f"No pinned SHA-256 registered for {rel_key!r}")
    if not path.exists():
        raise FileNotFoundError(f"Missing verified dataset file: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {rel_key} ({path}): "
            f"expected {expected}, got {actual}"
        )
    return actual


def _safe_dest(base_dir: Path, rel_path: str) -> Path:
    parts = [p for p in Path(rel_path).parts if p not in ("", ".")]
    if not parts or any(p == ".." or p.startswith("/") for p in parts):
        raise ValueError(f"Unsafe relative path from remote manifest: {rel_path!r}")
    dest = (base_dir / Path(*parts)).resolve()
    base_res = base_dir.resolve()
    if not dest.is_relative_to(base_res):
        raise ValueError(f"Path traversal blocked: {rel_path!r}")
    return dest


def download_file(
    url: str,
    dest: Path,
    *,
    timeout: int = 120,
    max_bytes: int = MAX_SINGLE_FILE_BYTES,
    expected_sha256: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Atomically download ``url`` to ``dest``, enforcing size & SHA-256 checks."""
    _validate_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        digest = sha256_file(dest)
        if expected_sha256 is not None and digest != expected_sha256:
            raise RuntimeError(
                f"Cached file SHA-256 mismatch for {dest}: "
                f"expected {expected_sha256}, got {digest}"
            )
        return {
            "path": str(dest),
            "url": url,
            "bytes": int(dest.stat().st_size),
            "sha256": digest,
            "status": "cached",
        }

    t0 = time.monotonic()
    opener = urllib.request.build_opener(
        urllib.request.HTTPHandler, urllib.request.HTTPSHandler
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        _validate_url(final_url)
        tmp_path: Optional[Path] = None
        total = 0
        h = hashlib.sha256()
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(dest.parent),
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise RuntimeError(
                            f"Download {url} exceeded byte cap {max_bytes}"
                        )
                    fh.write(chunk)
                    h.update(chunk)
                if total == 0:
                    raise RuntimeError(f"Download {url} returned 0 bytes")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            digest = h.hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise RuntimeError(
                    f"SHA-256 verification failed for {url}: "
                    f"expected {expected_sha256}, got {digest}"
                )
            os.replace(tmp_path, dest)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return {
        "path": str(dest),
        "url": url,
        "bytes": int(total),
        "sha256": digest,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "status": "downloaded",
    }


def fetch_json(url: str, *, timeout: int = 60, max_bytes: int = MAX_JSON_BYTES) -> Any:
    _validate_url(url)
    opener = urllib.request.build_opener(
        urllib.request.HTTPHandler, urllib.request.HTTPSHandler
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener.open(req, timeout=timeout) as resp:
        _validate_url(resp.geturl())
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise RuntimeError(f"JSON response from {url} exceeded {max_bytes} bytes")
        if not raw:
            raise RuntimeError(f"Empty JSON response from {url}")
    return json.loads(raw.decode("utf-8"))


def fetch_all(out_dir: Path, *, force: bool = False) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {
        "schema": "annolid-mouse-neuroscience-manifest-v1",
        "datasets": {},
        "errors": [],
    }

    # 1. Steinmetz et al. (2019) Nature — 39 Neuropixels mouse sessions
    steinmetz_urls = {
        "steinmetz_part0.npz": "https://osf.io/agvxh/download",
        "steinmetz_part1.npz": "https://osf.io/uv3mw/download",
        "steinmetz_part2.npz": "https://osf.io/ehmw2/download",
    }
    steinmetz_records: List[Dict[str, Any]] = []
    for fname, url in steinmetz_urls.items():
        rel_key = f"steinmetz2019/{fname}"
        dest = out_dir / "steinmetz2019" / fname
        try:
            rec = download_file(
                url,
                dest,
                expected_sha256=EXPECTED_SHA256[rel_key],
                force=force,
            )
            steinmetz_records.append(rec)
            print(f"[OK] {rel_key}: {rec['bytes'] / 1e6:.2f} MB ({rec['status']})")
        except Exception as exc:
            msg = f"{rel_key}: {exc}"
            manifest["errors"].append(msg)
            print(f"[ERR] {msg}")
    manifest["datasets"]["steinmetz2019"] = {
        "citation": "Steinmetz et al. (2019) Nature 576, 266-273",
        "doi": "10.1038/s41586-019-1787-x",
        "files": steinmetz_records,
    }

    # 2. Stringer et al. (2019) Science — Spontaneous mouse activity + behavior
    stringer_records: List[Dict[str, Any]] = []
    rel_key = "stringer2019/stringer_spontaneous.npy"
    try:
        rec = download_file(
            "https://osf.io/dpqaj/download",
            out_dir / "stringer2019" / "stringer_spontaneous.npy",
            expected_sha256=EXPECTED_SHA256[rel_key],
            force=force,
        )
        stringer_records.append(rec)
        print(f"[OK] {rel_key}: {rec['bytes'] / 1e6:.2f} MB ({rec['status']})")
    except Exception as exc:
        msg = f"{rel_key}: {exc}"
        manifest["errors"].append(msg)
        print(f"[ERR] {msg}")
    manifest["datasets"]["stringer2019"] = {
        "citation": "Stringer et al. (2019) Science 364, eaav7893",
        "doi": "10.1126/science.aav7893",
        "files": stringer_records,
    }

    # 3. Allen Mouse Mesoscale Connectome (Oh et al. 2014 Nature + CCFv3 ontology)
    allen_records: List[Dict[str, Any]] = []
    oh_key = "allen_connectome/oh2014_nature13186_moesm71.xlsx"
    oh_dest = out_dir / "allen_connectome" / "oh2014_nature13186_moesm71.xlsx"
    oh_ok = False
    for url in (
        "https://static-content.springer.com/esm/art%3A10.1038%2Fnature13186/MediaObjects/41586_2014_BFnature13186_MOESM71_ESM.xlsx",
        "https://pmc.ncbi.nlm.nih.gov/articles/instance/5102064/bin/NIHMS605375-supplement-4.xlsx",
    ):
        try:
            rec = download_file(
                url,
                oh_dest,
                expected_sha256=EXPECTED_SHA256[oh_key],
                force=force,
            )
            with oh_dest.open("rb") as fh:
                magic = fh.read(4)
            if magic == b"PK\x03\x04":
                allen_records.append(rec)
                oh_ok = True
                print(f"[OK] {oh_key}: {rec['bytes'] / 1e6:.2f} MB ({rec['status']})")
                break
            oh_dest.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[WARN] Oh2014 xlsx candidate {url}: {exc}")
    if not oh_ok:
        manifest["errors"].append("allen_connectome Oh2014 matrix download failed")

    # Allen CCFv3 structure ontology JSON
    ccf_key = "allen_connectome/ccf_structures.json"
    try:
        ccf_url = (
            "https://api.brain-map.org/api/v2/data/Structure/query.json"
            "?criteria=[graph_id$eq1]&num_rows=all"
        )
        rec = download_file(
            ccf_url,
            out_dir / "allen_connectome" / "ccf_structures.json",
            expected_sha256=EXPECTED_SHA256[ccf_key],
            force=force,
        )
        allen_records.append(rec)
        print(f"[OK] {ccf_key}: {rec['bytes'] / 1e3:.1f} KB ({rec['status']})")
    except Exception as exc:
        msg = f"{ccf_key}: {exc}"
        manifest["errors"].append(msg)
        print(f"[WARN] {msg}")

    manifest["datasets"]["allen_connectome"] = {
        "citation": "Oh et al. (2014) Nature 508, 207-214",
        "doi": "10.1038/nature13186",
        "files": allen_records,
    }

    # 4. Harris et al. (2019) Nature — Mouse Cortical-Thalamic Hierarchy
    hierarchy_records: List[Dict[str, Any]] = []
    hier_key = "allen_hierarchy/hierarchy_summary_CreConf.xlsx"
    try:
        rel_enc = quote("Results/hierarchy_summary_CreConf.xlsx", safe="/")
        hier_url = (
            "https://raw.githubusercontent.com/AllenInstitute/"
            f"MouseBrainHierarchy/master/{rel_enc}"
        )
        dest = _safe_dest(out_dir / "allen_hierarchy", "hierarchy_summary_CreConf.xlsx")
        rec = download_file(
            hier_url,
            dest,
            max_bytes=MAX_GITHUB_BLOB_BYTES,
            expected_sha256=EXPECTED_SHA256[hier_key],
            force=force,
        )
        hierarchy_records.append(rec)
        print(f"[OK] {hier_key}: {rec['bytes'] / 1e3:.1f} KB ({rec['status']})")
    except Exception as exc:
        msg = f"{hier_key}: {exc}"
        manifest["errors"].append(msg)
        print(f"[WARN] {msg}")

    manifest["datasets"]["allen_hierarchy"] = {
        "citation": "Harris et al. (2019) Nature 575, 195-202",
        "doi": "10.1038/s41586-019-1716-z",
        "files": hierarchy_records,
    }

    manifest_path = out_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(f"\nSaved manifest to {manifest_path} (errors={len(manifest['errors'])})")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Target output directory for open mouse neuroscience datasets.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if cached."
    )
    args = parser.parse_args()
    manifest = fetch_all(args.out_dir, force=args.force)
    if manifest["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
