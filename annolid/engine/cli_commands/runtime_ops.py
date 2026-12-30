"""Runtime, model catalog, citations, and delegated operator CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from annolid.engine.cli_commands._common import (
    resolve_cli_callable as _resolve_cli_callable,
)

__all__ = [
    "_cmd_annotations_compact",
    "_cmd_annotations_diff",
    "_cmd_citations_format",
    "_cmd_citations_list",
    "_cmd_citations_remove",
    "_cmd_citations_upsert",
    "_cmd_digital_twins",
    "_cmd_dinov3_models",
    "_cmd_doctor",
    "_cmd_list_models",
    "_cmd_runtime_cli",
    "_parse_citation_fields",
    "dispatch_runtime_operator_command",
]


def _cmd_list_models(_: argparse.Namespace) -> int:
    from annolid.engine.registry import (
        get_load_failures,
        list_models,
        load_builtin_models,
    )

    failures = load_builtin_models()
    if failures:
        details = get_load_failures()
        for name in failures:
            print(
                f"[annolid-run] Failed to import {name}: {details.get(name, '')}",
                file=sys.stderr,
            )
    rows = [
        {
            "name": m.name,
            "train": m.supports_train,
            "predict": m.supports_predict,
            "capabilities": list(m.required_capabilities),
            "description": m.description,
        }
        for m in list_models(load_builtins=False)
    ]
    print(json.dumps(rows, indent=2))
    return 0


def _cmd_digital_twins(args: argparse.Namespace) -> int:
    from annolid.infrastructure.digital_twin_assets import (
        DIGITAL_TWIN_ASSET_CATALOG,
        DigitalTwinAssetError,
    )
    from annolid.services.digital_twin_assets import (
        clear_digital_twin_cache,
        ensure_digital_twin_pack,
        get_digital_twin_cache_dir,
        list_digital_twin_packs,
        resolve_digital_twin_pack,
        verify_digital_twin_packs,
    )

    action = str(getattr(args, "dt_action", "list") or "list").strip().lower()
    cache_dir = getattr(args, "cache_dir", None)
    as_json = bool(getattr(args, "json", False))

    try:
        if action == "list":
            verify = bool(getattr(args, "verify", False))
            packs = list_digital_twin_packs(cache_dir=cache_dir, verify_files=verify)
            payload = {
                "cache_dir": str(get_digital_twin_cache_dir(cache_dir)),
                "packs": [p.to_dict() for p in packs],
            }
            if as_json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"Digital Twin Cache: {payload['cache_dir']}")
                for p in packs:
                    loc = str(p.local_path) if p.local_path else "-"
                    print(
                        f"  {p.pack_id:<22} [{p.source:<14}] "
                        f"{p.size_mb:>6.2f} MB  sha256:{p.sha256[:12]}  {loc}"
                    )
            return 0

        if action == "download":
            pack_ids: list[str] = []
            if bool(getattr(args, "all", False)):
                pack_ids = list(DIGITAL_TWIN_ASSET_CATALOG)
            else:
                raw_id = getattr(args, "pack_id", None)
                if not raw_id:
                    print(
                        "Error: provide a pack_id or pass --all.",
                        file=sys.stderr,
                    )
                    return 2
                pack_ids = [str(raw_id)]

            force = bool(getattr(args, "force", False))
            results: list[dict[str, Any]] = []
            for pid in pack_ids:
                last_pct = [-1]

                def _progress(
                    pct: int, msg: str, *, _last: list[int] = last_pct
                ) -> None:
                    if as_json:
                        return
                    if pct != _last[0] and (pct == 100 or pct % 10 == 0):
                        _last[0] = pct
                        print(f"[{pct:3d}%] {msg}", file=sys.stderr)

                installed = ensure_digital_twin_pack(
                    pid,
                    cache_dir=cache_dir,
                    prefer_bundled=False,
                    force_redownload=force,
                    verify_existing=bool(getattr(args, "verify", False)),
                    progress_callback=_progress,
                )
                results.append(
                    {
                        "pack_id": pid,
                        "status": "cached",
                        "path": str(installed),
                    }
                )
            if as_json:
                print(json.dumps(results, indent=2))
            else:
                for row in results:
                    print(f"{row['pack_id']}: {row['path']}")
            return 0

        if action == "verify":
            pack_id = getattr(args, "pack_id", None)
            reports = verify_digital_twin_packs(pack_id, cache_dir=cache_dir)
            all_ok = all(bool(r.get("verified")) for r in reports if r.get("cached"))
            if as_json:
                print(json.dumps(reports, indent=2))
            else:
                for r in reports:
                    state = (
                        "OK"
                        if r.get("verified")
                        else ("NOT_CACHED" if not r.get("cached") else "FAILED")
                    )
                    print(f"  {r['pack_id']:<22} [{state:<10}] {r.get('reason', '')}")
            return 0 if all_ok else 1

        if action == "path":
            pack_id = str(getattr(args, "pack_id", "") or "").strip()
            auto_dl = bool(getattr(args, "auto_download", False))
            resolved = resolve_digital_twin_pack(
                pack_id,
                cache_dir=cache_dir,
                auto_download=auto_dl,
                background=False,
            )
            if resolved is None:
                print(
                    f"Digital twin pack {pack_id!r} is not cached locally. "
                    f"Run `annolid-run digital-twins download {pack_id}` or pass --auto-download.",
                    file=sys.stderr,
                )
                return 1
            if as_json:
                print(json.dumps({"pack_id": pack_id, "path": str(resolved)}, indent=2))
            else:
                print(str(resolved))
            return 0

        if action == "clear":
            pack_id = (
                None
                if bool(getattr(args, "all", False))
                else getattr(args, "pack_id", None)
            )
            if pack_id is None and not bool(getattr(args, "all", False)):
                print(
                    "Error: provide a pack_id or pass --all.",
                    file=sys.stderr,
                )
                return 2
            removed = clear_digital_twin_cache(pack_id, cache_dir=cache_dir)
            payload = {"removed": [str(p) for p in removed]}
            if as_json:
                print(json.dumps(payload, indent=2))
            else:
                if not removed:
                    print("No cached digital twin packs removed.")
                else:
                    for p in removed:
                        print(f"Removed: {p}")
            return 0

        print(f"Unknown digital-twins action: {action!r}", file=sys.stderr)
        return 2
    except (DigitalTwinAssetError, ValueError, OSError, InterruptedError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _cmd_dinov3_models(args: argparse.Namespace) -> int:
    from annolid.features.dino_models import (
        DEFAULT_DINOV3_MODEL_ID,
        download_dino_model,
        iter_dino_feature_models,
        resolve_dino_model_id,
    )

    if bool(getattr(args, "list", False)):
        rows = [
            {
                "display_name": model.display_name,
                "model_id": model.model_id,
                "family": model.family,
                "gated": model.gated,
                "aliases": list(model.aliases),
                "note": model.note,
            }
            for model in iter_dino_feature_models(
                dinov3_only=bool(getattr(args, "dinov3_only", False))
            )
        ]
        print(json.dumps(rows, indent=2))
        return 0

    requested = list(getattr(args, "model", None) or [])
    if not requested:
        requested = [DEFAULT_DINOV3_MODEL_ID]

    results: list[dict[str, str]] = []
    exit_code = 0
    for raw_model in requested:
        model_id = resolve_dino_model_id(raw_model)
        try:
            snapshot_path = download_dino_model(
                model_id,
                cache_dir=getattr(args, "cache_dir", None),
                local_files_only=bool(getattr(args, "local_files_only", False)),
            )
        except Exception as exc:
            exit_code = 1
            results.append(
                {
                    "model_id": model_id,
                    "status": "error",
                    "error": str(exc),
                }
            )
            print(f"[annolid-run] {exc}", file=sys.stderr)
            continue
        results.append(
            {
                "model_id": model_id,
                "status": "available",
                "path": str(snapshot_path),
            }
        )
    print(json.dumps(results, indent=2))
    return exit_code


def _cmd_citations_list(args: argparse.Namespace) -> int:
    from annolid.utils.citations import entry_to_dict, load_bibtex, search_entries

    bib_file = Path(args.bib_file).expanduser().resolve()
    entries = load_bibtex(bib_file)
    query = str(args.query or "").strip()
    field = str(args.field).strip() if args.field else None
    limit = max(1, int(args.limit))
    rows = (
        search_entries(entries, query, field=field, limit=limit)
        if query
        else list(entries[:limit])
    )
    payload: dict[str, object] = {
        "bib_file": str(bib_file),
        "total_entries": len(entries),
        "returned": len(rows),
    }
    if bool(args.verbose):
        payload["entries"] = [entry_to_dict(entry) for entry in rows]
    else:
        payload["entries"] = [
            {
                "key": entry.key,
                "entry_type": entry.entry_type,
                "title": entry.fields.get("title"),
                "author": entry.fields.get("author"),
                "year": entry.fields.get("year"),
            }
            for entry in rows
        ]
    print(json.dumps(payload, indent=2))
    return 0


def _parse_citation_fields(args: argparse.Namespace) -> dict[str, str]:
    fields: dict[str, str] = {}
    for raw in list(args.field or []):
        token = str(raw or "").strip()
        if not token or "=" not in token:
            raise SystemExit(f"Invalid --field value {raw!r}; expected name=value.")
        name, value = token.split("=", 1)
        field_name = name.strip().lower()
        if not field_name:
            raise SystemExit(f"Invalid --field value {raw!r}; empty field name.")
        fields[field_name] = value.strip()

    for name in ("title", "author", "year", "journal", "booktitle", "doi", "url"):
        value = getattr(args, name, None)
        if value is not None and str(value).strip():
            fields[name] = str(value).strip()
    return fields


def _cmd_citations_upsert(args: argparse.Namespace) -> int:
    from annolid.utils.citations import BibEntry, load_bibtex, save_bibtex, upsert_entry

    bib_file = Path(args.bib_file).expanduser().resolve()
    key = str(args.key).strip()
    if not key:
        raise SystemExit("--key must be non-empty.")
    entry_type = str(args.entry_type or "").strip().lower()
    if not entry_type:
        raise SystemExit("--entry-type must be non-empty.")

    fields = _parse_citation_fields(args)
    if not fields:
        raise SystemExit(
            "At least one citation field is required. Use --field name=value "
            "or shortcuts like --title/--author/--year."
        )

    entries = load_bibtex(bib_file)
    updated, created = upsert_entry(
        entries, BibEntry(entry_type=entry_type, key=key, fields=fields)
    )
    save_bibtex(bib_file, updated, sort_keys=not bool(args.no_sort))

    print(
        json.dumps(
            {
                "bib_file": str(bib_file),
                "key": key,
                "created": bool(created),
                "total_entries": len(updated),
            },
            indent=2,
        )
    )
    return 0


def _cmd_citations_remove(args: argparse.Namespace) -> int:
    from annolid.utils.citations import load_bibtex, remove_entry, save_bibtex

    bib_file = Path(args.bib_file).expanduser().resolve()
    key = str(args.key).strip()
    if not key:
        raise SystemExit("--key must be non-empty.")
    entries = load_bibtex(bib_file)
    updated, removed = remove_entry(entries, key)
    if removed:
        save_bibtex(bib_file, updated, sort_keys=not bool(args.no_sort))
    print(
        json.dumps(
            {
                "bib_file": str(bib_file),
                "key": key,
                "removed": bool(removed),
                "total_entries": len(updated if removed else entries),
            },
            indent=2,
        )
    )
    return 0 if removed else 1


def _cmd_citations_format(args: argparse.Namespace) -> int:
    from annolid.utils.citations import load_bibtex, save_bibtex

    bib_file = Path(args.bib_file).expanduser().resolve()
    entries = load_bibtex(bib_file)
    save_bibtex(bib_file, entries, sort_keys=not bool(args.no_sort))
    print(
        json.dumps(
            {
                "bib_file": str(bib_file),
                "entries": len(entries),
                "sorted": not bool(args.no_sort),
            },
            indent=2,
        )
    )
    return 0


def _build_runtime_parser(
    install_profiles: dict[str, Any],
) -> tuple[argparse.ArgumentParser, argparse.ArgumentParser, argparse.ArgumentParser]:
    from annolid.engine.cli_commands.parser_builders import _AnnolidHelpFormatter

    parser = argparse.ArgumentParser(
        prog="annolid-run runtime",
        description=(
            "Inspect, install, and bundle optional Annolid runtime packages on demand or offline."
        ),
        formatter_class=_AnnolidHelpFormatter,
    )
    sub = parser.add_subparsers(dest="runtime_cmd")

    status_p = sub.add_parser(
        "status",
        help="Show accelerator info and installed/missing optional capabilities.",
    )
    status_p.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )

    profiles_p = sub.add_parser(
        "profiles",
        help="List named install profiles (minimal, gui, tracking, workstation, full).",
    )
    profiles_p.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )

    install_p = sub.add_parser(
        "install",
        help="Install one or more optional capabilities or a named profile.",
    )
    install_p.add_argument(
        "targets",
        nargs="*",
        help="Capability or profile names (e.g. tracking sam3 webengine pdf).",
    )
    install_p.add_argument(
        "--profile",
        choices=tuple(sorted(install_profiles)),
        default=None,
        help="Named install profile to install.",
    )
    install_p.add_argument(
        "--wheelhouse",
        default=None,
        metavar="DIR",
        help="Local offline wheelhouse folder containing .whl packages.",
    )
    install_p.add_argument(
        "--offline",
        action="store_true",
        default=None,
        help="Disable PyPI network access (--no-index) and install strictly from --wheelhouse.",
    )
    install_p.add_argument(
        "--user-runtime",
        action="store_true",
        default=False,
        help="Allow installing into isolated ~/.annolid/runtime when running from a frozen bundle.",
    )
    install_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved install commands without executing them.",
    )

    bundle_p = sub.add_parser(
        "bundle",
        help="Export a SHA256-verified offline wheelhouse bundle for air-gapped machines.",
    )
    bundle_p.add_argument(
        "targets",
        nargs="*",
        help="Capability or profile names to bundle (e.g. tracking sam3 workstation).",
    )
    bundle_p.add_argument(
        "--profile",
        choices=tuple(sorted(install_profiles)),
        default=None,
        help="Named install profile to bundle.",
    )
    bundle_p.add_argument(
        "--out",
        "-o",
        required=True,
        metavar="DIR",
        help="Output directory for downloaded .whl packages and wheelhouse-manifest.json.",
    )
    bundle_p.add_argument(
        "--python-version",
        default=None,
        metavar="X.Y",
        help="Optional target Python major.minor version (e.g. 3.12, 3.14).",
    )
    bundle_p.add_argument(
        "--platform",
        default=None,
        metavar="TAG",
        help="Optional PEP 425 platform tag (e.g. manylinux2014_x86_64, win_amd64, macosx_11_0_arm64).",
    )
    bundle_p.add_argument(
        "--json",
        action="store_true",
        help="Emit manifest JSON to stdout.",
    )

    verify_p = sub.add_parser(
        "verify-bundle",
        help="Verify .whl files and SHA256 checksums in an offline wheelhouse directory.",
    )
    verify_p.add_argument(
        "wheelhouse",
        metavar="DIR",
        help="Path to the offline wheelhouse directory to verify.",
    )
    verify_p.add_argument(
        "--json",
        action="store_true",
        help="Emit verification report as JSON.",
    )

    check_p = sub.add_parser(
        "check",
        help="Run runtime environment diagnostics (Python, dependencies, imports, CLI/GUI smoke).",
    )
    check_p.add_argument(
        "--no-gui",
        action="store_true",
        help="Skip Qt/GUI binding and import checks (for headless core-only installs).",
    )
    check_p.add_argument(
        "--expect-lean",
        action="store_true",
        help="Assert heavy optional ML/viewer packages are absent and lean entrypoints import cleanly.",
    )
    check_p.add_argument(
        "--strict-pip-check",
        action="store_true",
        help="Run `uv pip check` / `pip check` across the entire Python environment.",
    )
    check_p.add_argument(
        "--skip-cli-smoke",
        action="store_true",
        help="Skip spawning subprocess smoke checks for `annolid` and `annolid-run`.",
    )
    check_p.add_argument(
        "--gui-smoke",
        action="store_true",
        help="Boot the Annolid GUI headlessly under QT_QPA_PLATFORM=offscreen and verify clean exit.",
    )
    check_p.add_argument(
        "--require-ffmpeg",
        action="store_true",
        help="Fail instead of warning when no FFmpeg binary is detected.",
    )
    check_p.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )

    return parser, install_p, bundle_p


def _cmd_runtime_cli(argv: list[str]) -> int:
    from annolid.infrastructure.capabilities import (
        CAPABILITIES,
        INSTALL_PROFILES,
        _build_smart_install_plan,
        _find_matching_host_python,
        _find_uv_binary,
        _missing_dependencies,
        capability_status_dict,
        check_capability,
        detect_accelerator_summary,
        export_wheelhouse_bundle,
        install_capability_stream,
        install_profile_stream,
        list_capabilities,
        resolve_wheelhouse_dir,
        user_runtime_site_dir,
        verify_wheelhouse_bundle,
    )

    parser, install_p, bundle_p = _build_runtime_parser(INSTALL_PROFILES)

    effective_argv = argv if argv else ["status"]
    if effective_argv in (["-h"], ["--help"]):
        parser.print_help()
        return 0
    args = parser.parse_args(effective_argv)
    cmd = str(args.runtime_cmd or "status")

    def _parse_targets_and_profiles(
        raw_targets: list[str],
        explicit_profile: str | None,
    ) -> tuple[list[str], list[str]] | None:
        req_profiles: list[str] = []
        req_caps: list[str] = []
        if explicit_profile:
            req_profiles.append(str(explicit_profile).strip().lower())
        for raw_target in raw_targets:
            for token in str(raw_target).split(","):
                key = token.strip().lower()
                if not key:
                    continue
                if key in CAPABILITIES:
                    if key not in req_caps:
                        req_caps.append(key)
                elif key in INSTALL_PROFILES:
                    if key not in req_profiles:
                        req_profiles.append(key)
                else:
                    known_caps = ", ".join(list_capabilities())
                    known_profiles = ", ".join(sorted(INSTALL_PROFILES))
                    print(
                        f"[annolid-run] Unknown capability or profile {key!r}.\n"
                        f"  Capabilities: {known_caps}\n"
                        f"  Profiles:     {known_profiles}",
                        file=sys.stderr,
                    )
                    return None
        for pname in req_profiles:
            for cap in INSTALL_PROFILES[pname]["capabilities"]:  # type: ignore[index]
                cap_key = str(cap)
                if cap_key not in req_caps:
                    req_caps.append(cap_key)
        return req_profiles, req_caps

    if cmd == "status":
        env_info = detect_accelerator_summary()
        statuses = [check_capability(name) for name in list_capabilities()]
        if bool(args.json):
            payload = {
                "environment": env_info,
                "capabilities": [capability_status_dict(st) for st in statuses],
            }
            print(json.dumps(payload, indent=2))
            return 0
        header_line = (
            f"Environment: Python {env_info['python_version']} "
            f"({env_info['python_executable']}) | "
            f"accelerator={env_info['accelerator']} | "
            f"writable={env_info['writable']}"
        )
        if env_info.get("offline_mode"):
            header_line += " | offline=True"
        if env_info.get("wheelhouse_dir"):
            header_line += f" | wheelhouse={env_info['wheelhouse_dir']}"
        print(header_line)
        if env_info.get("frozen"):
            print(
                f"Frozen User Runtime: {env_info['user_runtime_dir']} "
                f"(backend={env_info['user_runtime_backend']})"
            )
        print("")
        print(f"{'CAPABILITY':<18} {'STATUS':<11} {'~MB':>5}  DESCRIPTION")
        print("-" * 80)
        for st in statuses:
            state_label = "installed" if st.available else "missing"
            print(
                f"{st.name:<18} {state_label:<11} {st.approx_download_mb:>5}  {st.description}"
            )
        return 0

    if cmd == "profiles":
        rows = []
        for pname, pmeta in INSTALL_PROFILES.items():
            caps = [str(c) for c in pmeta.get("capabilities", ())]  # type: ignore[union-attr]
            missing_caps = [c for c in caps if not check_capability(c).available]
            rows.append(
                {
                    "profile": pname,
                    "ready": len(missing_caps) == 0,
                    "capabilities": caps,
                    "missing_capabilities": missing_caps,
                    "extras": list(pmeta.get("extras", ())),  # type: ignore[arg-type]
                    "description": str(pmeta.get("description", "")),
                }
            )
        if bool(args.json):
            print(json.dumps(rows, indent=2))
            return 0
        print(f"{'PROFILE':<14} {'READY':<8} CAPABILITIES / DESCRIPTION")
        print("-" * 80)
        for row in rows:
            ready_label = "yes" if row["ready"] else "no"
            caps_str = (
                ", ".join(row["capabilities"])
                if row["capabilities"]
                else "(core GUI only)"
            )
            print(f"{row['profile']:<14} {ready_label:<8} {caps_str}")
            print(f"{'':<23} {row['description']}")
        return 0

    if cmd == "install":
        parsed = _parse_targets_and_profiles(list(args.targets or ()), args.profile)
        if parsed is None:
            return 2
        requested_profiles, requested_caps = parsed
        if not requested_caps and not requested_profiles:
            install_p.print_help()
            return 2

        if bool(args.dry_run):
            all_missing = []
            seen_pkgs: set[str] = set()
            for cap_key in requested_caps:
                for dep in _missing_dependencies(CAPABILITIES[cap_key]):
                    if dep.package_spec not in seen_pkgs:
                        seen_pkgs.add(dep.package_spec)
                        all_missing.append(dep)
            if not all_missing:
                print("All requested capabilities are already installed.")
                return 0
            try:
                use_user_rt = bool(getattr(sys, "frozen", False))
                target_site = user_runtime_site_dir() if use_user_rt else None
                if target_site is not None and not (
                    _find_uv_binary() or _find_matching_host_python()
                ):
                    wh_resolved = resolve_wheelhouse_dir(args.wheelhouse)
                    if wh_resolved is None:
                        raise RuntimeError(
                            "Frozen bundle requires --wheelhouse, 'uv', or matching host Python."
                        )
                    specs_str = " ".join(dep.package_spec for dep in all_missing)
                    print(
                        f"[wheelhouse] extract ({specs_str}) from {wh_resolved} -> {target_site}"
                    )
                    return 0
                _, steps = _build_smart_install_plan(
                    tuple(all_missing),
                    wheelhouse=args.wheelhouse,
                    offline=args.offline,
                    target_site_dir=target_site,
                )
            except RuntimeError as exc:
                print(f"[annolid-run] {exc}", file=sys.stderr)
                return 1
            for primary_cmd, _fallback in steps:
                print(" ".join(primary_cmd))
            return 0

        def _echo(line: str) -> None:
            sys.stdout.write(line if line.endswith("\n") else line + "\n")
            sys.stdout.flush()

        try:
            installed_specs: list[str] = []
            if requested_profiles and not args.targets and len(requested_profiles) == 1:
                specs = install_profile_stream(
                    requested_profiles[0],
                    wheelhouse=args.wheelhouse,
                    offline=args.offline,
                    allow_frozen_user_runtime=bool(args.user_runtime),
                    on_output=_echo,
                )
                installed_specs.extend(specs)
            else:
                for cap_key in requested_caps:
                    specs = install_capability_stream(
                        cap_key,
                        auto_install=True,
                        wheelhouse=args.wheelhouse,
                        offline=args.offline,
                        allow_frozen_user_runtime=bool(args.user_runtime),
                        on_output=_echo,
                    )
                    for spec in specs:
                        if spec not in installed_specs:
                            installed_specs.append(spec)
        except RuntimeError as exc:
            print(f"[annolid-run] {exc}", file=sys.stderr)
            return 1

        if not installed_specs:
            print("All requested runtime capabilities are already installed.")
        else:
            print(f"Installed {len(installed_specs)} package specification(s).")
        return 0

    if cmd == "bundle":
        parsed = _parse_targets_and_profiles(list(args.targets or ()), args.profile)
        if parsed is None:
            return 2
        requested_profiles, requested_caps = parsed
        if not requested_caps:
            bundle_p.print_help()
            return 2

        def _bundle_echo(line: str) -> None:
            out_stream = sys.stderr if bool(args.json) else sys.stdout
            out_stream.write(line if line.endswith("\n") else line + "\n")
            out_stream.flush()

        try:
            manifest = export_wheelhouse_bundle(
                args.out,
                capability_names=requested_caps,
                profile_names=requested_profiles,
                python_version=args.python_version,
                platform_tag=args.platform,
                on_output=_bundle_echo,
            )
        except (RuntimeError, ValueError, KeyError) as exc:
            print(f"[annolid-run] {exc}", file=sys.stderr)
            return 1

        if bool(args.json):
            print(json.dumps(manifest, indent=2))
        else:
            print(
                f"Exported offline bundle ({manifest['wheel_count']} wheels) to {args.out}"
            )
        return 0

    if cmd == "verify-bundle":
        try:
            report = verify_wheelhouse_bundle(args.wheelhouse)
        except RuntimeError as exc:
            if bool(args.json):
                print(json.dumps({"valid": False, "error": str(exc)}, indent=2))
            else:
                print(
                    f"[annolid-run] Bundle verification failed: {exc}", file=sys.stderr
                )
            return 1

        if bool(args.json):
            print(json.dumps(report, indent=2))
        else:
            manifest_note = (
                "manifest SHA256 verified"
                if report.get("manifest_present")
                else "wheel files present (no manifest)"
            )
            print(
                f"Verified wheelhouse: {report['wheelhouse_dir']} "
                f"({report['wheel_count']} wheels, {manifest_note})"
            )
        return 0

    if cmd == "check":
        from annolid.infrastructure.environment_check import (
            format_environment_report,
            run_runtime_environment_checks,
        )

        env_report = run_runtime_environment_checks(
            require_gui=not bool(args.no_gui),
            expect_lean=bool(args.expect_lean),
            strict_pip_check=bool(args.strict_pip_check),
            skip_cli_smoke=bool(args.skip_cli_smoke),
            gui_smoke=bool(args.gui_smoke),
            require_ffmpeg=bool(args.require_ffmpeg),
        )
        if bool(args.json):
            print(json.dumps(env_report.to_dict(), indent=2))
        else:
            print(format_environment_report(env_report))
        return 0 if env_report.ok else 1

    parser.print_help()
    return 2


def dispatch_runtime_operator_command(
    argv: list[str],
    *,
    cli_module: Any = None,
) -> Optional[int]:
    """Dispatch runtime, model-zoo, runs, colab, sim2real, memory, OCR, voice, and tutorial-video commands."""
    if not argv:
        return None

    head = argv[0]
    rest = argv[1:]

    if head == "runtime":
        handler = _resolve_cli_callable(
            cli_module, "_cmd_runtime_cli", _cmd_runtime_cli
        )
        return int(handler(rest))

    if head == "model-zoo":
        from annolid.services.model_zoo_cli import main as model_zoo_cli_main

        return int(model_zoo_cli_main(rest))

    if head == "runs":
        from annolid.services.training_monitor_cli import main as runs_cli_main

        return int(runs_cli_main(rest))

    if head == "colab":
        from annolid.colab.cli import main as colab_cli_main

        return int(colab_cli_main(rest))

    if head == "sim2real":
        from annolid.sim2real.cli import main as sim2real_cli_main

        return int(sim2real_cli_main(rest))

    if head == "memory":
        from annolid.services.memory.cli import main as memory_cli_main

        return int(memory_cli_main(rest))

    if head == "ocr":
        from annolid.services.ocr_cli import main as ocr_cli_main

        return int(ocr_cli_main(rest))

    if head == "voice":
        from annolid.services.voice_cli import main as voice_cli_main

        return int(voice_cli_main(rest))

    if head == "tutorial-video":
        from annolid.services.tutorial_video_cli import (
            main as tutorial_video_cli_main,
        )

        return int(tutorial_video_cli_main(rest))

    if head == "explainer-video":
        from annolid.services.explainer_video_cli import (
            main as explainer_video_cli_main,
        )

        return int(explainer_video_cli_main(rest))

    if head == "video-studio":
        from annolid.services.video_studio_cli import (
            main as video_studio_cli_main,
        )

        return int(video_studio_cli_main(rest))

    return None


def _cmd_doctor(args: argparse.Namespace) -> int:
    from annolid.infrastructure import atomic_write_json
    from annolid.services.project_doctor import run_project_doctor

    report = run_project_doctor(
        args.path,
        fix=bool(getattr(args, "fix", False)),
        compact=bool(getattr(args, "compact", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
        backup=not bool(getattr(args, "no_backup", False)),
        recursive=not bool(getattr(args, "no_recursive", False)),
        max_issues=int(getattr(args, "max_issues", 500)),
        check_images=not bool(getattr(args, "skip_image_check", False)),
        training_ready=bool(getattr(args, "training_ready", False)),
        min_class_examples=int(getattr(args, "min_class_examples", 5)),
    )
    output_path = getattr(args, "output", None)
    if output_path:
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, report.to_dict())
    if bool(getattr(args, "json", False)):
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())

    unresolved = int(
        report.summary.get(
            "unresolved_error_count", report.summary.get("error_count", 0)
        )
    )
    if unresolved > 0:
        return 1
    if (
        bool(getattr(args, "strict", False))
        and int(report.summary.get("warning_count", 0)) > 0
    ):
        return 1
    return 0


def _cmd_annotations_compact(args: argparse.Namespace) -> int:
    from annolid.infrastructure import AnnotationStoreError
    from annolid.services.annotation_ops import (
        compact_annotation_stores,
        format_compaction_results,
    )

    try:
        results = compact_annotation_stores(
            args.path,
            dry_run=bool(getattr(args, "dry_run", False)),
            backup=not bool(getattr(args, "no_backup", False)),
            sort_by_frame=not bool(getattr(args, "no_sort", False)),
            recursive=not bool(getattr(args, "no_recursive", False)),
            salvage_corrupt=bool(getattr(args, "salvage_corrupt", False)),
            min_redundant_lines=int(getattr(args, "min_redundant_lines", 1)),
        )
    except (AnnotationStoreError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if bool(getattr(args, "json", False)):
        print(json.dumps([item.to_dict() for item in results], indent=2))
    else:
        print(format_compaction_results(results))
    return 0


def _cmd_annotations_diff(args: argparse.Namespace) -> int:
    from annolid.infrastructure import AnnotationStoreError, atomic_write_json
    from annolid.services.annotation_ops import (
        diff_annotation_runs,
        write_diff_report_html,
        write_diff_review_csv,
    )

    raw_labels = getattr(args, "labels", None)
    labels = (
        [tok.strip() for tok in str(raw_labels).split(",") if tok.strip()]
        if raw_labels
        else None
    )
    try:
        report = diff_annotation_runs(
            args.run_a,
            args.run_b,
            iou_threshold=float(getattr(args, "iou_threshold", 0.5)),
            keypoint_sigma_px=float(getattr(args, "keypoint_sigma", 10.0)),
            top_k=int(getattr(args, "top_k", 25)),
            labels=labels,
            compute_mask_iou=not bool(getattr(args, "bbox_only", False)),
        )
    except (AnnotationStoreError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    output_path = getattr(args, "output", None)
    if output_path:
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, report.to_dict())
    review_csv = getattr(args, "review_csv", None)
    if review_csv:
        write_diff_review_csv(report, review_csv)
    report_html = getattr(args, "report_html", None)
    if report_html:
        write_diff_report_html(report, report_html)

    if bool(getattr(args, "json", False)):
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())
    return 0


def _cmd_annotations_materialize(args: argparse.Namespace) -> int:
    from annolid.infrastructure import AnnotationStoreError
    from annolid.services.annotation_ops import (
        format_materialize_result,
        materialize_annotation_store,
    )

    try:
        result = materialize_annotation_store(
            args.source,
            direction=str(getattr(args, "direction", "to-json") or "to-json"),
            output_path=getattr(args, "output", None),
            overwrite=bool(getattr(args, "overwrite", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
            backup=not bool(getattr(args, "no_backup", False)),
        )
    except (AnnotationStoreError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if bool(getattr(args, "json", False)):
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_materialize_result(result))
    return 0


def _cmd_annotations_merge(args: argparse.Namespace) -> int:
    from annolid.infrastructure import AnnotationStoreError
    from annolid.services.annotation_ops import (
        format_merge_result,
        merge_annotation_runs,
    )

    raw_labels = getattr(args, "labels", None)
    labels = (
        [tok.strip() for tok in str(raw_labels).split(",") if tok.strip()]
        if raw_labels
        else None
    )
    try:
        result = merge_annotation_runs(
            args.run_a,
            args.run_b,
            args.output,
            strategy=str(getattr(args, "strategy", "prefer-a") or "prefer-a"),
            output_format=str(getattr(args, "output_format", "auto") or "auto"),
            labels=labels,
            dry_run=bool(getattr(args, "dry_run", False)),
            backup=not bool(getattr(args, "no_backup", False)),
        )
    except (AnnotationStoreError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if bool(getattr(args, "json", False)):
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_merge_result(result))
    return 0


def _cmd_annotations_relabel(args: argparse.Namespace) -> int:
    from annolid.annotation.batch_relabel import (
        format_batch_relabel_result,
        run_batch_relabel,
    )
    from annolid.infrastructure import AnnotationStoreError

    target = Path(args.path).expanduser()
    if not target.exists():
        print(f"Error: Target path does not exist: {target}", file=sys.stderr)
        return 1
    try:
        result = run_batch_relabel(
            root=target,
            old_label=str(args.old_label),
            new_label=str(args.new_label),
            include_json_files=not bool(getattr(args, "no_json", False)),
            include_annotation_stores=not bool(getattr(args, "no_store", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
            backup=not bool(getattr(args, "no_backup", False)),
        )
    except (AnnotationStoreError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if bool(getattr(args, "json", False)):
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_batch_relabel_result(result))
    return 0


def _cmd_annotations_snapshot(args: argparse.Namespace) -> int:
    from annolid.infrastructure import AnnotationStoreError
    from annolid.services.annotation_snapshots import (
        create_annotation_snapshot,
        format_snapshot_result,
    )

    try:
        result = create_annotation_snapshot(
            args.source,
            output_path=getattr(args, "output", None),
            recursive=not bool(getattr(args, "no_recursive", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
        )
    except (AnnotationStoreError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if bool(getattr(args, "json", False)):
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_snapshot_result(result))
    return 0


def _cmd_annotations_restore(args: argparse.Namespace) -> int:
    from annolid.infrastructure import AnnotationStoreError
    from annolid.services.annotation_snapshots import (
        format_restore_result,
        restore_annotation_snapshot,
    )
    import zipfile

    try:
        result = restore_annotation_snapshot(
            args.archive,
            args.output,
            overwrite=bool(getattr(args, "overwrite", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
            backup=not bool(getattr(args, "no_backup", False)),
            verify_checksums=True,
        )
    except (
        AnnotationStoreError,
        FileNotFoundError,
        ValueError,
        OSError,
        zipfile.BadZipFile,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if bool(getattr(args, "json", False)):
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_restore_result(result))
    return 0


def _cmd_annotations_split(args: argparse.Namespace) -> int:
    from annolid.services.dataset_split import (
        format_split_result,
        split_dataset_by_group,
    )

    try:
        result = split_dataset_by_group(
            args.source,
            args.output,
            val_ratio=float(getattr(args, "val_ratio", 0.2)),
            test_ratio=float(getattr(args, "test_ratio", 0.0)),
            seed=int(getattr(args, "seed", 42)),
            link_mode=str(getattr(args, "link_mode", "copy") or "copy"),
            dry_run=bool(getattr(args, "dry_run", False)),
            group_regex=getattr(args, "group_regex", None),
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if bool(getattr(args, "json", False)):
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_split_result(result))
    return 0


def _cmd_diagnostics(args: argparse.Namespace) -> int:
    from annolid.services.diagnostics import (
        collect_diagnostics_report,
        export_diagnostics_bundle,
        format_diagnostics_summary,
    )

    include_logs = not bool(getattr(args, "no_logs", False))
    max_log_lines = max(1, int(getattr(args, "max_log_lines", 200)))
    bundle_arg = getattr(args, "bundle", None)

    report = collect_diagnostics_report(
        include_logs=include_logs,
        max_log_lines=max_log_lines,
    )
    if bundle_arg:
        saved = export_diagnostics_bundle(
            bundle_arg,
            include_logs=include_logs,
            max_log_lines=max_log_lines,
        )
        report["bundle_path"] = str(saved)

    if bool(getattr(args, "json", False)):
        print(json.dumps(report, indent=2))
    else:
        print(format_diagnostics_summary(report), end="")
        if bundle_arg:
            print(f"Support bundle saved to: {report['bundle_path']}")
    return 0
