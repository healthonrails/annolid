"""Filesystem, manifest, and YAML path-sandboxing validators for ``annolid_run``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .common import (
    _is_within_root,
    _resolve_write_path,
)

__all__ = [
    "AnnolidRunSandboxMixin",
]


class AnnolidRunSandboxMixin:
    """Enforce ``allowed_dir`` and ``allowed_read_roots`` on CLI arguments and manifests."""

    def _validate_argv_paths(
        self,
        argv: Sequence[str],
        *,
        working_dir: Path | None,
        allow_mutation: bool,
    ) -> None:
        if self._allowed_dir is None:
            return
        base_dir = (working_dir or self._allowed_dir).resolve()

        def _check_candidate(raw_val: str, *, write_target: bool) -> None:
            val = str(raw_val or "").strip()
            if not val:
                return
            cand = Path(val).expanduser()
            resolved = (cand if cand.is_absolute() else (base_dir / cand)).resolve()
            if write_target:
                _resolve_write_path(str(resolved), allowed_dir=self._allowed_dir)
                return
            if not any(
                _is_within_root(resolved, root) for root in self._allowed_read_roots
            ):
                allowed_text = ", ".join(str(r) for r in self._allowed_read_roots)
                raise PermissionError(
                    f"Path {val} resolves outside allowed roots ({allowed_text})"
                )

        idx = 0
        tokens = [str(part or "").strip() for part in argv if str(part or "").strip()]
        subcommand = next(
            (tok.lower() for tok in tokens if not tok.startswith("-")),
            "",
        )
        flag_pairs = [
            (tok.partition("=")[0].lower(), "=" in tok)
            for tok in tokens
            if tok.startswith("-") and tok != "--"
        ]
        _sim2real_pose_presets = frozenset({"mouse13", "calms7", "topdown6"})
        read_flags_for_subcommand = (
            self._READ_PATH_FLAGS | {"-v", "--zone-info"}
            if subcommand == "glitter2-export"
            else self._READ_PATH_FLAGS
        )
        positional_args = self._extract_positional_args(
            tokens, read_flags=read_flags_for_subcommand
        )
        sub_action = positional_args[1].lower() if len(positional_args) >= 2 else ""
        has_list_flag = any(
            self._matches_specific_long_flag(flag, "--list", has_eq=has_eq)
            for flag, has_eq in flag_pairs
        )
        has_auto_download = any(
            self._matches_specific_long_flag(flag, "--auto-download", has_eq=has_eq)
            for flag, has_eq in flag_pairs
        )
        cache_dir_is_write = (
            (subcommand == "dinov3-models" and not has_list_flag)
            or (
                subcommand == "digital-twins"
                and (
                    sub_action in {"download", "clear"}
                    or (sub_action == "path" and has_auto_download)
                )
            )
            or (allow_mutation and self._is_mutating(tokens))
        )
        after_double_dash = False
        while idx < len(tokens):
            tok = tokens[idx]
            if not after_double_dash and tok == "--":
                after_double_dash = True
                idx += 1
                continue
            if not after_double_dash and tok.startswith("-"):
                flag_name, has_eq, inline_val = tok.partition("=")
                flag_low = flag_name.lower()

                # Handle glued short flags such as `-o/tmp/outside.json` or `-v/etc/passwd`.
                if (
                    not has_eq
                    and tok.startswith("-")
                    and not tok.startswith("--")
                    and len(tok) > 2
                ):
                    short_flag = tok[:2].lower()
                    glued_val = tok[2:]
                    if short_flag in self._WRITE_PATH_FLAGS:
                        _check_candidate(glued_val, write_target=True)
                    elif short_flag in read_flags_for_subcommand:
                        _check_candidate(glued_val, write_target=False)
                    elif self._is_path_like_value(glued_val):
                        _check_candidate(glued_val, write_target=False)
                    idx += 1
                    continue

                if flag_low in self._WRITE_PATH_FLAGS:
                    matched_write = flag_low
                    matched_read = None
                elif flag_low in read_flags_for_subcommand:
                    matched_write = None
                    matched_read = flag_low
                else:
                    matched_write = self._match_flag(
                        flag_low,
                        self._WRITE_PATH_FLAGS,
                        exact_exclusions=self._EXACT_SAFE_WRITE_PREFIXES,
                        has_eq=has_eq,
                    )
                    matched_read = (
                        None
                        if matched_write is not None
                        else self._match_flag(
                            flag_low,
                            read_flags_for_subcommand,
                            exact_exclusions=self._EXACT_SAFE_READ_PREFIXES,
                            has_eq=has_eq,
                        )
                    )
                if matched_write is not None:
                    write_val = ""
                    if has_eq:
                        write_val = inline_val
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        write_val = tokens[idx + 1]
                        idx += 1
                    if write_val:
                        _check_candidate(write_val, write_target=True)
                        # Handle abbreviated flags like --da/--dat/--co that collide with
                        # write-flag prefixes (--dataset-root, --comparisons-csv) yet still
                        # resolve to --data/--config in argparse on train/predict subcommands.
                        if self._matches_specific_long_flag(
                            flag_low, "--data", has_eq=has_eq
                        ) or self._matches_specific_long_flag(
                            flag_low,
                            "--config",
                            exact_exclusions=self._EXACT_SAFE_READ_PREFIXES,
                            has_eq=has_eq,
                        ):
                            self._inspect_dataset_or_config_arg(
                                write_val,
                                is_data_flag=self._matches_specific_long_flag(
                                    flag_low, "--data", has_eq=has_eq
                                ),
                                base_dir=base_dir,
                                check_candidate=_check_candidate,
                            )
                elif matched_read is not None:
                    write_ws = (
                        self._matches_specific_long_flag(
                            flag_low, "--workspace", has_eq=has_eq
                        )
                        and allow_mutation
                    )
                    write_cache = (
                        self._matches_specific_long_flag(
                            flag_low, "--cache-dir", has_eq=has_eq
                        )
                        and cache_dir_is_write
                    )
                    write_bib = self._matches_specific_long_flag(
                        flag_low, "--bib-file", has_eq=has_eq
                    ) and subcommand in {
                        "citations-upsert",
                        "citations-remove",
                        "citations-format",
                    }
                    write_source_dir = (
                        self._matches_specific_long_flag(
                            flag_low, "--source-dir", has_eq=has_eq
                        )
                        and subcommand == "import-deeplabcut-training-data"
                    )
                    write_index_file = self._matches_specific_long_flag(
                        flag_low, "--index-file", has_eq=has_eq
                    ) and subcommand in {
                        "collect-labels",
                        "import-deeplabcut-training-data",
                        "import-pose",
                    }
                    if has_eq:
                        val_to_check = inline_val
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        val_to_check = tokens[idx + 1]
                        idx += 1
                    else:
                        val_to_check = ""
                    if (
                        self._matches_specific_long_flag(
                            flag_low, "--pose-schema", has_eq=has_eq
                        )
                        and subcommand == "sim2real"
                        and val_to_check.strip().lower() in _sim2real_pose_presets
                    ):
                        idx += 1
                        continue
                    if (
                        self._matches_specific_long_flag(
                            flag_low, "--zone-info", has_eq=has_eq
                        )
                        and val_to_check
                    ):
                        # Allow raw comma-separated polygon coordinate strings while
                        # still enforcing read-root boundaries for JSON/path inputs.
                        is_path_like = val_to_check.lower().endswith(
                            ".json"
                        ) or self._is_path_like_value(val_to_check)
                        if not is_path_like:
                            idx += 1
                            continue
                    if val_to_check:
                        _check_candidate(
                            val_to_check,
                            write_target=(
                                write_ws
                                or write_cache
                                or write_bib
                                or write_source_dir
                                or write_index_file
                            ),
                        )
                        is_run_cfg = self._matches_specific_long_flag(
                            flag_low, "--run-config", has_eq=has_eq
                        )
                        is_data_flag = self._matches_specific_long_flag(
                            flag_low, "--data", has_eq=has_eq
                        )
                        is_cfg_flag = self._matches_specific_long_flag(
                            flag_low,
                            "--config",
                            exact_exclusions=self._EXACT_SAFE_READ_PREFIXES,
                            has_eq=has_eq,
                        )
                        is_index_flag = self._matches_specific_long_flag(
                            flag_low, "--index-file", has_eq=has_eq
                        )
                        if is_run_cfg or is_data_flag or is_cfg_flag:
                            self._inspect_dataset_or_config_arg(
                                val_to_check,
                                is_data_flag=is_data_flag,
                                base_dir=base_dir,
                                check_candidate=_check_candidate,
                            )
                        elif is_index_flag and not write_index_file:
                            idx_cand = Path(val_to_check).expanduser()
                            idx_resolved = (
                                idx_cand
                                if idx_cand.is_absolute()
                                else (base_dir / idx_cand)
                            ).resolve()
                            if idx_resolved.is_file():
                                self._validate_split_manifest_file(
                                    idx_resolved,
                                    yaml_base_root=idx_resolved.parent,
                                    check_candidate=_check_candidate,
                                )
                elif (
                    self._matches_specific_long_flag(flag_low, "--name", has_eq=has_eq)
                    or self._matches_specific_long_flag(
                        flag_low, "--run-name", has_eq=has_eq
                    )
                    or self._matches_specific_long_flag(
                        flag_low, "--report-basename", has_eq=has_eq
                    )
                ):
                    seg_val = inline_val if has_eq else None
                    if seg_val is None and idx + 1 < len(tokens):
                        nxt = tokens[idx + 1]
                        if not nxt.startswith("-"):
                            seg_val = nxt
                            idx += 1
                    if seg_val:
                        seg_clean = str(seg_val).strip()
                        if (
                            "/" in seg_clean
                            or "\\" in seg_clean
                            or ".." in Path(seg_clean).parts
                            or Path(seg_clean).is_absolute()
                        ):
                            raise ValueError(
                                f"Unsafe {flag_low} value (must be a single name without path separators or '..'): {seg_val!r}"
                            )
                elif self._matches_specific_long_flag(
                    flag_low, "--override", has_eq=has_eq
                ):
                    override_val = inline_val if has_eq else None
                    if override_val is None and idx + 1 < len(tokens):
                        nxt = tokens[idx + 1]
                        if not nxt.startswith("-"):
                            override_val = nxt
                            idx += 1
                    if override_val and "=" in override_val:
                        ov_k, ov_v = override_val.split("=", 1)
                        ov_key = ov_k.strip().lower().replace("-", "_")
                        ov_val = ov_v.strip()
                        if ov_key == "cfg":
                            raise ValueError(
                                f"Refusing --override cfg=... inside sandboxed execution: {override_val!r}"
                            )
                        if ov_val:
                            if ov_key in self._RUN_CONFIG_WRITE_KEYS:
                                _check_candidate(ov_val, write_target=True)
                            elif ov_key == "name":
                                if (
                                    "/" in ov_val
                                    or "\\" in ov_val
                                    or ".." in Path(ov_val).parts
                                    or Path(ov_val).is_absolute()
                                ):
                                    raise ValueError(
                                        f"Unsafe --override name value: {ov_val!r}"
                                    )
                            elif (
                                ov_key in self._RUN_CONFIG_READ_KEYS
                                or self._is_path_like_value(ov_val)
                            ):
                                _check_candidate(ov_val, write_target=False)
                                if ov_val.lower().endswith((".yaml", ".yml")):
                                    self._validate_run_config_yaml_paths(
                                        ov_val,
                                        base_dir=base_dir,
                                        check_candidate=_check_candidate,
                                    )
                elif has_eq and self._is_path_like_value(inline_val):
                    _check_candidate(inline_val, write_target=False)
                idx += 1
                continue

            if self._is_path_like_value(tok):
                _check_candidate(tok, write_target=False)
            idx += 1

        self._validate_positional_write_targets(
            subcommand=subcommand,
            sub_action=sub_action,
            positional_args=positional_args,
            flag_pairs=flag_pairs,
            base_dir=base_dir,
            check_candidate=_check_candidate,
        )
        self._validate_subcommand_specific_boundaries(
            subcommand=subcommand,
            tokens=tokens,
            non_flag=positional_args,
            flag_pairs=flag_pairs,
            base_dir=base_dir,
            check_candidate=_check_candidate,
            allow_mutation=allow_mutation,
        )

    def _validate_positional_write_targets(
        self,
        *,
        subcommand: str,
        sub_action: str,
        positional_args: Sequence[str],
        flag_pairs: Sequence[tuple[str, bool]],
        base_dir: Path,
        check_candidate: Any,
    ) -> None:
        """Enforce write boundaries on positional targets for mutating commands."""
        has_explicit_output_flag = any(
            flag in {"-o", "--out", "--output", "--out-dir", "--output-dir"}
            or (
                flag.startswith("--out") and flag not in self._EXACT_SAFE_WRITE_PREFIXES
            )
            for flag, _has_eq in flag_pairs
        )

        def _check_all_write_positionals(candidates: Sequence[str]) -> None:
            for item in candidates:
                text = str(item or "").strip()
                if not text:
                    continue
                if self._looks_like_path_token(text, base_dir=base_dir):
                    check_candidate(text, write_target=True)

        if subcommand == "annotations":
            if sub_action in {"compact", "relabel"} and len(positional_args) >= 3:
                check_candidate(positional_args[2], write_target=True)
                _check_all_write_positionals(positional_args[3:])
            elif (
                sub_action in {"materialize", "snapshot"}
                and len(positional_args) >= 3
                and not has_explicit_output_flag
            ):
                check_candidate(positional_args[2], write_target=True)
                _check_all_write_positionals(positional_args[3:])
            elif sub_action in {"restore", "split"} and len(positional_args) >= 4:
                check_candidate(positional_args[3], write_target=True)
                _check_all_write_positionals(positional_args[4:])
            elif sub_action == "merge" and len(positional_args) >= 5:
                check_candidate(positional_args[4], write_target=True)
                _check_all_write_positionals(positional_args[5:])
        elif subcommand == "doctor":
            doctor_mutates = any(
                self._matches_specific_long_flag(flag, "--fix", has_eq=has_eq)
                or self._matches_specific_long_flag(flag, "--compact", has_eq=has_eq)
                for flag, has_eq in flag_pairs
            )
            if doctor_mutates and len(positional_args) >= 2:
                check_candidate(positional_args[1], write_target=True)
                _check_all_write_positionals(positional_args[2:])
        elif (
            subcommand in {"import-pose", "extract-frames", "extract-outliers"}
            and len(positional_args) >= 2
            and not has_explicit_output_flag
        ):
            src_cand = Path(positional_args[1]).expanduser()
            src_resolved = (
                src_cand if src_cand.is_absolute() else (base_dir / src_cand)
            ).resolve()
            check_candidate(str(src_resolved.parent), write_target=True)
        elif (
            subcommand == "repair-tracks"
            and len(positional_args) >= 2
            and not has_explicit_output_flag
        ):
            check_candidate(positional_args[1], write_target=True)
            _check_all_write_positionals(positional_args[2:])

    def _validate_subcommand_specific_boundaries(
        self,
        *,
        subcommand: str,
        tokens: Sequence[str],
        non_flag: Sequence[str],
        flag_pairs: Sequence[tuple[str, bool]],
        base_dir: Path,
        check_candidate: Any,
        allow_mutation: bool = False,
    ) -> None:
        """Enforce indirect and host-global path boundaries for specialized subcommands."""
        _check_candidate = check_candidate

        if subcommand == "annotations":
            ann_action = non_flag[1].lower() if len(non_flag) >= 2 else ""
            if ann_action == "split" and len(non_flag) >= 3:
                _check_candidate(non_flag[2], write_target=False)
                self._inspect_dataset_or_config_arg(
                    non_flag[2],
                    is_data_flag=True,
                    base_dir=base_dir,
                    check_candidate=_check_candidate,
                )
        elif subcommand == "doctor" and len(non_flag) >= 2:
            _check_candidate(non_flag[1], write_target=False)
            self._inspect_dataset_or_config_arg(
                non_flag[1],
                is_data_flag=True,
                base_dir=base_dir,
                check_candidate=_check_candidate,
            )

        if subcommand == "model-zoo":
            zoo_action = non_flag[1].lower() if len(non_flag) >= 2 else ""
            has_create = any(
                self._matches_specific_long_flag(flag, "--create", has_eq=has_eq)
                for flag, has_eq in flag_pairs
            )
            has_models_dir = any(
                self._matches_specific_long_flag(
                    flag,
                    "--models-dir",
                    exact_exclusions=frozenset({"--mode", "--model"}),
                    has_eq=has_eq,
                )
                for flag, has_eq in flag_pairs
            )
            zoo_mutates = zoo_action in {
                "download",
                "install",
                "remove",
                "export",
            } or (zoo_action == "folder" and has_create)
            if zoo_mutates and not has_models_dir:
                from annolid.utils.model_assets import pretrained_models_dir

                default_models = pretrained_models_dir().resolve()
                _resolve_write_path(str(default_models), allowed_dir=self._allowed_dir)

        if subcommand == "voice":
            voice_action = non_flag[1].lower() if len(non_flag) >= 2 else ""
            profile_action = non_flag[2].lower() if len(non_flag) >= 3 else ""
            if voice_action == "profile" and profile_action == "export":
                # Positional output path: `voice profile export <name> <output>`
                if len(non_flag) >= 5:
                    _check_candidate(non_flag[4], write_target=True)
            elif voice_action == "set" or (
                voice_action == "profile"
                and profile_action in {"save", "use", "delete", "import"}
            ):
                from annolid.utils.tts_settings import settings_file_path

                store_dir = settings_file_path().parent.resolve()
                _resolve_write_path(str(store_dir), allowed_dir=self._allowed_dir)

        if subcommand == "tutorial-video":
            spec_raw = ""
            out_dir_raw = ""
            reuse_vo = any(
                self._matches_specific_long_flag(
                    flag, "--reuse-voiceover", has_eq=has_eq
                )
                for flag, has_eq in flag_pairs
            )
            for i, tok in enumerate(tokens):
                if tok == "--":
                    break
                if not tok.startswith("-"):
                    continue
                flag_part, has_eq, inline_val = tok.partition("=")
                flag_low = flag_part.lower()
                if self._matches_specific_long_flag(flag_low, "--spec", has_eq=has_eq):
                    if has_eq:
                        spec_raw = inline_val
                    elif i + 1 < len(tokens):
                        spec_raw = tokens[i + 1]
                elif self._matches_specific_long_flag(
                    flag_low, "--out-dir", has_eq=has_eq
                ):
                    if has_eq:
                        out_dir_raw = inline_val
                    elif i + 1 < len(tokens):
                        out_dir_raw = tokens[i + 1]
            if spec_raw:
                from annolid.domain.tutorial_video import load_tutorial_spec
                from .tutorial_video import AnnolidTutorialVideoTool

                spec_cand = Path(spec_raw).expanduser()
                spec_resolved = (
                    spec_cand if spec_cand.is_absolute() else (base_dir / spec_cand)
                ).resolve()
                _check_candidate(str(spec_resolved), write_target=False)
                if spec_resolved.is_file():
                    validator = AnnolidTutorialVideoTool(
                        allowed_dir=self._allowed_dir,
                        allowed_read_roots=self._allowed_read_roots,
                    )
                    spec_obj = load_tutorial_spec(spec_resolved)
                    validator._validate_spec_read_boundaries(
                        spec_obj, base_dir=spec_resolved.parent
                    )
                    if reuse_vo and out_dir_raw:
                        out_cand = Path(out_dir_raw).expanduser()
                        out_resolved = (
                            out_cand
                            if out_cand.is_absolute()
                            else (base_dir / out_cand)
                        ).resolve()
                        vo_manifest = (
                            out_resolved / "voiceover" / "voiceover_manifest.json"
                        )
                        if vo_manifest.is_file():
                            validator._validate_voiceover_manifest_boundaries(
                                vo_manifest
                            )

        if subcommand == "explainer-video":
            spec_raw = ""
            out_raw = ""
            write_script = any(
                self._matches_specific_long_flag(flag, "--write-script", has_eq=has_eq)
                for flag, has_eq in flag_pairs
            )
            for i, tok in enumerate(tokens):
                if tok == "--":
                    break
                if not tok.startswith("-"):
                    continue
                flag_part, has_eq, inline_val = tok.partition("=")
                flag_low = flag_part.lower()
                val = (
                    inline_val
                    if has_eq
                    else (tokens[i + 1] if i + 1 < len(tokens) else "")
                )
                if not val:
                    continue
                if self._matches_specific_long_flag(flag_low, "--spec", has_eq=has_eq):
                    spec_raw = val
                    _check_candidate(val, write_target=False)
                elif self._matches_specific_long_flag(
                    flag_low, "--prompt", has_eq=has_eq
                ):
                    _check_candidate(val, write_target=False)
                elif self._matches_specific_long_flag(
                    flag_low, "--background-music", has_eq=has_eq
                ):
                    if val.strip().lower() not in {
                        "documentary",
                        "sizzle",
                        "none",
                        "off",
                    }:
                        _check_candidate(val, write_target=False)
                elif self._matches_specific_long_flag(flag_low, "--out", has_eq=has_eq):
                    out_raw = val
                    _check_candidate(val, write_target=True)
                elif self._matches_specific_long_flag(
                    flag_low, "--out-dir", has_eq=has_eq
                ):
                    _check_candidate(val, write_target=True)
            if write_script and out_raw:
                out_cand = Path(out_raw).expanduser()
                out_resolved = (
                    out_cand if out_cand.is_absolute() else (base_dir / out_cand)
                ).resolve()
                _check_candidate(
                    str(out_resolved.parent / "build_video.py"), write_target=True
                )
            if spec_raw:
                from annolid.domain.explainer_video import load_explainer_storyboard
                from .explainer_video import AnnolidExplainerVideoTool

                spec_cand = Path(spec_raw).expanduser()
                spec_resolved = (
                    spec_cand if spec_cand.is_absolute() else (base_dir / spec_cand)
                ).resolve()
                _check_candidate(str(spec_resolved), write_target=False)
                if spec_resolved.is_file():
                    validator = AnnolidExplainerVideoTool(
                        allowed_dir=self._allowed_dir,
                        allowed_read_roots=self._allowed_read_roots,
                    )
                    spec_obj = load_explainer_storyboard(spec_resolved)
                    validator._validate_spec_read_boundaries(
                        spec_obj, base_dir=spec_resolved.parent
                    )

        if subcommand == "video-studio":
            verb = (
                str(
                    non_flag[1]
                    if len(non_flag) > 1
                    else (tokens[1] if len(tokens) > 1 else "")
                )
                .strip()
                .lower()
            )
            bundle_raw = ""
            out_dir_raw = ""
            receipt_raw = ""
            check_inputs_flag = any(
                self._matches_specific_long_flag(flag, "--check-inputs", has_eq=has_eq)
                for flag, has_eq in flag_pairs
            )
            i = 1
            while i < len(tokens):
                tok = tokens[i]
                if tok == "--":
                    break
                if not tok.startswith("-"):
                    i += 1
                    continue
                flag_part, has_eq, inline_val = tok.partition("=")
                flag_low = flag_part.lower()
                if self._matches_specific_long_flag(
                    flag_low, "--inputs", has_eq=has_eq
                ):
                    if has_eq:
                        _check_candidate(inline_val, write_target=False)
                        i += 1
                    else:
                        j = i + 1
                        while j < len(tokens) and not tokens[j].startswith("-"):
                            _check_candidate(tokens[j], write_target=False)
                            j += 1
                        i = j
                    continue
                val = (
                    inline_val
                    if has_eq
                    else (tokens[i + 1] if i + 1 < len(tokens) else "")
                )
                if self._matches_specific_long_flag(
                    flag_low, "--bundle-dir", has_eq=has_eq
                ):
                    bundle_raw = val
                    if val:
                        _check_candidate(val, write_target=False)
                elif self._matches_specific_long_flag(
                    flag_low, "--out-dir", has_eq=has_eq
                ):
                    out_dir_raw = val
                    if val:
                        _check_candidate(val, write_target=True)
                elif self._matches_specific_long_flag(
                    flag_low, "--receipt", has_eq=has_eq
                ):
                    receipt_raw = val
                    if val:
                        _check_candidate(val, write_target=(verb == "receipt-approve"))
                i += 1 if has_eq else (2 if val else 1)

            if verb == "repurpose-chapters" and bundle_raw:
                bundle_cand = Path(bundle_raw).expanduser()
                bundle_resolved = (
                    bundle_cand
                    if bundle_cand.is_absolute()
                    else (base_dir / bundle_cand)
                ).resolve()
                if bundle_resolved.is_dir():
                    for cand in (
                        bundle_resolved / "voiceover" / "timeline.json",
                        bundle_resolved / "voiceover" / "voiceover_manifest.json",
                        bundle_resolved / "captions.srt",
                        bundle_resolved / "voiceover" / "captions.srt",
                        *(
                            p
                            for p in sorted(bundle_resolved.glob("*.mp4"))
                            if not p.name.startswith(".")
                        ),
                    ):
                        if cand.exists() or cand.is_symlink():
                            _check_candidate(str(cand), write_target=False)
                if not out_dir_raw:
                    _check_candidate(
                        str(bundle_resolved / "repurposed"), write_target=True
                    )
            if verb == "receipt-verify" and receipt_raw:
                rec_cand = Path(receipt_raw).expanduser()
                rec_resolved = (
                    rec_cand if rec_cand.is_absolute() else (base_dir / rec_cand)
                ).resolve()
                if rec_resolved.is_file():
                    try:
                        rec_data = json.loads(rec_resolved.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        rec_data = {}
                    groups = (
                        ("outputs", "inputs") if check_inputs_flag else ("outputs",)
                    )
                    for group in groups:
                        for entry in rec_data.get(group) or ():
                            ep = str((entry or {}).get("path") or "").strip()
                            if not ep:
                                continue
                            cand = Path(ep).expanduser()
                            full = (
                                cand.resolve()
                                if cand.is_absolute()
                                else (rec_resolved.parent / cand).resolve()
                            )
                            _check_candidate(str(full), write_target=False)

    def _inspect_dataset_or_config_arg(
        self,
        raw_val: str,
        *,
        is_data_flag: bool,
        base_dir: Path,
        check_candidate: Any,
    ) -> None:
        cand = Path(str(raw_val or "").strip()).expanduser()
        resolved = (cand if cand.is_absolute() else (base_dir / cand)).resolve()
        if resolved.is_file():
            self._validate_run_config_yaml_paths(
                str(resolved),
                base_dir=base_dir,
                check_candidate=check_candidate,
            )
            return
        if is_data_flag and resolved.is_dir():
            for spec_name in (
                "data.yaml",
                "dataset.yaml",
                "YOLO_dataset/data.yaml",
                "coco_spec.yaml",
                "labelme_spec.yaml",
            ):
                spec_file = resolved / spec_name
                if spec_file.is_file() or spec_file.is_symlink():
                    check_candidate(str(spec_file), write_target=False)
                    self._validate_run_config_yaml_paths(
                        str(spec_file),
                        base_dir=base_dir,
                        check_candidate=check_candidate,
                    )
            try:
                from annolid.datasets.coco import build_coco_spec_from_dataset_path

                inferred_coco = build_coco_spec_from_dataset_path(resolved)
            except Exception:
                inferred_coco = None
            if isinstance(inferred_coco, dict):
                coco_base = resolved
                raw_path = str(inferred_coco.get("path") or "").strip()
                if raw_path:
                    p_cand = Path(raw_path).expanduser()
                    coco_base = (
                        p_cand.resolve()
                        if p_cand.is_absolute()
                        else (resolved / p_cand).resolve()
                    )
                    check_candidate(str(coco_base), write_target=False)
                raw_img_root = str(
                    inferred_coco.get("image_root") or inferred_coco.get("images") or ""
                ).strip()
                if raw_img_root:
                    ir_cand = Path(raw_img_root).expanduser()
                    ir_res = (
                        ir_cand.resolve()
                        if ir_cand.is_absolute()
                        else (coco_base / ir_cand).resolve()
                    )
                    check_candidate(str(ir_res), write_target=False)
                for split in ("train", "val", "test"):
                    sval = inferred_coco.get(split)
                    if isinstance(sval, str) and sval.strip():
                        sc = Path(sval.strip()).expanduser()
                        sr = (
                            sc.resolve()
                            if sc.is_absolute()
                            else (coco_base / sc).resolve()
                        )
                        check_candidate(str(sr), write_target=False)

    @staticmethod
    def _validate_labelme_json_image_path(
        json_path: Path, *, check_candidate: Any
    ) -> None:
        if not json_path.is_file():
            return
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        raw_img = payload.get("imagePath")
        if not isinstance(raw_img, str) or not raw_img.strip():
            return
        img_cand = Path(raw_img.strip().replace("\\", "/")).expanduser()
        img_res = (
            img_cand.resolve()
            if img_cand.is_absolute()
            else (json_path.parent / img_cand).resolve()
        )
        check_candidate(str(img_res), write_target=False)

    @classmethod
    def _validate_split_manifest_file(
        cls,
        manifest_path: Path,
        *,
        yaml_base_root: Path | None,
        check_candidate: Any,
    ) -> None:
        if not manifest_path.is_file():
            return
        sfx = manifest_path.suffix.lower()
        if sfx == ".jsonl":
            try:
                raw_lines = manifest_path.read_text(
                    encoding="utf-8", errors="ignore"
                ).splitlines()
            except OSError:
                return
            for raw_line in raw_lines:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    rec = json.loads(raw_line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                for path_key in (
                    "image_path",
                    "json_path",
                    "image",
                    "json",
                    "label_path",
                    "label",
                    "path",
                ):
                    raw_p = rec.get(path_key)
                    if not isinstance(raw_p, str) or not raw_p.strip():
                        continue
                    p_cand = Path(raw_p.strip()).expanduser()
                    if p_cand.is_absolute():
                        check_candidate(raw_p.strip(), write_target=False)
                    else:
                        check_candidate(
                            str((manifest_path.parent / p_cand).resolve()),
                            write_target=False,
                        )
            return
        if sfx == ".json":
            cls._validate_labelme_json_image_path(
                manifest_path, check_candidate=check_candidate
            )
            return
        # Skip binary image/archive suffixes; inspect .txt/.list and any custom text manifest suffix.
        if sfx in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tif",
            ".tiff",
            ".webp",
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".pt",
            ".pth",
            ".onnx",
            ".zip",
        }:
            return
        try:
            lines = manifest_path.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines()
        except OSError:
            return
        for raw_line in lines:
            entry = raw_line.strip()
            if not entry:
                continue
            if entry.startswith("#"):
                p_check = Path(entry).expanduser()
                cand_m = manifest_path.parent / p_check
                cand_b = yaml_base_root / p_check if yaml_base_root else None
                if not (
                    cand_m.exists()
                    or cand_m.is_symlink()
                    or (cand_b is not None and (cand_b.exists() or cand_b.is_symlink()))
                ):
                    continue
            entry_cand = Path(entry).expanduser()
            resolved_entries: list[Path] = []
            if entry_cand.is_absolute():
                check_candidate(entry, write_target=False)
                resolved_entries.append(entry_cand.resolve())
            else:
                cand1 = (manifest_path.parent / entry_cand).resolve()
                check_candidate(str(cand1), write_target=False)
                resolved_entries.append(cand1)
                if yaml_base_root is not None:
                    cand2 = (yaml_base_root / entry_cand).resolve()
                    check_candidate(str(cand2), write_target=False)
                    if cand2 != cand1:
                        resolved_entries.append(cand2)
            for res_item in resolved_entries:
                if res_item.suffix.lower() == ".json" and res_item.is_file():
                    cls._validate_labelme_json_image_path(
                        res_item, check_candidate=check_candidate
                    )
                else:
                    parts = list(res_item.parts)
                    for p_idx in range(len(parts) - 1, -1, -1):
                        if parts[p_idx].lower() == "images":
                            sib_lbl = Path(
                                *parts[:p_idx], "labels", *parts[p_idx + 1 :]
                            ).with_suffix(".txt")
                            if sib_lbl.exists() or sib_lbl.is_symlink():
                                check_candidate(
                                    str(sib_lbl.resolve()), write_target=False
                                )
                            sib_ann = Path(
                                *parts[:p_idx], "annotations", *parts[p_idx + 1 :]
                            ).with_suffix(".json")
                            if sib_ann.exists() or sib_ann.is_symlink():
                                check_candidate(
                                    str(sib_ann.resolve()), write_target=False
                                )
                                cls._validate_labelme_json_image_path(
                                    sib_ann.resolve(), check_candidate=check_candidate
                                )
                            break

    def _validate_run_config_yaml_paths(
        self,
        raw_cfg_path: str,
        *,
        base_dir: Path,
        check_candidate: Any,
        _seen: set[Path] | None = None,
    ) -> None:
        cfg_cand = Path(str(raw_cfg_path or "").strip()).expanduser()
        cfg_resolved = (
            cfg_cand if cfg_cand.is_absolute() else (base_dir / cfg_cand)
        ).resolve()
        if not cfg_resolved.is_file():
            return
        seen_paths = _seen if _seen is not None else set()
        if cfg_resolved in seen_paths:
            return
        seen_paths.add(cfg_resolved)
        try:
            import yaml

            payload = yaml.safe_load(cfg_resolved.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(payload, dict):
            return

        yaml_base_root: Path | None = None
        if isinstance(payload.get("path"), str):
            raw_base = str(payload.get("path") or "").strip()
            if raw_base:
                base_cand = Path(raw_base).expanduser()
                yaml_base_root = (
                    base_cand.resolve()
                    if base_cand.is_absolute()
                    else (cfg_resolved.parent / base_cand).resolve()
                )

        def _check_split_dir_symlinks(split_dir: Path) -> None:
            if not split_dir.is_dir():
                return
            dirs_to_check = [split_dir]
            parts = list(split_dir.parts)
            for p_idx in range(len(parts) - 1, -1, -1):
                if parts[p_idx].lower() == "images":
                    lbl_dir = Path(*parts[:p_idx], "labels", *parts[p_idx + 1 :])
                    if lbl_dir.exists() or lbl_dir.is_symlink():
                        dirs_to_check.append(lbl_dir)
                    ann_dir = Path(*parts[:p_idx], "annotations", *parts[p_idx + 1 :])
                    if ann_dir.exists() or ann_dir.is_symlink():
                        dirs_to_check.append(ann_dir)
                    break
            for root_d in dirs_to_check:
                check_candidate(str(root_d.resolve()), write_target=False)
                if not root_d.is_dir():
                    continue
                checked = 0
                try:
                    for item in root_d.rglob("*"):
                        checked += 1
                        if item.is_symlink():
                            check_candidate(str(item.resolve()), write_target=False)
                        if item.suffix.lower() == ".json" and item.is_file():
                            self._validate_labelme_json_image_path(
                                item.resolve(), check_candidate=check_candidate
                            )
                        if checked >= 2000:
                            break
                except OSError:
                    continue

        def _check_yaml_override_item(ov_raw: str) -> None:
            if "=" not in ov_raw:
                return
            ov_k, ov_v = ov_raw.split("=", 1)
            ov_key = ov_k.strip().lstrip("-").lower().replace("-", "_")
            ov_val = ov_v.strip()
            if ov_key == "cfg":
                raise ValueError(
                    f"Refusing cfg=... override inside run config {cfg_resolved}: {ov_raw!r}"
                )
            if not ov_val:
                return
            if ov_key in self._RUN_CONFIG_WRITE_KEYS:
                check_candidate(ov_val, write_target=True)
            elif ov_key in {"name", "run_name", "report_basename"}:
                if (
                    "/" in ov_val
                    or "\\" in ov_val
                    or ".." in Path(ov_val).parts
                    or Path(ov_val).is_absolute()
                ):
                    raise ValueError(f"Unsafe override {ov_key}={ov_val!r}")
            elif ov_key in self._RUN_CONFIG_READ_KEYS or self._is_path_like_value(
                ov_val
            ):
                check_candidate(ov_val, write_target=False)
                if ov_val.lower().endswith((".yaml", ".yml")):
                    self._validate_run_config_yaml_paths(
                        ov_val,
                        base_dir=cfg_resolved.parent,
                        check_candidate=check_candidate,
                        _seen=seen_paths,
                    )

        def _check_nested(node: Any, key_hint: str = "") -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    _check_nested(
                        v,
                        str(k or "").strip().lstrip("-").lower().replace("-", "_"),
                    )
                return
            if isinstance(node, list):
                for item in node:
                    _check_nested(item, key_hint)
                return
            if not isinstance(node, str):
                return
            val = node.strip()
            if not val:
                return
            if key_hint in {"override", "overrides"}:
                _check_yaml_override_item(val)
                return
            if key_hint in {"name", "run_name", "report_basename"}:
                if (
                    "/" in val
                    or "\\" in val
                    or ".." in Path(val).parts
                    or Path(val).is_absolute()
                ):
                    raise ValueError(
                        f"Unsafe {key_hint} value in {cfg_resolved}: {val!r}"
                    )
                return
            is_write = key_hint in self._RUN_CONFIG_WRITE_KEYS
            is_read = key_hint in self._RUN_CONFIG_READ_KEYS
            if not (is_write or is_read or self._is_path_like_value(val)):
                return
            # Relative paths in run_config / data YAML may be resolved against
            # the YAML's `path:` root, the YAML file's parent directory, or cwd.
            cand = Path(val).expanduser()
            targets_to_inspect: list[Path] = []
            if cand.is_absolute():
                check_candidate(val, write_target=is_write)
                targets_to_inspect.append(cand.resolve())
            else:
                parent_target = (cfg_resolved.parent / cand).resolve()
                check_candidate(str(parent_target), write_target=is_write)
                targets_to_inspect.append(parent_target)
                base_target: Path | None = None
                if yaml_base_root is not None and key_hint != "path":
                    base_target = (yaml_base_root / cand).resolve()
                    check_candidate(str(base_target), write_target=is_write)
                    targets_to_inspect.append(base_target)
                if base_dir != cfg_resolved.parent and base_dir != yaml_base_root:
                    cwd_target = (base_dir / cand).resolve()
                    check_candidate(str(cwd_target), write_target=is_write)
                    targets_to_inspect.append(cwd_target)

            if key_hint in {"train", "val", "test"}:
                fallback_base = yaml_base_root or cfg_resolved.parent
                fallback_idx = fallback_base / "logs" / "label_index" / Path(val).name
                if fallback_idx.exists() or fallback_idx.is_symlink():
                    fb_res = fallback_idx.resolve()
                    check_candidate(str(fb_res), write_target=False)
                    if fb_res not in targets_to_inspect:
                        targets_to_inspect.append(fb_res)

            for target_p in targets_to_inspect:
                if key_hint in {"train", "val", "test"}:
                    if target_p.is_file():
                        self._validate_split_manifest_file(
                            target_p,
                            yaml_base_root=yaml_base_root,
                            check_candidate=check_candidate,
                        )
                    elif target_p.is_dir():
                        _check_split_dir_symlinks(target_p)
                if (
                    key_hint in {"data", "config", "cfg", "spec", "run_config"}
                    and target_p.is_file()
                ):
                    self._validate_run_config_yaml_paths(
                        str(target_p),
                        base_dir=base_dir,
                        check_candidate=check_candidate,
                        _seen=seen_paths,
                    )

        _check_nested(payload)
