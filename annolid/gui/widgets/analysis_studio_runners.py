"""Background worker, job preparers, sync runners, and export helpers for AnalysisStudioWidget."""

from __future__ import annotations

import csv
from dataclasses import is_dataclass, replace as dataclass_replace
import io
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.behavior.cohort import (
    compute_observation_transition_permutations,
    compute_observation_transitions,
    write_cohort_comparisons_csv,
    write_transitions_graphviz_dot,
    write_transitions_svg,
)
from annolid.behavior.cohort_reporting import (
    write_behavior_excel_workbook,
    write_cohort_report_bundle,
)
from annolid.behavior.ethogram import write_ethogram_svg, write_time_budget_svg
from annolid.behavior.irr import write_irr_disagreements_csv
from annolid.behavior.qc import write_qc_issues_csv, write_qc_report_json
from annolid.behavior.time_budget import (
    _read_event_rows,
    compute_behavior_cooccurrence,
    compute_behavior_latency,
    compute_binned_time_budget,
    extract_behavior_intervals,
    summarize_intervals,
)
from annolid.services.behavior_analytics import (
    run_behavior_cohort,
    run_behavior_irr,
    run_behavior_qc,
)
from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.services.unified_reporting import UnifiedReportArtifacts

__all__ = [
    "AnalysisStudioRunnersMixin",
    "_CallableWorker",
    "_require_pandas_analytics",
]


def _require_pandas_analytics(feature_label: str) -> None:
    try:
        import pandas  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"{feature_label} requires the 'pandas' analysis runtime. "
            "Install it in your Python environment with: pip install pandas"
        ) from exc


class _CallableWorker(QtCore.QObject):
    """Generic background QObject worker executing a callable off the UI thread."""

    finished = QtCore.Signal(str, object, str)

    def __init__(self, task_name: str, fn: Callable[[], Any]) -> None:
        super().__init__()
        self._task_name = str(task_name)
        self._fn = fn

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self._fn()
            self.finished.emit(self._task_name, result, "")
        except Exception as exc:
            self.finished.emit(self._task_name, None, str(exc))


_ORIG_STUDIO_SYMBOLS: Dict[str, Any] = {
    "_CallableWorker": _CallableWorker,
    "_require_pandas_analytics": _require_pandas_analytics,
}


class AnalysisStudioRunnersMixin:
    """Job preparation, sync/async dispatch, shutdown, and export mixin for AnalysisStudioWidget."""

    def _resolve_studio_symbol(self, name: str, local_value: Any) -> Any:
        return local_value

    # ------------------------------------------------------------------
    # Parameter Extraction Helpers
    # ------------------------------------------------------------------
    def _effective_fps(self) -> Optional[float]:
        val = float(self.fps_spin.value())
        return val if val > 0 else None

    def _effective_px_per_cm(self) -> Optional[float]:
        val = float(self.px_per_cm_spin.value())
        return val if val > 0 else None

    def _effective_calibration_path(self) -> Optional[Path]:
        txt = self.calibration_edit.text().strip()
        return Path(txt).expanduser().resolve() if txt else None

    def _effective_timestamps_path(self) -> Optional[Path]:
        edit = getattr(self, "timestamps_csv_edit", None)
        txt = edit.text().strip() if edit is not None else ""
        return Path(txt).expanduser().resolve() if txt else None

    def _effective_blinding_manifest_path(self) -> Optional[Path]:
        edit = getattr(self, "blinding_manifest_edit", None)
        txt = edit.text().strip() if edit is not None else ""
        return Path(txt).expanduser().resolve() if txt else None

    def _resolve_tracking_input(self) -> Path:
        raw = self.source_edit.text().strip()
        if not raw:
            raise ValueError(
                "Select a video, tracking CSV, or frame JSON directory first."
            )
        p = Path(raw).expanduser().resolve()
        if p.is_file() and p.suffix.lower() != ".csv":
            for suf in ("_tracking.csv", "_tracked.csv"):
                cand = p.parent / f"{p.stem}{suf}"
                if cand.is_file():
                    return cand
            cand_dir = p.with_suffix("")
            if cand_dir.is_dir():
                return cand_dir
        return p

    def _resolve_events_csv_source(self) -> tuple[Path, bool]:
        explicit = self.events_csv_edit.text().strip()
        if explicit:
            p = Path(explicit).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Events CSV not found: {p}")
            return p, False

        # Fallback: export active BehaviorController events from main window on GUI thread
        w = self._owner_window
        beh_ctrl = getattr(w, "behavior_controller", None) if w is not None else None
        if beh_ctrl is not None and getattr(beh_ctrl, "events_count", 0) > 0:
            est = getattr(w, "_estimate_recording_time", None)
            fallback_fn = (lambda evt: est(evt.frame)) if callable(est) else None
            if hasattr(beh_ctrl, "export_detailed_rows"):
                detailed = beh_ctrl.export_detailed_rows(timestamp_fallback=fallback_fn)
                if detailed:
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    cols = [
                        "Trial time",
                        "Recording time",
                        "Subject",
                        "Behavior",
                        "Event",
                        "Modifiers",
                        "Comment",
                    ]
                    writer.writerow(cols)
                    for d_row in detailed:
                        writer.writerow([d_row.get(c, "") for c in cols])
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        prefix="annolid_session_events_",
                        suffix=".csv",
                        encoding="utf-8",
                        newline="",
                        delete=False,
                    ) as tmp_fh:
                        tmp_fh.write(buf.getvalue())
                        tmp_path = Path(tmp_fh.name)
                    return tmp_path, True
            rows = beh_ctrl.export_rows(timestamp_fallback=fallback_fn)
            if rows:
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(
                    ["Trial time", "Recording time", "Subject", "Behavior", "Event"]
                )
                for r in rows:
                    writer.writerow(list(r))
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    prefix="annolid_session_events_",
                    suffix=".csv",
                    encoding="utf-8",
                    newline="",
                    delete=False,
                ) as tmp_fh:
                    tmp_fh.write(buf.getvalue())
                    tmp_path = Path(tmp_fh.name)
                return tmp_path, True

        src_text = self.source_edit.text().strip()
        if src_text:
            sp = Path(src_text).expanduser().resolve()
            stem = sp.name if sp.is_dir() else sp.stem
            for suf in ("_tracking", "_tracked"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
                    break
            parent = sp if sp.is_dir() else sp.parent
            for cand_name in (f"{stem}_events.csv", f"{stem}_behavior_events.csv"):
                cand = parent / cand_name
                if cand.is_file():
                    return cand, False

        raise ValueError(
            "Provide a Behavior Event CSV or record behavior events in the main window."
        )

    def _resolve_events_csv_or_temp(self) -> Path:
        path, _ = self._resolve_events_csv_source()
        return path

    # ------------------------------------------------------------------
    # GUI-Thread Parameter Snapshots & Background-Safe Job Builders
    # ------------------------------------------------------------------
    def _prepare_report_job(self) -> Callable[[], UnifiedReportArtifacts]:
        raw = self.source_edit.text().strip()
        if not raw:
            raise ValueError("Please specify a Source path first.")
        src_path = Path(raw).expanduser().resolve()
        ev_text = self.events_csv_edit.text().strip()
        ev_path = Path(ev_text).expanduser().resolve() if ev_text else None
        z_text = self.zone_file_edit.text().strip()
        zone_path = Path(z_text).expanduser().resolve() if z_text else None
        cal_path = self._effective_calibration_path()
        ts_path = self._effective_timestamps_path()
        blind_path = self._effective_blinding_manifest_path()
        fps_val = self._effective_fps()
        ppc_val = self._effective_px_per_cm()
        title = self.report_title_edit.text().strip() or None
        excl_raw = self.beh_exclude_edit.text().strip()
        exclude_behaviors = [
            x.strip() for x in excl_raw.split(",") if x.strip()
        ] or None
        include_mods = bool(self.beh_include_modifiers_cb.isChecked())
        lat_raw = self.beh_latency_ref_edit.text().strip()
        latency_refs = [x.strip() for x in lat_raw.split(",") if x.strip()] or None
        bin_w = float(self.beh_bin_spin.value())

        def _job() -> UnifiedReportArtifacts:
            from annolid.services.unified_reporting import (
                build_unified_analysis_report,
                is_behavior_events_file,
            )

            if not is_behavior_events_file(src_path):
                require_pandas = self._resolve_studio_symbol(
                    "_require_pandas_analytics", _require_pandas_analytics
                )
                require_pandas("Unified Report generation")

            return build_unified_analysis_report(
                src_path,
                events_csv=ev_path,
                zone_file=zone_path,
                calibration_path=cal_path,
                timestamps_csv=ts_path,
                blinding_manifest=blind_path,
                fps=fps_val,
                px_per_cm=ppc_val,
                title=title,
                include_plots=True,
                exclude_behaviors=exclude_behaviors,
                include_modifiers=include_mods,
                behavior_bin_size=bin_w if bin_w > 0 else None,
                latency_references=latency_refs,
            )

        return _job

    def _resolve_owner_pose_schema_path(self, track_in: Path) -> Optional[Path]:
        """Resolve PoseSchema path on the GUI thread before launching background jobs."""
        from annolid.annotation.pose_schema import find_pose_schema_in_dir

        owner = getattr(self, "_owner_window", None)
        if owner is not None:
            raw_ps = getattr(owner, "pose_schema_path", None)
            if raw_ps:
                p = Path(str(raw_ps)).expanduser()
                if p.is_file():
                    return p
            seq = getattr(owner, "keypoint_sequencer", None)
            if seq is not None and callable(getattr(seq, "schema_path", None)):
                sp = seq.schema_path()
                if sp and Path(sp).is_file():
                    return Path(sp)
        return find_pose_schema_in_dir(track_in, search_parent=True)

    @staticmethod
    def _fallback_gaps_from_track_qc(
        tqc: Any, raw_src: Path, fps_val: Optional[float]
    ) -> Dict[str, Any]:
        """Build a gap-summary dictionary from TrackQCReport when pandas is unavailable."""
        gaps_by_inst: Dict[str, List[Dict[str, Any]]] = {}
        for issue in getattr(tqc, "issues", ()):
            if getattr(issue, "code", "") != "missing_instance_gap":
                continue
            inst_name = issue.instances[0] if issue.instances else ""
            if not inst_name:
                continue
            dur = max(1, int(issue.frame_end) - int(issue.frame_start) + 1)
            gaps_by_inst.setdefault(inst_name, []).append(
                {
                    "start_frame": int(issue.frame_start),
                    "end_frame": int(issue.frame_end),
                    "duration_frames": dur,
                    "duration_seconds": (
                        round(dur / float(fps_val), 4)
                        if fps_val and fps_val > 0
                        else None
                    ),
                }
            )
        inst_rows: List[Dict[str, Any]] = []
        total_events = 0
        for inst in getattr(tqc, "instances", ()):
            igaps = sorted(
                gaps_by_inst.get(inst.instance, []),
                key=lambda g: int(g["start_frame"]),
            )
            total_events += len(igaps)
            longest = max((int(g["duration_frames"]) for g in igaps), default=0)
            inst_rows.append(
                {
                    "instance": inst.instance,
                    "observed_frames": int(inst.observed_frames),
                    "missing_frames": int(inst.missing_frames),
                    "coverage_ratio": round(float(inst.coverage_ratio), 6),
                    "gap_count": len(igaps),
                    "longest_gap_frames": longest,
                    "longest_gap_seconds": (
                        round(longest / float(fps_val), 4)
                        if fps_val and fps_val > 0
                        else None
                    ),
                    "gaps": igaps,
                }
            )
        return {
            "schema": "tracking_gap_report/v1",
            "video_path": str(raw_src),
            "total_frames": int(getattr(tqc, "total_frame_span", 0) or 0),
            "fps": round(float(fps_val), 4) if fps_val and fps_val > 0 else None,
            "total_gap_events": total_events,
            "instances": inst_rows,
        }

    def _prepare_track_qc_job(self) -> Callable[[], Dict[str, Any]]:
        track_in = self._resolve_tracking_input()
        exp = int(self.expected_instances_spin.value())
        fps_val = self._effective_fps()
        raw_src = Path(self.source_edit.text().strip()).expanduser().resolve()
        pose_schema_candidate = self._resolve_owner_pose_schema_path(track_in)
        min_score = float(self.tqc_min_score_spin.value())
        overlap_iou = float(self.tqc_overlap_iou_spin.value())
        max_area_ratio = float(self.tqc_area_ratio_spin.value())
        min_jump_px = float(self.tqc_min_jump_spin.value())
        merge_gap = int(self.tqc_merge_gap_spin.value())

        def _job() -> Dict[str, Any]:
            from annolid.services.track_analytics import run_track_qc

            tqc = run_track_qc(
                track_in,
                pose_schema_path=pose_schema_candidate,
                expected_instances=exp if exp > 0 else None,
                fps=fps_val,
                min_score=min_score,
                overlap_iou_threshold=overlap_iou,
                max_area_ratio=max_area_ratio,
                min_jump_px=min_jump_px,
                bout_merge_gap_frames=merge_gap,
                top_k_review=50,
            )
            try:
                from annolid.postprocessing.tracking_reports import (
                    summarize_tracking_gaps,
                )

                gaps = summarize_tracking_gaps(raw_src, fps=fps_val)
            except ModuleNotFoundError:
                gaps = self._fallback_gaps_from_track_qc(tqc, raw_src, fps_val)
            return {"track_qc": tqc, "gaps": gaps, "track_input": str(track_in)}

        return _job

    def _prepare_kinematics_job(self) -> Callable[[], Any]:
        track_in = self._resolve_tracking_input()
        fps_val = self._effective_fps()
        ppc_val = self._effective_px_per_cm()
        cal_path = self._effective_calibration_path()
        ts_path = self._effective_timestamps_path()
        freeze_thr = float(self.freeze_thresh_spin.value())
        min_freeze_s = float(self.min_freeze_dur_spin.value())

        def _job() -> Any:
            require_pandas = self._resolve_studio_symbol(
                "_require_pandas_analytics", _require_pandas_analytics
            )
            require_pandas("Kinematics & Freezing analysis")
            from annolid.services.kinematics_analytics import run_kinematics_analysis

            return run_kinematics_analysis(
                track_in,
                fps=fps_val,
                px_per_cm=ppc_val,
                calibration=cal_path,
                timestamps=ts_path,
                freeze_speed_threshold=freeze_thr if freeze_thr > 0 else None,
                min_freeze_duration_s=min_freeze_s,
            )

        return _job

    def _prepare_behavior_job(self) -> Callable[[], Dict[str, Any]]:
        ev_path, is_temp = self._resolve_events_csv_source()
        sess_dur = float(self.beh_session_dur_spin.value())
        bin_w = float(self.beh_bin_spin.value())
        excl_raw = self.beh_exclude_edit.text().strip()
        exclude_behaviors = [
            x.strip() for x in excl_raw.split(",") if x.strip()
        ] or None
        use_schema = bool(self.beh_use_project_schema_cb.isChecked())
        strict_schema = bool(self.beh_strict_schema_cb.isChecked())
        include_mods = bool(self.beh_include_modifiers_cb.isChecked())
        latency_raw = self.beh_latency_ref_edit.text().strip()
        latency_refs = [x.strip() for x in latency_raw.split(",") if x.strip()]
        owner_schema = (
            getattr(self._owner_window, "project_schema", None)
            if (use_schema and self._owner_window is not None)
            else None
        )

        def _job() -> Dict[str, Any]:
            try:
                rows = _read_event_rows(ev_path)
                intervals, warnings = extract_behavior_intervals(rows)
                summary = summarize_intervals(
                    intervals,
                    session_duration=sess_dur if sess_dur > 0 else None,
                    exclude_behaviors=exclude_behaviors,
                    include_modifiers=include_mods,
                )
                binned = (
                    compute_binned_time_budget(
                        intervals,
                        bin_w,
                        include_modifiers=include_mods,
                    )
                    if bin_w > 0
                    else []
                )
                latencies = (
                    compute_behavior_latency(intervals, latency_refs)
                    if latency_refs
                    else []
                )
                if latency_refs and not latencies:
                    latencies = compute_behavior_latency(
                        intervals, latency_refs, within_subject=False
                    )
                transitions = compute_observation_transitions(intervals)
                transition_sig = (
                    compute_observation_transition_permutations(
                        intervals, n_permutations=200
                    )
                    if transitions
                    else ()
                )
                cooccurrence = compute_behavior_cooccurrence(intervals)
                qc_report = run_behavior_qc(
                    ev_path,
                    schema=owner_schema,
                    strict_schema=strict_schema,
                )
                return {
                    "raw_rows": rows,
                    "intervals": intervals,
                    "transitions": transitions,
                    "transition_significance": transition_sig,
                    "cooccurrence": cooccurrence,
                    "exclude_behaviors": exclude_behaviors,
                    "include_modifiers": include_mods,
                    "summary": summary,
                    "binned": binned,
                    "latencies": latencies,
                    "warnings": warnings,
                    "qc": qc_report,
                    "used_schema": owner_schema is not None,
                }
            finally:
                if is_temp:
                    ev_path.unlink(missing_ok=True)

        return _job

    def _prepare_irr_job(self) -> Callable[[], Any]:
        csv_paths = [
            Path(self.irr_files_list.item(i).text()).expanduser().resolve()
            for i in range(self.irr_files_list.count())
        ]
        if len(csv_paths) < 2:
            raise ValueError("Add at least 2 rater Behavior Event CSVs.")
        bin_s = float(self.irr_bin_spin.value())
        tol_s = float(self.irr_tol_spin.value())
        pool_subjs = bool(self.irr_pool_chk.isChecked())
        include_mods = bool(self.irr_include_modifiers_cb.isChecked())

        def _job() -> Any:
            return run_behavior_irr(
                csv_paths,
                bin_seconds=bin_s,
                onset_tolerance_seconds=tol_s,
                pool_subjects=pool_subjs,
                include_modifiers=include_mods,
            )

        return _job

    def _prepare_cohort_job(self) -> Callable[[], Any]:
        target_str = self.cohort_manifest_edit.text().strip()
        if not target_str:
            raise ValueError(
                "Select a Cohort Manifest file or Cohort Events directory."
            )
        target = Path(target_str).expanduser().resolve()
        meta_str = self.cohort_meta_edit.text().strip()
        meta_p = Path(meta_str).expanduser().resolve() if meta_str else None
        unit = str(self.cohort_unit_combo.currentData() or "recording")

        def _job() -> Any:
            if target.is_dir():
                return run_behavior_cohort(
                    events_csvs=[target],
                    metadata_csv=meta_p,
                    analysis_unit=unit,
                    transition_permutations=200,
                )
            return run_behavior_cohort(
                manifest_path=target,
                metadata_csv=meta_p,
                analysis_unit=unit,
                transition_permutations=200,
            )

        return _job

    @staticmethod
    def _resolve_tracking_csv_from_candidate(candidate: Path) -> Path:
        """Resolve a tracking CSV path from a CSV file, video file, or directory."""
        if candidate.is_file() and candidate.suffix.lower() == ".csv":
            return candidate
        if candidate.is_dir():
            cands: list[Path] = []
            for pattern in ("*tracking*.csv", "*tracked*.csv"):
                cands.extend(sorted(candidate.glob(pattern)))
            seen: set[Path] = set()
            for cand in cands:
                if cand not in seen and cand.is_file():
                    seen.add(cand)
                    return cand
            raise ValueError(
                f"No tracking CSV (*tracking*.csv or *tracked*.csv) found in directory: {candidate}"
            )
        if candidate.is_file():
            for suf in ("_tracking.csv", "_tracked.csv"):
                direct = candidate.parent / f"{candidate.stem}{suf}"
                if direct.is_file():
                    return direct
            cand_dir = candidate.with_suffix("")
            cands = []
            for pattern in ("*tracking*.csv", "*tracked*.csv"):
                if cand_dir.is_dir():
                    cands.extend(sorted(cand_dir.glob(pattern)))
                cands.extend(
                    sorted(candidate.parent.glob(f"{candidate.stem}{pattern}"))
                )
            for cand in cands:
                if cand.is_file():
                    return cand
            raise ValueError(
                f"No tracking CSV (*tracking*.csv or *tracked*.csv) found for {candidate.name}. "
                "Select a tracking CSV or run tracking first."
            )
        raise ValueError(f"Tracking CSV not found: {candidate}")

    def _prepare_social_hierarchy_job(self) -> Callable[[], Dict[str, Any]]:
        inter_raw = self.hier_interactions_edit.text().strip()
        from_tracking = bool(self.hier_from_tracking_cb.isChecked())
        stab_raw = self.hier_stability_edit.text().strip()
        conf_raw = (
            self.hier_confounds_edit.text().strip()
            if getattr(self, "hier_confounds_edit", None) is not None
            else ""
        )
        source_raw = self.source_edit.text().strip()
        if (
            not inter_raw
            and not (from_tracking and source_raw)
            and not stab_raw
            and not conf_raw
        ):
            raise ValueError(
                "Specify an Interactions CSV (or enable From Tracking CSV), a Multi-Assay Stability CSV, and/or a Confounds JSON."
            )
        inter_path: Optional[Path] = None
        if from_tracking:
            if inter_raw:
                inter_path = self._resolve_tracking_csv_from_candidate(
                    Path(inter_raw).expanduser().resolve()
                )
            elif source_raw:
                inter_path = self._resolve_tracking_csv_from_candidate(
                    self._resolve_tracking_input()
                )
        elif inter_raw:
            inter_path = Path(inter_raw).expanduser().resolve()
        stab_path = Path(stab_raw).expanduser().resolve() if stab_raw else None
        conf_path = Path(conf_raw).expanduser().resolve() if conf_raw else None
        beh_raw = self.hier_behaviors_edit.text().strip()
        behaviors = [b.strip() for b in beh_raw.split(",") if b.strip()] or None
        fps_val = self._effective_fps() or 30.0
        ppc_val = self._effective_px_per_cm()
        higher_dom = bool(self.hier_higher_dom_cb.isChecked())

        def _job() -> Dict[str, Any]:
            import json as _json

            from annolid.behavior.social_hierarchy import (
                analyze_multi_assay_hierarchy_stability,
                analyze_social_hierarchy,
                audit_competition_confounds,
                extract_directed_social_interactions_from_tracking,
                load_assay_rankings_csv,
                load_interactions_csv,
            )

            out: Dict[str, Any] = {
                "hierarchy": None,
                "stability": None,
                "confounds": None,
            }
            if inter_path is not None:
                if from_tracking:
                    events = extract_directed_social_interactions_from_tracking(
                        inter_path, fps=fps_val, px_per_cm=ppc_val
                    )
                    if behaviors:
                        bset = {b.lower() for b in behaviors}
                        events = [ev for ev in events if ev.behavior.lower() in bset]
                else:
                    events = load_interactions_csv(inter_path, behaviors=behaviors)
                out["hierarchy"] = analyze_social_hierarchy(events)
            if stab_path is not None:
                rankings = load_assay_rankings_csv(stab_path)
                out["stability"] = analyze_multi_assay_hierarchy_stability(
                    rankings, higher_is_more_dominant=higher_dom
                )
            if conf_path is not None:
                raw_conf = _json.loads(conf_path.read_text(encoding="utf-8"))
                stranger_raw = raw_conf.get("stranger_win_loss_counts")
                stranger_counts = (
                    {
                        str(k): (int(v[0]), int(v[1]))
                        for k, v in stranger_raw.items()
                        if isinstance(v, (list, tuple)) and len(v) >= 2
                    }
                    if isinstance(stranger_raw, dict)
                    else None
                )
                subj_ranks = raw_conf.get("subject_ranks")
                if subj_ranks is None and out["hierarchy"] is not None:
                    subj_ranks = {
                        row.subject: float(row.rank)
                        for row in out["hierarchy"].individuals
                    }
                out["confounds"] = audit_competition_confounds(
                    left_entry_wins=raw_conf.get("left_entry_wins"),
                    total_side_trials=raw_conf.get("total_side_trials"),
                    winner_training_latencies_s=raw_conf.get(
                        "winner_training_latencies_s"
                    ),
                    loser_training_latencies_s=raw_conf.get(
                        "loser_training_latencies_s"
                    ),
                    solo_training_latencies_s=raw_conf.get("solo_training_latencies_s"),
                    competition_latencies_s=raw_conf.get("competition_latencies_s"),
                    subject_weights_g=raw_conf.get("subject_weights_g"),
                    subject_ranks=subj_ranks,
                    stranger_win_loss_counts=stranger_counts,
                    alpha=float(raw_conf.get("alpha", 0.05)),
                )
            return out

        return _job

    def _compute_report_job(self) -> UnifiedReportArtifacts:
        return self._prepare_report_job()()

    def _compute_track_qc_job(self) -> Dict[str, Any]:
        return self._prepare_track_qc_job()()

    def _compute_kinematics_job(self) -> Any:
        return self._prepare_kinematics_job()()

    def _compute_behavior_job(self) -> Dict[str, Any]:
        return self._prepare_behavior_job()()

    def _compute_irr_job(self) -> Any:
        return self._prepare_irr_job()()

    def _compute_cohort_job(self) -> Any:
        return self._prepare_cohort_job()()

    def _compute_social_hierarchy_job(self) -> Dict[str, Any]:
        return self._prepare_social_hierarchy_job()()

    # Direct synchronous entrypoints for deterministic tests & callers
    def run_unified_report_sync(self) -> UnifiedReportArtifacts:
        res = self._compute_report_job()
        self._apply_task_result("report", res)
        return res

    def run_track_qc_sync(self) -> Dict[str, Any]:
        res = self._compute_track_qc_job()
        self._apply_task_result("track_qc", res)
        return res

    def run_kinematics_sync(self) -> Any:
        res = self._compute_kinematics_job()
        self._apply_task_result("kinematics", res)
        return res

    def run_behavior_sync(self) -> Dict[str, Any]:
        res = self._compute_behavior_job()
        self._apply_task_result("behavior", res)
        return res

    def run_irr_sync(self) -> Any:
        res = self._compute_irr_job()
        self._apply_task_result("irr", res)
        return res

    def run_cohort_sync(self) -> Any:
        res = self._compute_cohort_job()
        self._apply_task_result("cohort", res)
        return res

    def run_social_hierarchy_sync(self) -> Dict[str, Any]:
        res = self._compute_social_hierarchy_job()
        self._apply_task_result("social_hierarchy", res)
        return res

    # ------------------------------------------------------------------
    # Async Worker Dispatch & Shutdown
    # ------------------------------------------------------------------
    def _dispatch_task(
        self,
        task_name: str,
        fn: Callable[[], Any],
        *,
        is_preparer: bool = False,
    ) -> None:
        if self._active_thread is not None:
            self.status_label.setText("Another analysis task is currently running…")
            return

        if is_preparer:
            try:
                job_fn = fn()
            except Exception as exc:
                self.status_label.setText(f"{task_name} failed: {exc}")
                if self.isVisible():
                    QtWidgets.QMessageBox.warning(
                        self, "Analysis Error", f"{task_name} failed:\n\n{exc}"
                    )
                return
        else:
            job_fn = fn

        if not self.isVisible():
            try:
                result = job_fn()
                self._apply_task_result(task_name, result)
            except Exception as exc:
                self.status_label.setText(f"{task_name} failed: {exc}")
            return

        from annolid.gui.qt_threads import (
            anchor_thread,
            configure_worker_thread_stack,
        )

        self._shutting_down = False
        self.busy_bar.setVisible(True)
        self.status_label.setText(f"Running {task_name} in background…")
        worker_cls = self._resolve_studio_symbol("_CallableWorker", _CallableWorker)
        thread = configure_worker_thread_stack(QtCore.QThread())
        worker = worker_cls(task_name, job_fn)
        worker.moveToThread(thread)
        anchor_thread(thread, worker)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_worker_finished)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.finished.connect(self._clear_worker)
        self._active_thread = thread
        self._active_worker = worker
        thread.start()

    def _clear_worker(self) -> None:
        self._active_thread = None
        self._active_worker = None

    def shutdown(self, wait_ms: int = 5000) -> None:
        """Disconnect and wait for any active background worker thread before close."""
        from annolid.gui.qt_threads import retire_thread

        self._shutting_down = True
        worker = self._active_worker
        thread = self._active_thread
        self._active_thread = None
        self._active_worker = None
        if worker is not None:
            try:
                worker.finished.disconnect(self._on_worker_finished)
            except (RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed disconnecting AnalysisStudio worker finished signal: %s",
                    exc,
                )
        if thread is not None:
            try:
                thread.finished.disconnect(self._clear_worker)
            except (RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed disconnecting AnalysisStudio thread finished signal: %s",
                    exc,
                )
            retire_thread(
                thread, worker, wait_ms=max(0, int(wait_ms)), delete_later=True
            )

    # ------------------------------------------------------------------
    # Export & Open Helpers
    # ------------------------------------------------------------------
    def _export_track_qc_bundle(
        self, output_dir: Optional[Path | str] = None
    ) -> Optional[Dict[str, Path]]:
        res = self._last_track_qc_result
        if not res:
            return None
        tqc = res["track_qc"]
        if output_dir is None or isinstance(output_dir, bool):
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "Select Output Folder for Track QC Report",
                str(Path(self.source_edit.text().strip() or Path.cwd()).parent),
            )
            if not chosen:
                return None
            out_dir = Path(chosen)
        else:
            out_dir = Path(output_dir)

        from annolid.postprocessing.track_qc import (
            write_review_queue_csv,
            write_track_qc_issues_csv,
            write_track_qc_report_json,
        )

        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            json_path = write_track_qc_report_json(
                tqc, out_dir / "track_qc_report.json"
            )
            issues_path = write_track_qc_issues_csv(
                tqc.issues, out_dir / "track_qc_issues.csv"
            )
            queue_path = write_review_queue_csv(
                tqc.review_queue, out_dir / "track_qc_review_queue.csv"
            )
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self, "Export Failed", f"Could not export Track QC report:\n{exc}"
            )
            return None
        self.status_label.setText(f"Track QC bundle exported to {out_dir}")
        return {
            "json": json_path,
            "issues_csv": issues_path,
            "review_queue_csv": queue_path,
        }

    def _export_behavior_qc_report(
        self, output_dir: Optional[Path | str] = None
    ) -> Optional[Dict[str, Path]]:
        if not self._last_behavior_result:
            return None
        qc = self._last_behavior_result.get("qc")
        if qc is None:
            return None
        if output_dir is None or isinstance(output_dir, bool):
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "Select Output Folder for Ethogram QC Report",
                str(Path(self.events_csv_edit.text().strip() or Path.cwd()).parent),
            )
            if not chosen:
                return None
            out_dir = Path(chosen)
        else:
            out_dir = Path(output_dir)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            json_path = out_dir / "behavior_qc_report.json"
            csv_path = out_dir / "behavior_qc_issues.csv"
            write_qc_report_json(qc, json_path)
            write_qc_issues_csv(qc, csv_path)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self, "Export Failed", f"Could not export Ethogram QC report:\n{exc}"
            )
            return None
        self.status_label.setText(f"Ethogram QC report exported to {out_dir}")
        return {"json": json_path, "csv": csv_path}

    def _open_report_html(self) -> None:
        if (
            self._last_report_artifacts
            and self._last_report_artifacts.html_path.is_file()
        ):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(self._last_report_artifacts.html_path))
            )

    def _open_report_md(self) -> None:
        if (
            self._last_report_artifacts
            and self._last_report_artifacts.markdown_path.is_file()
        ):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(
                    str(self._last_report_artifacts.markdown_path)
                )
            )

    def _open_report_folder(self) -> None:
        if (
            self._last_report_artifacts
            and self._last_report_artifacts.output_dir.is_dir()
        ):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(self._last_report_artifacts.output_dir))
            )

    def _export_kinematics_events_csv(self) -> None:
        if self._last_kinematics_report is None:
            return
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Kinematics Bouts as Behavior Events CSV",
            "kinematics_events.csv",
            "CSV Files (*.csv)",
        )
        if chosen:
            require_pandas = self._resolve_studio_symbol(
                "_require_pandas_analytics", _require_pandas_analytics
            )
            require_pandas("Kinematics events export")
            from annolid.postprocessing.kinematics_stats import (
                write_kinematics_events_csv,
            )

            write_kinematics_events_csv(self._last_kinematics_report, Path(chosen))
            self.status_label.setText(f"Exported kinematics bouts to {chosen}")

    def _export_irr_disagreements_csv(self) -> None:
        if self._last_irr_report is None:
            return
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export IRR Disagreement Bouts CSV",
            "irr_disagreements.csv",
            "CSV Files (*.csv)",
        )
        if chosen:
            write_irr_disagreements_csv(
                self._last_irr_report.disagreements, Path(chosen)
            )
            self.status_label.setText(f"Exported IRR disagreements to {chosen}")

    def _cohort_report_with_selected_posthoc(self, report: Any) -> Any:
        """Return a cohort report copy whose per-comparison post-hoc tuples match ``_last_cohort_posthoc``."""
        if not is_dataclass(report) or not hasattr(report, "comparisons"):
            return report
        posthoc_rows = list(getattr(self, "_last_cohort_posthoc", None) or [])
        by_beh_tukey: Dict[str, List[Dict[str, Any]]] = {}
        by_beh_dunn: Dict[str, List[Dict[str, Any]]] = {}
        for rec in posthoc_rows:
            if not isinstance(rec, dict):
                continue
            beh = str(rec.get("behavior") or "")
            if not beh:
                continue
            item = {k: v for k, v in rec.items() if k not in {"behavior", "method"}}
            method_hint = str(rec.get("method") or rec.get("test") or "").lower()
            if "tukey" in method_hint:
                by_beh_tukey.setdefault(beh, []).append(item)
            else:
                by_beh_dunn.setdefault(beh, []).append(item)
        updated_comparisons = []
        for comp in report.comparisons:
            if is_dataclass(comp):
                beh = str(getattr(comp, "behavior", ""))
                updated_comparisons.append(
                    dataclass_replace(
                        comp,
                        tukey_posthoc=tuple(by_beh_tukey.get(beh, ())),
                        dunn_posthoc=tuple(by_beh_dunn.get(beh, ())),
                    )
                )
            else:
                updated_comparisons.append(comp)
        return dataclass_replace(report, comparisons=tuple(updated_comparisons))

    def _write_cohort_posthoc_csv(self, output_path: Path) -> Optional[Path]:
        posthoc_rows = list(getattr(self, "_last_cohort_posthoc", None) or [])
        if not posthoc_rows:
            return None
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "Behavior",
                "Method",
                "Test",
                "GroupA",
                "GroupB",
                "Diff",
                "SE",
                "Stat",
                "PRaw",
                "PAdj",
                "EffectSize",
                "Significant",
            ]
        )
        for rec in posthoc_rows:
            p_adj = rec.get("p_adj")
            sig_str = (
                "true"
                if (isinstance(p_adj, (int, float)) and float(p_adj) < 0.05)
                else "false"
            )
            eff = rec.get("effect_size")
            writer.writerow(
                [
                    rec.get("behavior", ""),
                    rec.get("method", ""),
                    rec.get("test", ""),
                    rec.get("group_a", ""),
                    rec.get("group_b", ""),
                    rec.get("diff", ""),
                    rec.get("se", ""),
                    rec.get("stat", ""),
                    rec.get("p_raw", ""),
                    p_adj if p_adj is not None else "",
                    eff if eff is not None else "",
                    sig_str,
                ]
            )
        atomic_write_text(output_path, buf.getvalue(), encoding="utf-8")
        return output_path

    def _export_cohort_comparisons_csv(
        self, output_path: Optional[Path | str] = None
    ) -> Optional[Path]:
        if self._last_cohort_report is None:
            return None
        if output_path is None or isinstance(output_path, bool):
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export Cohort Inferential Comparisons CSV",
                "cohort_comparisons.csv",
                "CSV Files (*.csv)",
            )
            if not chosen:
                return None
            out = Path(chosen)
        else:
            out = Path(output_path)
        write_cohort_comparisons_csv(self._last_cohort_report.comparisons, out)
        posthoc_out = self._write_cohort_posthoc_csv(
            out.with_name(f"{out.stem}_posthoc.csv")
        )
        if posthoc_out is not None:
            self.status_label.setText(
                f"Exported cohort comparisons to {out} (+ post-hoc CSV {posthoc_out.name})"
            )
        else:
            self.status_label.setText(f"Exported cohort comparisons to {out}")
        return out

    def _export_cohort_synthetic_budget_csv(
        self, output_path: Optional[Path | str] = None
    ) -> Optional[Path]:
        """Export a BORIS-style wide Synthetic Time Budget CSV from the cohort report."""
        report = self._last_cohort_report
        if report is None or not getattr(report, "subject_rows", None):
            return None
        if output_path is None or isinstance(output_path, bool):
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export BORIS Synthetic Time Budget CSV",
                "cohort_synthetic_time_budget.csv",
                "CSV Files (*.csv);;TSV Files (*.tsv)",
            )
            if not chosen:
                return None
            out = Path(chosen)
        else:
            out = Path(output_path)

        behaviors = sorted({r.behavior for r in report.subject_rows if r.behavior})
        meta_keys: List[str] = []
        for r in report.subject_rows:
            for k in (r.metadata or {}).keys():
                if k != "group" and k not in meta_keys:
                    meta_keys.append(k)

        grouped: Dict[tuple[str, str], Dict[str, Any]] = {}
        for r in report.subject_rows:
            key = (r.recording_id, r.subject)
            entry = grouped.setdefault(
                key,
                {
                    "group": r.group,
                    "metadata": dict(r.metadata or {}),
                    "metrics": {},
                },
            )
            entry["metrics"][r.behavior] = (
                int(r.occurrences),
                float(r.total_duration_s),
                float(r.percent_of_session),
            )

        headers = ["Observation id", "Subject", "group", *meta_keys]
        for b in behaviors:
            headers.extend(
                [f"{b}: occurrences", f"{b}: total duration (s)", f"{b}: % of session"]
            )

        delim = "\t" if out.suffix.lower() == ".tsv" else ","
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter=delim)
        writer.writerow(headers)
        for (obs_id, subj), info in sorted(grouped.items()):
            rec: List[Any] = [
                obs_id,
                subj,
                info["group"],
                *[info["metadata"].get(k, "") for k in meta_keys],
            ]
            for b in behaviors:
                occ, dur, pct = info["metrics"].get(b, (0, 0.0, 0.0))
                rec.extend([occ, round(dur, 6), round(pct, 4)])
            writer.writerow(rec)

        atomic_write_text(out, buf.getvalue(), encoding="utf-8")
        self.status_label.setText(f"Exported synthetic time budget to {out}")
        return out

    def _export_behavior_ecosystem_formats(
        self,
        output_path: Optional[Path | str] = None,
        *,
        selected_filter: str = "",
    ) -> Optional[Path]:
        """Export behavior events in BORIS ecosystem formats (Binary, Sequences, TextGrid, SRT, SDIS)."""
        if not self._last_behavior_result:
            return None
        raw_rows = self._last_behavior_result.get("raw_rows") or []
        if not raw_rows:
            return None

        sel_filter = selected_filter
        if output_path is None or isinstance(output_path, bool):
            chosen, sel_filter = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export Behavior Events (BORIS Ecosystem Format)",
                "behavior_binary_table.csv",
                (
                    "BORIS Binary Table CSV (*.csv);;"
                    "Behavioral Sequences TXT (*.txt);;"
                    "Praat TextGrid (*.TextGrid);;"
                    "SubRip Subtitles (*.srt);;"
                    "SDIS Timed (*.sds)"
                ),
            )
            if not chosen:
                return None
            out = Path(chosen)
        else:
            out = Path(output_path)

        from annolid.behavior.boris_io import (
            write_behavioral_sequences,
            write_boris_binary_table_csv,
            write_events_srt,
            write_praat_textgrid,
            write_sdis,
        )

        include_mods = bool(self._last_behavior_result.get("include_modifiers", False))
        schema = (
            getattr(self._owner_window, "project_schema", None)
            if self._owner_window is not None
            else None
        )
        ext = out.suffix.lower()
        if ext == ".textgrid" or "TextGrid" in sel_filter:
            if ext != ".textgrid":
                out = out.with_suffix(".TextGrid")
            write_praat_textgrid(raw_rows, out, include_modifiers=include_mods)
        elif ext == ".srt" or "SubRip" in sel_filter:
            if ext != ".srt":
                out = out.with_suffix(".srt")
            write_events_srt(raw_rows, out)
        elif ext == ".sds" or "SDIS" in sel_filter:
            if ext != ".sds":
                out = out.with_suffix(".sds")
            write_sdis(raw_rows, out)
        elif ext == ".txt" or "Sequences" in sel_filter:
            if ext != ".txt":
                out = out.with_suffix(".txt")
            write_behavioral_sequences(raw_rows, out, include_modifiers=include_mods)
        else:
            if ext not in {".csv", ".tsv"}:
                out = out.with_suffix(".csv")
            bin_w = float(self.beh_bin_spin.value())
            schema_behaviors = (
                [b.code for b in schema.behaviors if b.code]
                if (schema is not None and not include_mods)
                else None
            )
            write_boris_binary_table_csv(
                raw_rows,
                out,
                time_bin_s=bin_w if bin_w > 0 else 1.0,
                behaviors=schema_behaviors,
                include_modifiers=include_mods,
            )
        self.status_label.setText(f"Exported behavior events to {out}")
        return out

    def _export_behavior_ethogram_svg(self) -> None:
        if not self._last_behavior_result:
            return
        intervals = self._last_behavior_result.get("intervals") or []
        if not intervals:
            return
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Ethogram Plot SVG",
            "ethogram.svg",
            "SVG Vector Graphics (*.svg)",
        )
        if not chosen:
            return
        schema = (
            getattr(self._owner_window, "project_schema", None)
            if self._owner_window is not None
            else None
        )
        write_ethogram_svg(
            intervals,
            Path(chosen),
            schema=schema,
            exclude_behaviors=self._last_behavior_result.get("exclude_behaviors"),
        )
        self.status_label.setText(f"Exported ethogram SVG to {chosen}")

    def _export_behavior_time_budget_svg(
        self, output_path: Optional[Path | str] = None
    ) -> Optional[Path]:
        if not self._last_behavior_result:
            return None
        summary = self._last_behavior_result.get("summary") or []
        if not summary:
            return None
        if output_path is None or isinstance(output_path, bool):
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export Time Budget Plot SVG",
                "time_budget.svg",
                "SVG Vector Graphics (*.svg)",
            )
            if not chosen:
                return None
            out = Path(chosen)
        else:
            out = Path(output_path)
        schema = (
            getattr(self._owner_window, "project_schema", None)
            if self._owner_window is not None
            else None
        )
        write_time_budget_svg(summary, out, schema=schema)
        self.status_label.setText(f"Exported time-budget SVG to {out}")
        return out

    def _export_behavior_xlsx_workbook(
        self, output_path: Optional[Path | str] = None
    ) -> Optional[Path]:
        if not self._last_behavior_result:
            return None
        if output_path is None or isinstance(output_path, bool):
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export Behavior Analysis Excel Workbook",
                "behavior_analysis.xlsx",
                "Excel Workbook (*.xlsx)",
            )
            if not chosen:
                return None
            out = Path(chosen)
        else:
            out = Path(output_path)
        if out.suffix.lower() != ".xlsx":
            out = out.with_suffix(".xlsx")
        res = self._last_behavior_result
        write_behavior_excel_workbook(
            out,
            time_budget_rows=res.get("summary") or None,
            binned_rows=res.get("binned") or None,
            latency_rows=res.get("latencies") or None,
            cooccurrence_rows=res.get("cooccurrence") or None,
            transition_edges=res.get("transitions") or None,
            transition_significance=res.get("transition_significance") or None,
            events_rows=res.get("raw_rows") or None,
        )
        self.status_label.setText(f"Exported Excel workbook to {out}")
        return out

    def _export_cohort_report_bundle(
        self, output_dir: Optional[Path | str] = None
    ) -> Optional[Dict[str, Path]]:
        report = self._last_cohort_report
        if report is None:
            return None
        if output_dir is None or isinstance(output_dir, bool):
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "Select Output Folder for Cohort HTML / Markdown Report",
                str(
                    Path(self.cohort_manifest_edit.text().strip() or Path.cwd()).parent
                ),
            )
            if not chosen:
                return None
            out_dir = Path(chosen)
        else:
            out_dir = Path(output_dir)
        export_report = self._cohort_report_with_selected_posthoc(report)
        artifacts = write_cohort_report_bundle(
            export_report,
            out_dir,
            write_xlsx=True,
        )
        posthoc_csv = self._write_cohort_posthoc_csv(out_dir / "cohort_posthoc.csv")
        if posthoc_csv is not None:
            artifacts["posthoc_csv"] = posthoc_csv
        self.status_label.setText(f"Exported cohort report bundle to {out_dir}")
        return artifacts

    def _export_cohort_xlsx_workbook(
        self, output_path: Optional[Path | str] = None
    ) -> Optional[Path]:
        report = self._last_cohort_report
        if report is None:
            return None
        if output_path is None or isinstance(output_path, bool):
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export Cohort Excel Workbook",
                "cohort_analysis.xlsx",
                "Excel Workbook (*.xlsx)",
            )
            if not chosen:
                return None
            out = Path(chosen)
        else:
            out = Path(output_path)
        if out.suffix.lower() != ".xlsx":
            out = out.with_suffix(".xlsx")
        export_report = self._cohort_report_with_selected_posthoc(report)
        write_behavior_excel_workbook(out, cohort_report=export_report)
        self.status_label.setText(f"Exported cohort Excel workbook to {out}")
        return out

    def _export_behavior_transitions(self) -> None:
        if not self._last_behavior_result:
            return
        edges = self._last_behavior_result.get("transitions") or []
        if not edges:
            return
        chosen, sel_filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Behavioral Transition Diagram",
            "transitions.svg",
            "SVG Flow Diagram (*.svg);;Graphviz DOT Script (*.dot)",
        )
        if not chosen:
            return
        out = Path(chosen)
        sig_rows = self._last_behavior_result.get("transition_significance") or None
        if out.suffix.lower() == ".dot" or "DOT" in sel_filter:
            if out.suffix.lower() != ".dot":
                out = out.with_suffix(".dot")
            write_transitions_graphviz_dot(edges, out, significance_rows=sig_rows)
        else:
            if out.suffix.lower() != ".svg":
                out = out.with_suffix(".svg")
            write_transitions_svg(edges, out, significance_rows=sig_rows)
        self.status_label.setText(f"Exported behavioral transitions to {out}")

    def _export_social_hierarchy_bundle(
        self, output_dir: Optional[Path | str] = None
    ) -> Optional[Dict[str, str]]:
        res = self._last_hierarchy_result
        if not res:
            return None
        hier = res.get("hierarchy")
        stab = res.get("stability")
        conf = res.get("confounds")
        if hier is None and stab is None and conf is None:
            return None
        if output_dir is None or isinstance(output_dir, bool):
            default_parent = (
                self.hier_interactions_edit.text().strip()
                or self.hier_stability_edit.text().strip()
                or str(Path.cwd())
            )
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "Select Output Folder for Social Hierarchy & Stability Bundle",
                str(Path(default_parent).parent),
            )
            if not chosen:
                return None
            out_dir = Path(chosen)
        else:
            out_dir = Path(output_dir)

        from annolid.behavior.social_hierarchy import (
            render_rank_stability_heatmap_svg,
            write_social_hierarchy_report,
        )
        from annolid.utils.atomic_io import atomic_write_json

        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            written: Dict[str, str] = {}
            if hier is not None:
                written.update(write_social_hierarchy_report(hier, out_dir))
            if stab is not None:
                stab_json = out_dir / "social_hierarchy_stability.json"
                stab_svg = out_dir / "social_hierarchy_stability_heatmap.svg"
                atomic_write_json(stab_json, stab.to_dict())
                atomic_write_text(
                    stab_svg, render_rank_stability_heatmap_svg(stab), encoding="utf-8"
                )
                written["stability_json"] = str(stab_json)
                written["stability_heatmap_svg"] = str(stab_svg)
            if conf is not None:
                conf_json = out_dir / "social_hierarchy_confounds.json"
                atomic_write_json(conf_json, conf.to_dict())
                written["confounds_json"] = str(conf_json)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Export Failed",
                f"Could not export social hierarchy bundle:\n{exc}",
            )
            return None
        self.status_label.setText(f"Exported social hierarchy bundle to {out_dir}")
        return written
