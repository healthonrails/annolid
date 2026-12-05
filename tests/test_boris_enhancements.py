"""Regression tests for BORIS-inspired exports, analytics, CLI, and GUI upgrades."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtWidgets

from annolid.behavior.boris_io import (
    BorisObservation,
    build_boris_binary_table,
    build_synthetic_time_budget,
    export_behavioral_sequences,
    export_events_srt,
    export_praat_textgrid,
    export_sdis,
    load_boris_observation_from_csv,
    read_praat_textgrid,
    write_behavioral_sequences,
    write_boris_binary_table_csv,
    write_events_srt,
    write_praat_textgrid,
    write_sdis,
    write_synthetic_time_budget_csv,
)
from annolid.behavior.event_utils import read_parsed_event_rows
from annolid.behavior.irr import (
    compute_irr,
    compute_needleman_wunsch_similarity,
    format_irr_report_table,
)
from annolid.behavior.project_schema import (
    BehaviorDefinition,
    IndependentVariableDefinition,
    ModifierDefinition,
    ProjectSchema,
    SubjectDefinition,
)
from annolid.behavior.qc import (
    find_replace_events,
    repair_unpaired_state_events,
    shift_event_timestamps,
    validate_behavior_events,
)
from annolid.behavior.time_budget import (
    compute_behavior_latency,
    compute_binned_time_budget,
    extract_behavior_intervals,
    format_latency_table,
    summarize_intervals,
    write_latency_csv,
    write_time_budget_csv,
)
from annolid.engine.cli import main as cli_main
from annolid.gui.behavior_controller import BehaviorController
from annolid.gui.controllers.flags import FlagsController
from annolid.gui.mixins.behavior_interaction_mixin import BehaviorInteractionMixin
from annolid.gui.mixins.schema_behavior_loader_mixin import SchemaBehaviorLoaderMixin
from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog
from annolid.gui.widgets.behavior_controls import BehaviorControlsWidget
from annolid.gui.widgets.behavior_log import BehaviorEventLogWidget
from annolid.gui.widgets.flags import FlagTableWidget
from annolid.gui.widgets.timeline_panel import TimelinePanel
from annolid.gui.widgets.video_slider import VideoSlider
from annolid.infrastructure import AnnotationStore
from annolid.services.time_budget import compute_behavior_time_budget_report

_APP = None


def _ensure_qapp() -> QtWidgets.QApplication:
    global _APP
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    _APP = app
    return _APP


def _write_events_csv(
    path: Path,
    rows: list[tuple[float, str, str, str, str, str]],
) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["Recording time", "Subject", "Behavior", "Event", "Modifiers", "Comment"]
        )
        for t, s, b, e, m, c in rows:
            w.writerow([f"{t:.3f}", s, b, e, m, c])
    return path


def _sample_events() -> list[dict[str, object]]:
    return [
        {
            "Recording time": 1.0,
            "Subject": "resident",
            "Behavior": "tone_cue",
            "Event": "point",
            "Modifiers": "",
            "Comment": "trial 1",
        },
        {
            "Recording time": 2.0,
            "Subject": "resident",
            "Behavior": "attack",
            "Event": "state start",
            "Modifiers": "flank|severe",
            "Comment": "fast lunge",
        },
        {
            "Recording time": 5.0,
            "Subject": "resident",
            "Behavior": "attack",
            "Event": "state stop",
            "Modifiers": "flank|severe",
            "Comment": "",
        },
        {
            "Recording time": 6.0,
            "Subject": "resident",
            "Behavior": "attack",
            "Event": "state start",
            "Modifiers": "dorsum",
            "Comment": "",
        },
        {
            "Recording time": 8.0,
            "Subject": "resident",
            "Behavior": "attack",
            "Event": "state stop",
            "Modifiers": "dorsum",
            "Comment": "",
        },
        {
            "Recording time": 8.5,
            "Subject": "resident",
            "Behavior": "bite",
            "Event": "point",
            "Modifiers": "neck",
            "Comment": "quick nip",
        },
        {
            "Recording time": 9.0,
            "Subject": "resident",
            "Behavior": "tone_cue",
            "Event": "point",
            "Modifiers": "",
            "Comment": "trial 2",
        },
        {
            "Recording time": 10.5,
            "Subject": "resident",
            "Behavior": "groom",
            "Event": "state start",
            "Modifiers": "",
            "Comment": "",
        },
        {
            "Recording time": 12.5,
            "Subject": "resident",
            "Behavior": "groom",
            "Event": "state stop",
            "Modifiers": "",
            "Comment": "",
        },
    ]


# ---------------------------------------------------------------------------
# 1. BORIS Ecosystem Exports & Praat TextGrid Round-Trip
# ---------------------------------------------------------------------------


def test_boris_binary_table_and_sequences_exports(tmp_path: Path) -> None:
    events = _sample_events()

    headers, rows = build_boris_binary_table(events, time_bin_s=1.0)
    assert headers[:2] == ["Subject", "Time (s)"]
    assert "attack" in headers
    assert "bite" in headers
    assert len(rows) >= 12
    attack_col = headers.index("attack")
    bite_col = headers.index("bite")
    # attack active in [2, 5) and [6, 8)
    by_time = {float(r[1]): r for r in rows if r[0] == "resident"}
    assert by_time[2.0][attack_col] == 1
    assert by_time[5.0][attack_col] == 0
    assert by_time[6.0][attack_col] == 1
    assert by_time[8.0][bite_col] == 1

    # Modifier-stratified binary table
    mod_headers, _ = build_boris_binary_table(
        events, time_bin_s=1.0, include_modifiers=True
    )
    assert any("flank|severe" in h for h in mod_headers)
    assert any("dorsum" in h for h in mod_headers)

    bin_csv = write_boris_binary_table_csv(
        events, tmp_path / "binary.csv", time_bin_s=1.0
    )
    assert bin_csv.is_file()
    assert "Subject,Time (s)" in bin_csv.read_text(encoding="utf-8").splitlines()[0]

    # Behavioral sequences (Behatrix format)
    seqs = export_behavioral_sequences(events, collapse_consecutive=True)
    assert seqs["resident"] == ["tone_cue|attack|bite|tone_cue|groom"]

    seqs_no_collapse = export_behavioral_sequences(events, collapse_consecutive=False)
    assert seqs_no_collapse["resident"] == [
        "tone_cue|attack|attack|bite|tone_cue|groom"
    ]

    seqs_mods = export_behavioral_sequences(
        events, collapse_consecutive=True, include_modifiers=True
    )
    assert "attack (flank|severe)|attack (dorsum)" in seqs_mods["resident"][0]

    # Segmented sequences
    seg_txt = write_behavioral_sequences(
        events, tmp_path / "seqs.txt", time_interval_s=6.0
    )
    seg_content = seg_txt.read_text(encoding="utf-8")
    assert "resident" in seg_content
    assert "|" in seg_content

    seg_csv = write_behavioral_sequences(events, tmp_path / "seqs.csv")
    assert "Sequence" in seg_csv.read_text(encoding="utf-8").splitlines()[0]


def test_praat_textgrid_srt_sdis_and_synthetic_budget(tmp_path: Path) -> None:
    events = _sample_events()

    # Praat TextGrid export + round-trip import
    tg_text = export_praat_textgrid(events, include_modifiers=True)
    assert 'File type = "ooTextFile"' in tg_text
    assert 'Object class = "TextGrid"' in tg_text
    assert 'class = "IntervalTier"' in tg_text
    assert 'class = "TextTier"' in tg_text

    tg_path = write_praat_textgrid(
        events, tmp_path / "session.TextGrid", include_modifiers=True
    )
    roundtrip_rows = read_praat_textgrid(tg_path)
    assert any(
        r.behavior == "attack" and r.event_kind == "start" and "flank" in r.modifiers
        for r in roundtrip_rows
    )
    assert any(
        r.behavior == "bite" and r.event_kind == "point" and "neck" in r.modifiers
        for r in roundtrip_rows
    )

    # Auto-dispatch via event_utils & boris_io
    auto_rows = read_parsed_event_rows(tg_path)
    assert len(auto_rows) == len(roundtrip_rows)
    obs = load_boris_observation_from_csv(tg_path)
    assert len(obs.events) == len(roundtrip_rows)

    # External generic Praat TextGrid (plain subject tier name)
    ext_tg = tmp_path / "external.TextGrid"
    ext_tg.write_text(
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n\n'
        "xmin = 0\n"
        "xmax = 10\n"
        "tiers? <exists>\n"
        "size = 1\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "IntervalTier"\n'
        '        name = "mouse_A"\n'
        "        xmin = 0\n"
        "        xmax = 10\n"
        "        intervals: size = 2\n"
        "        intervals [1]:\n"
        "            xmin = 0\n"
        "            xmax = 2\n"
        '            text = ""\n'
        "        intervals [2]:\n"
        "            xmin = 2\n"
        "            xmax = 5\n"
        '            text = "sniff"\n',
        encoding="utf-8",
    )
    ext_rows = read_praat_textgrid(ext_tg)
    assert len(ext_rows) == 2
    assert ext_rows[0].subject == "mouse_A"
    assert ext_rows[0].behavior == "sniff"
    assert ext_rows[0].recording_time == 2.0
    assert ext_rows[1].recording_time == 5.0

    # SubRip SRT export
    srt_text = export_events_srt(events, point_duration_s=0.5, include_comment=True)
    assert "00:00:02,000 --> 00:00:05,000" in srt_text
    assert "[resident] attack (flank|severe)" in srt_text
    assert "fast lunge" in srt_text
    srt_path = write_events_srt(events, tmp_path / "captions.srt")
    assert srt_path.is_file()

    # SDIS Timed export (GSEQ)
    sdis_text = export_sdis(events)
    assert sdis_text.startswith("Timed")
    assert "attack," in sdis_text
    assert sdis_text.strip().endswith("/")
    sdis_path = write_sdis(events, tmp_path / "session.sds")
    assert sdis_path.is_file()

    # Wide Synthetic Time Budget across multiple observations
    schema = ProjectSchema(
        behaviors=[
            BehaviorDefinition(code="attack", name="Attack", is_state=True),
            BehaviorDefinition(code="groom", name="Groom", is_state=True),
            BehaviorDefinition(code="out_of_sight", name="OOS", is_state=True),
        ],
        independent_variables=[
            IndependentVariableDefinition(id="iv1", name="Treatment", var_type="text")
        ],
    )
    obs1 = BorisObservation(
        observation_id="obs_1",
        events=tuple(
            read_parsed_event_rows(
                _write_events_csv(
                    tmp_path / "obs1.csv",
                    [
                        (0.0, "m1", "attack", "state start", "flank", ""),
                        (4.0, "m1", "attack", "state stop", "flank", ""),
                        (8.0, "m1", "out_of_sight", "state start", "", ""),
                        (10.0, "m1", "out_of_sight", "state stop", "", ""),
                    ],
                )
            )
        ),
        independent_variables={"Treatment": "drug"},
    )
    obs2 = BorisObservation(
        observation_id="obs_2",
        events=tuple(
            read_parsed_event_rows(
                _write_events_csv(
                    tmp_path / "obs2.csv",
                    [
                        (0.0, "m2", "groom", "state start", "", ""),
                        (5.0, "m2", "groom", "state stop", "", ""),
                    ],
                )
            )
        ),
        independent_variables={"Treatment": "ctrl"},
    )
    s_headers, s_rows = build_synthetic_time_budget(
        [obs1, obs2],
        schema=schema,
        session_duration=10.0,
        exclude_behaviors=["out_of_sight"],
    )
    assert "Treatment" in s_headers
    assert "attack: total duration (s)" in s_headers
    assert "out_of_sight: total duration (s)" not in s_headers
    # obs1 has 4s attack out of (10 - 2) = 8s visible -> 50%
    pct_col = s_headers.index("attack: % of session")
    assert math.isclose(float(s_rows[0][pct_col]), 50.0, abs_tol=1e-3)

    synth_csv = write_synthetic_time_budget_csv(
        [obs1, obs2], tmp_path / "synthetic.csv", schema=schema, time_bin_s=5.0
    )
    assert "Bin start (s)" in synth_csv.read_text(encoding="utf-8").splitlines()[0]


# ---------------------------------------------------------------------------
# 2. Modifier-Stratified Time Budget & BORIS Cue-to-Target Latency
# ---------------------------------------------------------------------------


def test_modifier_stratified_time_budget_and_cue_latency(tmp_path: Path) -> None:
    events = _sample_events()
    intervals, warnings = extract_behavior_intervals(events)
    assert not warnings

    # Default (no modifiers): attack merged into 1 row (2 bouts, 5.0s total)
    plain = summarize_intervals(intervals, session_duration=20.0)
    attack_plain = [r for r in plain if r.behavior == "attack"]
    assert len(attack_plain) == 1
    assert attack_plain[0].occurrences == 2
    assert math.isclose(attack_plain[0].total_duration, 5.0)
    plain_csv = tmp_path / "plain.csv"
    write_time_budget_csv(plain, plain_csv)
    assert "Modifiers" not in plain_csv.read_text(encoding="utf-8").splitlines()[0]

    # Include modifiers: attack split into flank|severe (3.0s) and dorsum (2.0s)
    stratified = summarize_intervals(
        intervals, session_duration=20.0, include_modifiers=True
    )
    attack_stratified = [r for r in stratified if r.behavior == "attack"]
    assert len(attack_stratified) == 2
    by_mod = {r.modifiers: r for r in attack_stratified}
    assert math.isclose(by_mod[("flank", "severe")].total_duration, 3.0)
    assert math.isclose(by_mod[("dorsum",)].total_duration, 2.0)

    stratified_csv = tmp_path / "stratified.csv"
    write_time_budget_csv(stratified, stratified_csv)
    assert "Modifiers" in stratified_csv.read_text(encoding="utf-8").splitlines()[0]

    binned_mod = compute_binned_time_budget(intervals, 5.0, include_modifiers=True)
    assert any(b.modifiers == ("flank", "severe") for b in binned_mod)
    assert any(b.modifiers == ("dorsum",) for b in binned_mod)

    # Cue-to-target latency from tone_cue (t=1.0, t=9.0)
    lat_rows = compute_behavior_latency(
        intervals,
        "tone_cue",
        target_behaviors=["attack", "groom"],
        max_latency_s=3.0,
    )
    by_tgt = {r.target_behavior: r for r in lat_rows}
    # tone_cue at 1.0 -> attack at 2.0 (lat=1.0s); tone_cue at 9.0 -> no attack -> censored
    assert by_tgt["attack"].reference_count == 2
    assert by_tgt["attack"].paired_count == 1
    assert by_tgt["attack"].censored_count == 1
    assert math.isclose(by_tgt["attack"].first_latency or 0.0, 1.0)
    # tone_cue at 1.0 -> groom at 10.5 (>3s, censored); tone_cue at 9.0 -> groom at 10.5 (1.5s)
    assert by_tgt["groom"].paired_count == 1
    assert by_tgt["groom"].censored_count == 1
    assert math.isclose(by_tgt["groom"].mean_latency or 0.0, 1.5)

    # Reference edge="end" from attack bouts ([2, 5] and [6, 8]) to bite (t=8.5)
    end_lat = compute_behavior_latency(
        intervals, "attack", target_behaviors=["bite"], reference_edge="end"
    )
    assert len(end_lat) == 1
    assert end_lat[0].paired_count == 2
    assert math.isclose(end_lat[0].min_latency or 0.0, 0.5)
    assert math.isclose(end_lat[0].max_latency or 0.0, 3.5)

    lat_csv = write_latency_csv(lat_rows, tmp_path / "latency.csv")
    assert "MeanLatencySeconds" in lat_csv.read_text(encoding="utf-8").splitlines()[0]
    assert "tone_cue" in format_latency_table(lat_rows)

    # Service facade
    svc_rows = [
        {
            "Recording time": 1.0,
            "Subject": "m1",
            "Behavior": "tone_cue",
            "Event": "point",
            "Modifiers": "",
        },
        {
            "Recording time": 2.5,
            "Subject": "m1",
            "Behavior": "freeze",
            "Event": "state start",
            "Modifiers": "full",
        },
        {
            "Recording time": 6.5,
            "Subject": "m1",
            "Behavior": "freeze",
            "Event": "state stop",
            "Modifiers": "full",
        },
    ]
    report = compute_behavior_time_budget_report(
        svc_rows,
        include_modifiers=True,
        latency_references=["tone_cue"],
        latency_targets=["freeze"],
    )
    assert len(report.latency_summary) == 1
    assert math.isclose(report.latency_summary[0].first_latency or 0.0, 1.5)
    assert "freeze" in report.latency_table_text


# ---------------------------------------------------------------------------
# 3. QC Modifier Preservation, Repair, Shift, and Find/Replace
# ---------------------------------------------------------------------------


def test_qc_preserves_modifiers_and_repairs_shifts_replaces() -> None:
    broken = [
        {
            "Recording time": 0.5,
            "Subject": "m1",
            "Behavior": "groom",
            "Event": "state stop",  # orphan stop
            "Modifiers": "",
            "Comment": "",
        },
        {
            "Recording time": 2.0,
            "Subject": "m1",
            "Behavior": "groom",
            "Event": "state start",
            "Modifiers": "face",
            "Comment": "first",
        },
        {
            "Recording time": 4.0,
            "Subject": "m1",
            "Behavior": "groom",
            "Event": "state start",  # duplicate start
            "Modifiers": "body",
            "Comment": "second",
        },
        {
            "Recording time": 6.0,
            "Subject": "m1",
            "Behavior": "bite",
            "Event": "point",
            "Modifiers": "tail",
            "Comment": "quick",
        },
    ]
    pre_qc = validate_behavior_events(broken)
    assert pre_qc.error_count >= 3
    assert pre_qc.point_events[0].modifiers == ("tail",)

    repaired = repair_unpaired_state_events(broken, close_unclosed_at=10.0)
    assert repaired.modified_count == 3
    post_qc = validate_behavior_events(repaired.events)
    assert post_qc.error_count == 0
    assert post_qc.valid_interval_count == 2
    assert post_qc.intervals[0].modifiers == ("face",)
    assert post_qc.intervals[1].modifiers == ("body",)
    assert math.isclose(post_qc.intervals[1].end, 10.0)

    # Time shift with zero clamping
    shifted = shift_event_timestamps(repaired.events, -3.0, clamp_zero=True)
    assert shifted.modified_count == len(repaired.events)
    assert min(float(e.recording_time or 0.0) for e in shifted.events) == 0.0
    assert math.isclose(
        max(float(e.recording_time or 0.0) for e in shifted.events), 7.0
    )

    # Find & Replace across behavior, modifier, subject, comment
    fr_beh = find_replace_events(
        repaired.events,
        field="behavior",
        find_value="groom",
        replace_value="self_groom",
    )
    assert fr_beh.modified_count == 4
    assert all(e.behavior != "groom" for e in fr_beh.events)

    fr_mod = find_replace_events(
        fr_beh.events, field="modifier", find_value="face", replace_value="head"
    )
    assert fr_mod.modified_count >= 1
    assert any("head" in e.modifiers for e in fr_mod.events)

    fr_sub = find_replace_events(
        fr_mod.events, field="subject", find_value="m1", replace_value="mouse_01"
    )
    assert all(e.subject == "mouse_01" for e in fr_sub.events)

    fr_com = find_replace_events(
        fr_sub.events,
        field="comment",
        find_value="QUICK",
        replace_value="fast",
        case_sensitive=False,
        exact_match=False,
    )
    assert any(e.comment == "fast" for e in fr_com.events)


# ---------------------------------------------------------------------------
# 4. Needleman-Wunsch Sequence Alignment & Modifier-Aware IRR
# ---------------------------------------------------------------------------


def test_needleman_wunsch_and_modifier_aware_irr() -> None:
    same = compute_needleman_wunsch_similarity(
        ["sniff", "attack", "groom"],
        ["sniff", "attack", "groom"],
        subject="m1",
        rater_a="r1",
        rater_b="r2",
    )
    assert math.isclose(same.similarity_pct, 100.0)
    assert same.matches == 3 and same.mismatches == 0 and same.gaps == 0

    partial = compute_needleman_wunsch_similarity(
        ["sniff", "attack", "groom"],
        ["sniff", "groom"],
        subject="m1",
        rater_a="r1",
        rater_b="r2",
    )
    assert partial.matches == 2
    assert partial.gaps == 1
    assert 60.0 < partial.similarity_pct < 70.0

    empty_both = compute_needleman_wunsch_similarity([], [])
    assert math.isclose(empty_both.similarity_pct, 100.0)

    # Modifier-aware IRR: same timestamps & behavior, different modifier
    r1 = [
        {
            "Recording time": 0.0,
            "Subject": "m1",
            "Behavior": "attack",
            "Event": "start",
            "Modifiers": "flank",
        },
        {
            "Recording time": 4.0,
            "Subject": "m1",
            "Behavior": "attack",
            "Event": "stop",
            "Modifiers": "flank",
        },
        {
            "Recording time": 5.0,
            "Subject": "m1",
            "Behavior": "groom",
            "Event": "start",
            "Modifiers": "",
        },
        {
            "Recording time": 8.0,
            "Subject": "m1",
            "Behavior": "groom",
            "Event": "stop",
            "Modifiers": "",
        },
    ]
    r2 = [
        {
            "Recording time": 0.0,
            "Subject": "m1",
            "Behavior": "attack",
            "Event": "start",
            "Modifiers": "dorsum",
        },
        {
            "Recording time": 4.0,
            "Subject": "m1",
            "Behavior": "attack",
            "Event": "stop",
            "Modifiers": "dorsum",
        },
        {
            "Recording time": 5.0,
            "Subject": "m1",
            "Behavior": "groom",
            "Event": "start",
            "Modifiers": "",
        },
        {
            "Recording time": 8.0,
            "Subject": "m1",
            "Behavior": "groom",
            "Event": "stop",
            "Modifiers": "",
        },
    ]
    rep_plain = compute_irr(
        [("r1", r1), ("r2", r2)], bin_seconds=0.5, include_modifiers=False
    )
    assert math.isclose(rep_plain.macro_cohens_kappa, 1.0, abs_tol=1e-6)
    assert math.isclose(rep_plain.macro_sequence_similarity, 100.0, abs_tol=1e-6)

    rep_mod = compute_irr(
        [("r1", r1), ("r2", r2)], bin_seconds=0.5, include_modifiers=True
    )
    assert rep_mod.include_modifiers is True
    assert rep_mod.macro_cohens_kappa < 0.8
    assert rep_mod.macro_sequence_similarity < 100.0
    assert len(rep_mod.sequence_alignments) == 1
    d = rep_mod.to_dict()
    assert d["include_modifiers"] is True
    assert "macro_sequence_similarity" in d
    assert "Needleman-Wunsch" in format_irr_report_table(rep_mod)


# ---------------------------------------------------------------------------
# 5. CLI End-to-End Subcommands
# ---------------------------------------------------------------------------


def test_cli_boris_enhancements_end_to_end(tmp_path: Path, capsys) -> None:
    ev_csv = _write_events_csv(
        tmp_path / "events.csv",
        [
            (1.0, "m1", "tone_cue", "point", "", ""),
            (2.0, "m1", "attack", "state start", "flank", "c1"),
            (5.0, "m1", "attack", "state stop", "flank", ""),
            (6.0, "m1", "attack", "state start", "dorsum", ""),
            (8.0, "m1", "attack", "state stop", "dorsum", ""),
        ],
    )

    # time-budget with modifiers & latency
    lat_csv = tmp_path / "lat.csv"
    tb_csv = tmp_path / "tb.csv"
    rc = cli_main(
        [
            "time-budget",
            str(ev_csv),
            "--include-modifiers",
            "--latency-reference",
            "tone_cue",
            "--latency-targets",
            "attack",
            "--latency-csv",
            str(lat_csv),
            "-o",
            str(tb_csv),
        ]
    )
    assert rc == 0
    assert "Modifiers" in tb_csv.read_text(encoding="utf-8").splitlines()[0]
    assert lat_csv.is_file()
    assert "tone_cue" in lat_csv.read_text(encoding="utf-8")

    # behavior-qc with --fix-out, --shift-seconds, --find-field/--find-value/--replace-value
    broken_csv = _write_events_csv(
        tmp_path / "broken.csv",
        [
            (1.0, "m1", "old_beh", "state start", "", ""),
        ],
    )
    fixed_csv = tmp_path / "fixed.csv"
    rc = cli_main(
        [
            "behavior-qc",
            str(broken_csv),
            "--fix-out",
            str(fixed_csv),
            "--close-unclosed-at",
            "5.0",
            "--shift-seconds",
            "2.0",
            "--find-field",
            "behavior",
            "--find-value",
            "old_beh",
            "--replace-value",
            "new_beh",
        ]
    )
    assert rc == 0
    fixed_rows = read_parsed_event_rows(fixed_csv)
    assert len(fixed_rows) == 2
    assert all(r.behavior == "new_beh" for r in fixed_rows)
    assert math.isclose(fixed_rows[0].recording_time or 0.0, 3.0)
    assert math.isclose(fixed_rows[1].recording_time or 0.0, 5.0)

    # behavior-irr --include-modifiers --json-stdout
    r1_csv = _write_events_csv(
        tmp_path / "r1.csv",
        [
            (0.0, "m1", "attack", "start", "flank", ""),
            (2.0, "m1", "attack", "stop", "flank", ""),
        ],
    )
    r2_csv = _write_events_csv(
        tmp_path / "r2.csv",
        [
            (0.0, "m1", "attack", "start", "dorsum", ""),
            (2.0, "m1", "attack", "stop", "dorsum", ""),
        ],
    )
    capsys.readouterr()
    rc = cli_main(
        [
            "behavior-irr",
            str(r1_csv),
            str(r2_csv),
            "--include-modifiers",
            "--json",
        ]
    )
    assert rc == 0
    irr_json = json.loads(capsys.readouterr().out)
    assert irr_json["include_modifiers"] is True
    assert "macro_sequence_similarity" in irr_json

    # behavior-cohort --synthetic-csv
    synth_cohort = tmp_path / "cohort_synth.csv"
    rc = cli_main(
        [
            "behavior-cohort",
            str(r1_csv),
            str(r2_csv),
            "--synthetic-csv",
            str(synth_cohort),
        ]
    )
    assert rc == 0
    assert synth_cohort.is_file()
    assert "attack: total duration (s)" in synth_cohort.read_text(encoding="utf-8")

    # boris-export with all new ecosystem formats
    rc = cli_main(
        [
            "boris-export",
            str(ev_csv),
            "--binary-table-csv",
            str(tmp_path / "exp_bin.csv"),
            "--binary-bin-size",
            "1.0",
            "--sequences-out",
            str(tmp_path / "exp_seq.txt"),
            "--textgrid-out",
            str(tmp_path / "exp.TextGrid"),
            "--srt-out",
            str(tmp_path / "exp.srt"),
            "--sdis-out",
            str(tmp_path / "exp.sds"),
            "--synthetic-budget-csv",
            str(tmp_path / "exp_synth.csv"),
            "--include-modifiers",
        ]
    )
    assert rc == 0
    for fname in (
        "exp_bin.csv",
        "exp_seq.txt",
        "exp.TextGrid",
        "exp.srt",
        "exp.sds",
        "exp_synth.csv",
    ):
        assert (tmp_path / fname).is_file(), f"Missing exported file {fname}"


# ---------------------------------------------------------------------------
# 6. Headless Qt GUI Regression Tests
# ---------------------------------------------------------------------------


def test_gui_numeric_and_text_modifiers_in_controls() -> None:
    _ensure_qapp()
    schema = ProjectSchema(
        subjects=[SubjectDefinition(id="s1", name="mouse_1")],
        modifiers=[
            ModifierDefinition(
                id="m_side_left",
                name="left",
                group="Side",
                selection_mode="single",
            ),
            ModifierDefinition(
                id="m_dist",
                name="Distance_cm",
                group="Metrics",
                selection_mode="numeric",
            ),
            ModifierDefinition(
                id="m_note",
                name="Context",
                group="Notes",
                selection_mode="text",
            ),
        ],
        behaviors=[
            BehaviorDefinition(
                code="approach",
                name="Approach",
                key_binding="a",
                is_state=True,
                modifier_ids=["m_side_left", "m_dist", "m_note"],
            )
        ],
    )
    ctrl = BehaviorControlsWidget()
    changed_events: list[tuple[str, str]] = []
    ctrl.modifierValueChanged.connect(
        lambda mid, val: changed_events.append((mid, val))
    )
    ctrl.set_subjects(schema.subjects)
    ctrl.set_behaviors(schema.behaviors)
    ctrl.set_modifiers(schema.modifiers)

    assert "m_dist" in ctrl._modifier_inputs
    assert "m_note" in ctrl._modifier_inputs
    assert "m_side_left" in ctrl._modifier_buttons

    ctrl.set_modifier_input_value("m_dist", "12.5")
    ctrl.set_modifier_input_value("m_note", "near_nest")
    assert ctrl.modifier_input_values() == {"m_dist": "12.5", "m_note": "near_nest"}
    assert ctrl.formatted_input_modifiers() == [
        "Distance_cm=12.5",
        "Context=near_nest",
    ]
    assert len(changed_events) >= 2

    # BehaviorInteractionMixin combines toggle modifiers + numeric/text inputs
    ctrl._modifier_buttons["m_side_left"].setChecked(True)

    class _ModHost(BehaviorInteractionMixin):
        def __init__(self) -> None:
            self.project_schema = schema
            self.behavior_controls_widget = ctrl
            self._behavior_modifier_state = {"approach": {"m_side_left"}}

    selected = _ModHost()._selected_modifiers_for_behavior("approach")
    assert "m_side_left" in selected
    assert "Distance_cm=12.5" in selected
    assert "Context=near_nest" in selected

    ctrl.clear_checked_modifiers()
    assert ctrl.modifier_input_values() == {}


def test_gui_behavior_controller_batch_tools_and_textgrid_loader(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    store = AnnotationStore(tmp_path / "video_annotations.ndjson")
    slider = VideoSlider()
    slider.setMaximum(200)
    ctrl = BehaviorController(lambda _b: "blue")
    ctrl.attach_slider(slider)
    ctrl.attach_annotation_store(store)
    timeline = TimelinePanel()
    timeline.set_behavior_controller(ctrl)

    # Record an unclosed state start and a point event
    ctrl.record_event(
        "groom",
        "start",
        10,
        timestamp=1.0,
        subject="m1",
        modifiers=["face"],
    )
    ctrl.record_event(
        "bite",
        "point",
        30,
        timestamp=3.0,
        subject="m1",
        modifiers=["tail"],
    )
    assert len(list(ctrl.iter_events())) == 2

    # 1) Fix unpaired state events
    fixed_n = ctrl.fix_unpaired_state_events(close_unclosed_at_frame=50, fps=10.0)
    assert fixed_n == 1
    events_now = list(ctrl.iter_events())
    assert len(events_now) == 3
    assert any(
        ev.behavior == "groom"
        and ev.event == "end"
        and math.isclose(ev.timestamp or 0.0, 5.0)
        for ev in events_now
    )

    # 2) Shift timestamps by +1.0s
    shifted_n = ctrl.shift_events(1.0, fps=10.0)
    assert shifted_n == 3
    assert math.isclose(list(ctrl.iter_events())[0].timestamp or 0.0, 2.0)

    # 3) Find & Replace behavior name
    replaced_n = ctrl.find_replace_events(
        field="behavior", find_value="groom", replace_value="self_groom"
    )
    assert replaced_n == 2
    assert all(ev.behavior != "groom" for ev in ctrl.iter_events())

    # 4) Reload from AnnotationStore to verify persistence
    reloaded = AnnotationStore(tmp_path / "video_annotations.ndjson")
    persisted_ctrl = BehaviorController(lambda _b: "blue")
    persisted_ctrl.load_events_from_store(reloaded)
    assert any(ev.behavior == "self_groom" for ev in persisted_ctrl.iter_events())

    # 5) BehaviorEventLogWidget Tools menu signals
    log_widget = BehaviorEventLogWidget()
    assert log_widget._table.columnCount() == 11
    fired: list[str] = []
    log_widget.fixUnpairedRequested.connect(lambda: fired.append("fix"))
    log_widget.shiftTimeRequested.connect(lambda: fired.append("shift"))
    log_widget.findReplaceRequested.connect(lambda: fired.append("replace"))
    log_widget._fix_unpaired_action.trigger()
    log_widget._shift_time_action.trigger()
    log_widget._find_replace_action.trigger()
    assert fired == ["fix", "shift", "replace"]

    # 6) SchemaBehaviorLoaderMixin loads a Praat TextGrid file directly
    tg_path = write_praat_textgrid(
        _sample_events(), tmp_path / "import.TextGrid", include_modifiers=True
    )
    win = QtWidgets.QMainWindow()
    win.canvas = SimpleNamespace(selectedShapes=[], setBehaviorText=lambda *_a: None)
    flag_table = FlagTableWidget()
    flags_ctrl = FlagsController(
        window=win,
        widget=flag_table,
        config_path=tmp_path / "behaviors.yaml",
    )
    loader_host = SimpleNamespace(
        behavior_controller=ctrl,
        project_schema=None,
        flags_controller=flags_ctrl,
        pinned_flags=flags_ctrl.pinned_flags,
        fps=10.0,
        _refresh_behavior_log=lambda: None,
        statusBar=lambda: SimpleNamespace(showMessage=lambda *_a, **_kw: None),
        setDirty=lambda: None,
        loadFlags=flags_ctrl.load_flags,
        _update_pinned_flag=lambda b, c: flags_ctrl.pinned_flags.__setitem__(
            b, bool(c)
        ),
        flag_widget=flag_table,
        num_frames=500,
    )
    SchemaBehaviorLoaderMixin._load_behavior(loader_host, str(tg_path))
    assert any(ev.behavior == "attack" for ev in ctrl.iter_events())
    assert any(ev.behavior == "bite" for ev in ctrl.iter_events())
    win.close()


def test_gui_analysis_studio_boris_upgrades(tmp_path: Path) -> None:
    _ensure_qapp()
    ev_a = _write_events_csv(
        tmp_path / "session_a.csv",
        [
            (1.0, "m1", "tone_cue", "point", "", ""),
            (2.0, "m1", "attack", "state start", "flank", "hit"),
            (5.0, "m1", "attack", "state stop", "flank", ""),
            (6.0, "m1", "attack", "state start", "dorsum", ""),
            (8.0, "m1", "attack", "state stop", "dorsum", ""),
        ],
    )
    ev_b = _write_events_csv(
        tmp_path / "session_b.csv",
        [
            (1.0, "m1", "tone_cue", "point", "", ""),
            (2.0, "m1", "attack", "state start", "dorsum", ""),
            (5.0, "m1", "attack", "state stop", "dorsum", ""),
            (6.0, "m1", "attack", "state start", "dorsum", ""),
            (8.0, "m1", "attack", "state stop", "dorsum", ""),
        ],
    )
    manifest = tmp_path / "cohort.json"
    manifest.write_text(
        json.dumps(
            {
                "recordings": [
                    {"recording_id": "s1", "events_csv": str(ev_a), "group": "ctrl"},
                    {"recording_id": "s2", "events_csv": str(ev_b), "group": "drug"},
                ]
            }
        ),
        encoding="utf-8",
    )

    dlg = AnalysisStudioDialog(initial_tab="behavior")
    try:
        studio = dlg.studio
        studio.events_csv_edit.setText(str(ev_a))
        studio.beh_include_modifiers_cb.setChecked(True)
        studio.beh_latency_ref_edit.setText("tone_cue")
        studio.beh_bin_spin.setValue(2.0)

        beh_res = studio.run_behavior_sync()
        assert len(beh_res["latencies"]) >= 1
        assert studio.beh_latency_table.rowCount() >= 1
        assert studio.export_boris_formats_btn.isEnabled()
        # Modifier-stratified attack appears as two distinct rows in summary table
        beh_labels = [
            studio.beh_summary_table.item(r, 1).text()
            for r in range(studio.beh_summary_table.rowCount())
        ]
        assert any("flank" in lbl for lbl in beh_labels)
        assert any("dorsum" in lbl for lbl in beh_labels)

        # Ecosystem exports directly via helper
        for fname in (
            "studio_bin.csv",
            "studio_seq.txt",
            "studio.TextGrid",
            "studio.srt",
            "studio.sds",
        ):
            out_p = studio._export_behavior_ecosystem_formats(tmp_path / fname)
            assert out_p is not None and out_p.is_file()

        # IRR with modifiers + Needleman-Wunsch KPI card
        studio.irr_files_list.addItem(str(ev_a))
        studio.irr_files_list.addItem(str(ev_b))
        studio.irr_include_modifiers_cb.setChecked(True)
        studio.run_irr_sync()
        assert "%" in studio.irr_nw_val.text()

        # Cohort Synthetic Time Budget CSV export
        studio.cohort_manifest_edit.setText(str(manifest))
        studio.run_cohort_sync()
        assert studio.export_cohort_synthetic_btn.isEnabled()
        synth_out = studio._export_cohort_synthetic_budget_csv(
            tmp_path / "studio_cohort_synth.csv"
        )
        assert synth_out is not None and synth_out.is_file()
        assert "attack: total duration (s)" in synth_out.read_text(encoding="utf-8")
    finally:
        dlg.shutdown()
        dlg.close()
