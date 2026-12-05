"""Regression tests for BORIS/Behatrix-inspired reporting, plots, permutation tests, and Excel workbooks."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtWidgets

from annolid.behavior.boris_io import write_praat_textgrid
from annolid.behavior.cohort import CohortRecordingSpec, analyze_behavior_cohort
from annolid.behavior.cohort_reporting import (
    compose_cohort_html_report,
    compose_cohort_markdown_report,
    render_cohort_group_bars_svg,
    write_behavior_excel_workbook,
    write_cohort_report_bundle,
)
from annolid.behavior.ethogram import render_time_budget_svg, write_time_budget_svg
from annolid.behavior.project_schema import (
    BehaviorDefinition,
    CategoryDefinition,
    ProjectSchema,
)
from annolid.behavior.time_budget import (
    BehaviorInterval,
    compute_behavior_cooccurrence,
    compute_behavior_latency,
    compute_binned_time_budget,
    extract_behavior_intervals,
    summarize_intervals,
)
from annolid.behavior.transitions import (
    compute_observation_transition_permutations,
    compute_observation_transitions,
    export_transitions_graphviz_dot,
    render_transitions_svg,
    write_transition_significance_csv,
)
from annolid.engine.cli import main as cli_main
from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog
from annolid.services.unified_reporting import (
    build_unified_analysis_report,
    is_behavior_events_file,
)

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


def _structured_cycle_events() -> list[tuple[float, str, str, str, str, str]]:
    """Generate a strongly ordered 4-step behavioral cycle repeated 10 times."""
    rows: list[tuple[float, str, str, str, str, str]] = []
    t = 0.0
    cycle = ["approach", "sniff", "attack", "retreat"]
    for _ in range(10):
        for beh in cycle:
            rows.append((t, "m1", beh, "state start", "", ""))
            rows.append((t + 0.8, "m1", beh, "state stop", "", ""))
            t += 1.0
    return rows


# ---------------------------------------------------------------------------
# 1. BORIS Time-Budget SVG Bar Plot
# ---------------------------------------------------------------------------


def test_boris_time_budget_svg_plot(tmp_path: Path) -> None:
    empty_svg = render_time_budget_svg([])
    assert "No time-budget rows to plot" in empty_svg

    schema = ProjectSchema(
        categories=[CategoryDefinition(id="cat_ag", name="Agonistic", color="#dc2626")],
        behaviors=[
            BehaviorDefinition(
                code="attack",
                name="Attack",
                category_id="cat_ag",
                color="#ef4444",
                is_state=True,
            ),
            BehaviorDefinition(code="bite", name="Bite", is_state=False),
        ],
    )
    intervals = [
        BehaviorInterval("m1", "attack", 1.0, 5.0, modifiers=("flank",)),
        BehaviorInterval("m1", "attack", 6.0, 8.0, modifiers=("dorsum",)),
        BehaviorInterval("m1", "bite", 8.5, 8.5, modifiers=("neck",)),
    ]
    summary = summarize_intervals(
        intervals, session_duration=20.0, include_modifiers=True
    )
    svg_text = render_time_budget_svg(summary, schema=schema)
    assert "<svg" in svg_text
    assert "Total Duration (s)" in svg_text
    assert "Occurrences &amp; Rate (/min)" in svg_text
    assert "flank" in svg_text
    assert "dorsum" in svg_text
    assert "#ef4444" in svg_text

    out_svg = write_time_budget_svg(summary, tmp_path / "tb.svg", schema=schema)
    assert out_svg.is_file()


# ---------------------------------------------------------------------------
# 2. Behatrix Transition Permutation Test & Significance-Styled Diagrams
# ---------------------------------------------------------------------------


def test_behatrix_transition_permutation_significance_and_styled_diagrams(
    tmp_path: Path,
) -> None:
    ev_csv = _write_events_csv(tmp_path / "cycle.csv", _structured_cycle_events())
    from annolid.behavior.event_utils import read_parsed_event_rows

    intervals, warnings = extract_behavior_intervals(read_parsed_event_rows(ev_csv))
    assert not warnings

    edges = compute_observation_transitions(intervals)
    sig_rows = compute_observation_transition_permutations(
        intervals, n_permutations=400, seed=123
    )
    sig_rows_repeat = compute_observation_transition_permutations(
        intervals, n_permutations=400, seed=123
    )
    assert sig_rows == sig_rows_repeat
    assert len(sig_rows) == len(edges)

    by_pair = {(s.from_behavior, s.to_behavior): s for s in sig_rows}
    # Deterministic cycle approach -> sniff -> attack -> retreat must be strongly enriched
    for a, b in [("approach", "sniff"), ("sniff", "attack"), ("attack", "retreat")]:
        row = by_pair[(a, b)]
        assert row.significant is True
        assert row.direction == "enriched"
        assert row.p_value_two_sided < 0.05
        assert row.z_score > 1.5
        assert 0.0 < row.q_value_bh <= 1.0

    # Gap splitting: with tiny max_transition_gap_s=0.05 (actual gap is 0.2s), no chains form
    gap_sig = compute_observation_transition_permutations(
        intervals, n_permutations=100, max_transition_gap_s=0.05
    )
    assert gap_sig == ()

    sig_csv = write_transition_significance_csv(sig_rows, tmp_path / "trans_sig.csv")
    assert "PValueTwoSided" in sig_csv.read_text(encoding="utf-8").splitlines()[0]

    # Styled DOT and SVG flow diagrams
    dot_text = export_transitions_graphviz_dot(
        edges, significance_rows=sig_rows, only_significant=True
    )
    assert "#1d4ed8" in dot_text
    assert "*" in dot_text

    svg_text = render_transitions_svg(
        edges, significance_rows=sig_rows, only_significant=True
    )
    assert "arrow-enriched" in svg_text
    assert "Permutation significance:" in svg_text


# ---------------------------------------------------------------------------
# 3. Pure-Stdlib Multi-Sheet Excel (.xlsx) Workbook Writer
# ---------------------------------------------------------------------------


def test_stdlib_excel_workbook_valid_ooxml_and_sheets(tmp_path: Path) -> None:
    raw_rows = [
        {
            "Recording time": 0.5,
            "Subject": "m1",
            "Behavior": "tone_cue",
            "Event": "point",
            "Modifiers": "",
            "Comment": "A & B <test>",
        },
        {
            "Recording time": 1.5,
            "Subject": "m1",
            "Behavior": "attack",
            "Event": "state start",
            "Modifiers": "flank",
            "Comment": "",
        },
        {
            "Recording time": 4.5,
            "Subject": "m1",
            "Behavior": "attack",
            "Event": "state stop",
            "Modifiers": "flank",
            "Comment": "",
        },
        {
            "Recording time": 3.0,
            "Subject": "m2",
            "Behavior": "freeze",
            "Event": "state start",
            "Modifiers": "",
            "Comment": "",
        },
        {
            "Recording time": 6.0,
            "Subject": "m2",
            "Behavior": "freeze",
            "Event": "state stop",
            "Modifiers": "",
            "Comment": "",
        },
    ]
    intervals, _ = extract_behavior_intervals(raw_rows)
    tb = summarize_intervals(intervals, session_duration=10.0, include_modifiers=True)
    binned = compute_binned_time_budget(intervals, 5.0, include_modifiers=True)
    lat = compute_behavior_latency(intervals, "tone_cue", within_subject=False)
    coocc = compute_behavior_cooccurrence(intervals)
    trans = compute_observation_transitions(intervals)
    sig = compute_observation_transition_permutations(intervals, n_permutations=100)

    xlsx_path = write_behavior_excel_workbook(
        tmp_path / "obs_report.xlsx",
        time_budget_rows=tb,
        binned_rows=binned,
        latency_rows=lat,
        cooccurrence_rows=coocc,
        transition_edges=trans,
        transition_significance=sig,
        events_rows=raw_rows,
    )
    assert xlsx_path.is_file()

    # Validate OOXML ZIP structure & XML well-formedness
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        names = set(zf.namelist())
        assert "[Content_Types].xml" in names
        assert "xl/workbook.xml" in names
        assert "xl/styles.xml" in names
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheet_names = [
            el.attrib["name"]
            for el in wb_root.iter(
                "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet"
            )
        ]
        assert "Time Budget" in sheet_names
        assert "Binned Budget" in sheet_names
        assert "Cue Latency" in sheet_names
        assert "Co-occurrence" in sheet_names
        assert "Events" in sheet_names
        for idx in range(1, len(sheet_names) + 1):
            ws_root = ET.fromstring(zf.read(f"xl/worksheets/sheet{idx}.xml"))
            assert ws_root.tag.endswith("worksheet")

    # If openpyxl is available, verify it opens and reads cell values cleanly
    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(xlsx_path)
        assert "Time Budget" in wb.sheetnames
        ws = wb["Time Budget"]
        assert ws["A1"].value == "Subject"
        assert ws["B1"].value == "Behavior"
        wb.close()
    except ModuleNotFoundError:
        pass


# ---------------------------------------------------------------------------
# 4. Cohort HTML5 + Markdown Report Bundle & Group Bar Chart SVG
# ---------------------------------------------------------------------------


def test_cohort_html_markdown_and_group_bars_report_bundle(tmp_path: Path) -> None:
    c1 = _write_events_csv(
        tmp_path / "c1.csv",
        [
            (0.5, "m1", "sniff", "state start", "", ""),
            (1.5, "m1", "sniff", "state stop", "", ""),
            (2.0, "m1", "attack", "state start", "", ""),
            (3.0, "m1", "attack", "state stop", "", ""),
        ],
    )
    c2 = _write_events_csv(
        tmp_path / "c2.csv",
        [
            (0.5, "m2", "sniff", "state start", "", ""),
            (1.5, "m2", "sniff", "state stop", "", ""),
            (2.0, "m2", "attack", "state start", "", ""),
            (3.5, "m2", "attack", "state stop", "", ""),
        ],
    )
    d1 = _write_events_csv(
        tmp_path / "d1.csv",
        [
            (0.5, "m3", "sniff", "state start", "", ""),
            (1.5, "m3", "sniff", "state stop", "", ""),
            (2.0, "m3", "attack", "state start", "", ""),
            (10.0, "m3", "attack", "state stop", "", ""),
        ],
    )
    d2 = _write_events_csv(
        tmp_path / "d2.csv",
        [
            (0.5, "m4", "sniff", "state start", "", ""),
            (1.5, "m4", "sniff", "state stop", "", ""),
            (2.0, "m4", "attack", "state start", "", ""),
            (11.0, "m4", "attack", "state stop", "", ""),
        ],
    )
    specs = [
        CohortRecordingSpec("c1", c1, group="ctrl", metadata={"sex": "M"}),
        CohortRecordingSpec("c2", c2, group="ctrl", metadata={"sex": "F"}),
        CohortRecordingSpec("d1", d1, group="drug", metadata={"sex": "M"}),
        CohortRecordingSpec("d2", d2, group="drug", metadata={"sex": "F"}),
    ]
    report = analyze_behavior_cohort(
        specs,
        session_duration_override_s=15.0,
        transition_permutations=200,
    )
    assert len(report.transition_significance) >= 1
    assert "transition_significance" in report.to_dict()

    bars_svg = render_cohort_group_bars_svg(report)
    assert "Cohort Group Comparison" in bars_svg
    assert "ctrl" in bars_svg and "drug" in bars_svg

    md_text = compose_cohort_markdown_report(report)
    assert "## 1. Inferential Group Comparisons" in md_text
    assert "## 4. Synthetic Time Budget (Wide Matrix)" in md_text

    html_text = compose_cohort_html_report(report)
    assert "<!DOCTYPE html>" in html_text
    assert "BORIS Synthetic Time Budget" in html_text
    assert "<svg" in html_text

    bundle = write_cohort_report_bundle(
        report, tmp_path / "cohort_out", write_xlsx=True
    )
    for key in ("html", "markdown", "group_bars_svg", "transitions_svg", "xlsx"):
        assert key in bundle and bundle[key].is_file()


# ---------------------------------------------------------------------------
# 5. Unified Report Enriched Section 5 & Behavior-Only Lean Mode
# ---------------------------------------------------------------------------


def test_unified_report_behavior_only_and_enriched_section5(
    tmp_path: Path, monkeypatch
) -> None:
    track_csv = tmp_path / "session_tracking.csv"
    track_csv.write_text(
        "frame_number,instance_name,x1,y1,x2,y2,cx,cy\n0,m1,1,1,5,5,3,3\n",
        encoding="utf-8",
    )
    ev_csv = _write_events_csv(
        tmp_path / "session_events.csv",
        [
            (0.5, "m1", "tone_cue", "point", "", "cue"),
            (1.5, "m1", "attack", "state start", "flank", ""),
            (4.5, "m1", "attack", "state stop", "flank", ""),
            (5.0, "m1", "groom", "state start", "", ""),
            (7.0, "m1", "groom", "state stop", "", ""),
            (8.0, "m1", "out_of_sight", "state start", "", ""),
            (10.0, "m1", "out_of_sight", "state stop", "", ""),
            (2.0, "m2", "freeze", "state start", "", ""),
            (4.0, "m2", "freeze", "state stop", "", ""),
        ],
    )
    tg_file = write_praat_textgrid(
        [
            {
                "Recording time": 1.0,
                "Subject": "m1",
                "Behavior": "sniff",
                "Event": "state start",
            },
            {
                "Recording time": 3.0,
                "Subject": "m1",
                "Behavior": "sniff",
                "Event": "state stop",
            },
            {
                "Recording time": 3.5,
                "Subject": "m1",
                "Behavior": "bite",
                "Event": "point",
            },
        ],
        tmp_path / "session.TextGrid",
    )

    assert is_behavior_events_file(track_csv) is False
    assert is_behavior_events_file(ev_csv) is True
    assert is_behavior_events_file(tg_file) is True

    # Simulate lean install without pandas when running a behavior-only unified report!
    import sys

    monkeypatch.setitem(sys.modules, "pandas", None)

    artifacts = build_unified_analysis_report(
        ev_csv,
        output_dir=tmp_path / "beh_only_report",
        exclude_behaviors=["out_of_sight"],
        include_modifiers=True,
        behavior_bin_size=5.0,
        latency_references=["tone_cue"],
        transition_permutations=100,
        export_xlsx=True,
    )
    assert artifacts.html_path.is_file()
    assert artifacts.markdown_path.is_file()
    assert artifacts.json_path.is_file()
    assert artifacts.xlsx_path is not None and artifacts.xlsx_path.is_file()

    html_doc = artifacts.html_path.read_text(encoding="utf-8")
    assert "Behavioral Ethogram (State &amp; Point Events)" in html_doc
    assert "Behavior Time Budget (Duration &amp; Occurrences)" in html_doc
    assert "Behavioral Transition Diagram" in html_doc
    assert "Cue-to-Target Latency" in html_doc
    assert "Behavioral Co-occurrence" in html_doc
    assert "flank" in html_doc

    md_doc = artifacts.markdown_path.read_text(encoding="utf-8")
    assert "### Cue-to-Target Latency" in md_doc
    assert "### Behavioral Co-occurrence" in md_doc
    assert "### Behavioral Transitions & Permutation Significance" in md_doc

    # TextGrid directly as source_path also works cleanly without pandas
    tg_artifacts = build_unified_analysis_report(
        tg_file, output_dir=tmp_path / "tg_report", transition_permutations=50
    )
    assert tg_artifacts.html_path.is_file()
    assert "sniff" in tg_artifacts.html_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. CLI End-to-End Subcommands
# ---------------------------------------------------------------------------


def test_cli_reporting_enhancements_end_to_end(tmp_path: Path, capsys) -> None:
    ev_csv = _write_events_csv(tmp_path / "cycle.csv", _structured_cycle_events())

    # 1) time-budget with --time-budget-svg, --transition-permutations, --transitions-sig-csv, --xlsx-out
    rc = cli_main(
        [
            "time-budget",
            str(ev_csv),
            "--time-budget-svg",
            str(tmp_path / "cli_tb.svg"),
            "--transitions-svg",
            str(tmp_path / "cli_trans.svg"),
            "--transition-permutations",
            "100",
            "--transitions-sig-csv",
            str(tmp_path / "cli_sig.csv"),
            "--xlsx-out",
            str(tmp_path / "cli_tb.xlsx"),
        ]
    )
    assert rc == 0
    for fn in ("cli_tb.svg", "cli_trans.svg", "cli_sig.csv", "cli_tb.xlsx"):
        assert (tmp_path / fn).is_file()
    assert "Permutation significance:" in (tmp_path / "cli_trans.svg").read_text(
        encoding="utf-8"
    )

    # 2) behavior-cohort with --html-report, --markdown-report, --group-bars-svg, --xlsx-out, --transition-permutations
    c2 = _write_events_csv(tmp_path / "cycle2.csv", _structured_cycle_events())
    rc = cli_main(
        [
            "behavior-cohort",
            str(ev_csv),
            str(c2),
            "--transition-permutations",
            "100",
            "--transitions-sig-csv",
            str(tmp_path / "cohort_sig.csv"),
            "--html-report",
            str(tmp_path / "cohort.html"),
            "--markdown-report",
            str(tmp_path / "cohort.md"),
            "--group-bars-svg",
            str(tmp_path / "cohort_bars.svg"),
            "--xlsx-out",
            str(tmp_path / "cohort.xlsx"),
        ]
    )
    assert rc == 0
    for fn in (
        "cohort_sig.csv",
        "cohort.html",
        "cohort.md",
        "cohort_bars.svg",
        "cohort.xlsx",
    ):
        assert (tmp_path / fn).is_file()

    # 3) report directly on events CSV with --xlsx and --json
    capsys.readouterr()
    rc = cli_main(
        [
            "report",
            str(ev_csv),
            "--output-dir",
            str(tmp_path / "cli_report_dir"),
            "--include-modifiers",
            "--transition-permutations",
            "80",
            "--xlsx",
            "--json",
        ]
    )
    assert rc == 0
    rep_manifest = json.loads(capsys.readouterr().out)
    assert Path(rep_manifest["html_report"]).is_file()
    assert Path(rep_manifest["xlsx_workbook"]).is_file()


# ---------------------------------------------------------------------------
# 7. Headless Qt Analysis Studio Reporting Upgrades
# ---------------------------------------------------------------------------


def test_gui_analysis_studio_reporting_upgrades(tmp_path: Path) -> None:
    _ensure_qapp()
    ev_a = _write_events_csv(tmp_path / "s1.csv", _structured_cycle_events())
    ev_b = _write_events_csv(tmp_path / "s2.csv", _structured_cycle_events())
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

    dlg = AnalysisStudioDialog(initial_source=ev_a, initial_tab="report")
    try:
        studio = dlg.studio
        # 1) Behavior-only Unified Report runs directly on events CSV
        rep_arts = studio.run_unified_report_sync()
        assert rep_arts.html_path.is_file()
        assert (
            "Behavior Time Budget (Duration &amp; Occurrences)"
            in rep_arts.html_path.read_text(encoding="utf-8")
        )

        # 2) Behavior tab: Time Budget SVG + Excel Workbook export + transition significance
        studio.events_csv_edit.setText(str(ev_a))
        beh_out = studio.run_behavior_sync()
        assert len(beh_out["transition_significance"]) >= 1
        assert studio.export_time_budget_svg_btn.isEnabled()
        assert studio.export_beh_xlsx_btn.isEnabled()

        tb_svg = studio._export_behavior_time_budget_svg(tmp_path / "gui_tb.svg")
        assert tb_svg is not None and tb_svg.is_file()
        beh_xlsx = studio._export_behavior_xlsx_workbook(tmp_path / "gui_beh.xlsx")
        assert beh_xlsx is not None and beh_xlsx.is_file()

        # 3) Cohort tab: transition significance columns + HTML/MD report bundle + Excel workbook
        studio.cohort_manifest_edit.setText(str(manifest))
        studio.run_cohort_sync()
        assert studio.cohort_transitions_table.columnCount() == 8
        assert studio.export_cohort_report_btn.isEnabled()
        assert studio.export_cohort_xlsx_btn.isEnabled()

        bundle = studio._export_cohort_report_bundle(tmp_path / "gui_cohort_bundle")
        assert (
            bundle is not None and bundle["html"].is_file() and bundle["xlsx"].is_file()
        )
        c_xlsx = studio._export_cohort_xlsx_workbook(tmp_path / "gui_cohort.xlsx")
        assert c_xlsx is not None and c_xlsx.is_file()
    finally:
        dlg.shutdown()
        dlg.close()
