"""Deterministic regression tests for Workstream 4 behavior, stats, reporting, dominance, and simulation fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# 1. transitions.py: zero-diagonal permutation null & BH-FDR significance gate
# ---------------------------------------------------------------------------


def test_transitions_zero_diagonal_null_unbiased_and_fdr_gated() -> None:
    from annolid.behavior.time_budget import BehaviorInterval
    from annolid.behavior.transitions import (
        compute_observation_transition_permutations,
        compute_observation_transitions,
        export_transitions_graphviz_dot,
        render_transitions_svg,
    )

    # 1a. Deterministic 2-state alternating chain [A, B, A, B, ...]:
    # Under structural-zero-diagonal null (include_self_transitions=False),
    # A can only transition to B and B can only transition to A, so obs == exp and p == 1.0.
    for length in (20, 21):
        alt_seq = [
            BehaviorInterval("m1", "A" if i % 2 == 0 else "B", float(i), float(i) + 0.5)
            for i in range(length)
        ]
        rows = compute_observation_transition_permutations(
            alt_seq,
            n_permutations=200,
            seed=7,
            include_self_transitions=False,
        )
        assert len(rows) == 2
        for row in rows:
            assert row.expected_mean_count == pytest.approx(float(row.observed_count))
            assert row.expected_sd_count == pytest.approx(0.0)
            assert row.z_score == pytest.approx(0.0)
            assert row.p_value_two_sided == pytest.approx(1.0)
            assert row.q_value_bh == pytest.approx(1.0)
            assert row.significant is False
            assert row.direction == "ns"

    # 1b. Minimal 3-cycle [(A, B), (B, C), (C, A)]: 3-cycle moves prevent MCMC trapping.
    triad_seq = [
        BehaviorInterval("m1", "A", 0.0, 0.5),
        BehaviorInterval("m1", "B", 1.0, 1.5),
        BehaviorInterval("m1", "C", 2.0, 2.5),
        BehaviorInterval("m1", "A", 3.0, 3.5),
    ]
    triad_rows = compute_observation_transition_permutations(
        triad_seq,
        n_permutations=300,
        seed=11,
        include_self_transitions=False,
    )
    assert len(triad_rows) == 3
    for row in triad_rows:
        # Uniform over the 2 valid zero-diagonal matchings gives E[count] = 0.5
        assert 0.30 <= row.expected_mean_count <= 0.70
        assert row.significant is False

    # 1c. Strongly ordered 4-state cycle with include_self_transitions=False remains enriched
    cycle_behs = ["approach", "sniff", "attack", "retreat"] * 10
    cycle_seq = [
        BehaviorInterval("m1", b, float(i), float(i) + 0.5)
        for i, b in enumerate(cycle_behs)
    ]
    cycle_rows = compute_observation_transition_permutations(
        cycle_seq,
        n_permutations=300,
        seed=42,
        include_self_transitions=False,
    )
    by_pair = {(r.from_behavior, r.to_behavior): r for r in cycle_rows}
    for src, dst in [
        ("approach", "sniff"),
        ("sniff", "attack"),
        ("attack", "retreat"),
        ("retreat", "approach"),
    ]:
        row = by_pair[(src, dst)]
        assert row.observed_count >= 9
        # Expected count under zero-diagonal null is ~10/3 ≈ 3.33 (not shrunk further)
        assert 2.5 <= row.expected_mean_count <= 4.2
        assert row.q_value_bh < 0.05
        assert row.significant is True
        assert row.direction == "enriched"

    # 1d. Gate significant & direction strictly on BH-FDR q_val < alpha (not raw p_two < alpha).
    # Construct a sequence with many observed transitions so min(p_two) < alpha <= min(q_val).
    rng = np.random.default_rng(123)
    vocab = [f"B{i}" for i in range(6)]
    seq_tokens: list[str] = []
    # Mix mostly random transitions with a mild signal on B0 -> B1
    for step in range(90):
        if step % 9 == 0:
            seq_tokens.extend(["B0", "B1"])
        else:
            seq_tokens.append(vocab[int(rng.integers(0, len(vocab)))])
    mixed_seq = [
        BehaviorInterval("m1", b, float(i), float(i) + 0.4)
        for i, b in enumerate(seq_tokens)
    ]
    probe = compute_observation_transition_permutations(
        mixed_seq,
        n_permutations=300,
        seed=99,
        include_self_transitions=True,
        alpha=0.05,
    )
    gap_candidates = [r for r in probe if r.p_value_two_sided < r.q_value_bh]
    assert gap_candidates, "Expected multiple-testing inflation q_value_bh > p_two"
    target = gap_candidates[0]
    mid_alpha = 0.5 * (target.p_value_two_sided + target.q_value_bh)
    gated = compute_observation_transition_permutations(
        mixed_seq,
        n_permutations=300,
        seed=99,
        include_self_transitions=True,
        alpha=mid_alpha,
    )
    gated_row = next(
        r
        for r in gated
        if (r.from_behavior, r.to_behavior)
        == (target.from_behavior, target.to_behavior)
    )
    assert gated_row.p_value_two_sided < mid_alpha < gated_row.q_value_bh
    assert gated_row.significant is False
    assert gated_row.direction == "ns"

    # Non-significant edges must not receive significance stars in DOT or SVG exports
    edges = compute_observation_transitions(mixed_seq)
    dot = export_transitions_graphviz_dot(
        edges, significance_rows=[gated_row], min_probability=0.0
    )
    svg = render_transitions_svg(
        edges, significance_rows=[gated_row], min_probability=0.0
    )
    edge_sig_line = next(
        line
        for line in dot.splitlines()
        if f'"{gated_row.from_behavior}" -> "{gated_row.to_behavior}"' in line
    )
    assert "*" not in edge_sig_line
    assert f"({gated_row.direction})" in svg or f", {gated_row.direction})" in svg


# ---------------------------------------------------------------------------
# 2. stats.py: non-finite filtering & chi2_contingency_exact parity on 2x2
# ---------------------------------------------------------------------------


def test_stats_filters_non_finite_values_and_chi2_2x2_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.behavior import stats as bstats

    clean_a = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    clean_b = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    clean_c = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    dirty_b = np.array(
        [1.0, 2.0, 3.0, 4.0, 5.0, np.nan, np.inf, -np.inf, np.nan], dtype=np.float64
    )
    all_nonfinite = np.array([np.nan, np.inf, -np.inf], dtype=np.float64)

    for disable_scipy in (False, True):
        if disable_scipy:
            monkeypatch.setattr(bstats, "_scipy_stats", None)
        assert bstats.welch_t_test(clean_a, dirty_b) == pytest.approx(
            bstats.welch_t_test(clean_a, clean_b), abs=1e-12
        )
        assert bstats.welch_t_test(clean_a, all_nonfinite) == (0.0, 1.0)

        assert bstats.one_way_anova_exact([clean_a, dirty_b, clean_c]) == pytest.approx(
            bstats.one_way_anova_exact([clean_a, clean_b, clean_c]), abs=1e-12
        )
        assert bstats.one_way_anova_exact([clean_a, all_nonfinite]) == (0.0, 1.0)

        u_dirty, p_u_dirty = bstats.mann_whitney_u_exact(clean_a, dirty_b)
        u_clean, p_u_clean = bstats.mann_whitney_u_exact(clean_a, clean_b)
        assert (u_dirty, p_u_dirty) == pytest.approx((u_clean, p_u_clean), abs=1e-12)
        assert p_u_dirty == pytest.approx(1.0)
        assert bstats.mann_whitney_u_exact(clean_a, all_nonfinite) == (0.0, 1.0)

        h_dirty, p_h_dirty = bstats.kruskal_wallis_exact([clean_a, dirty_b, clean_c])
        h_clean, p_h_clean = bstats.kruskal_wallis_exact([clean_a, clean_b, clean_c])
        assert (h_dirty, p_h_dirty) == pytest.approx((h_clean, p_h_clean), abs=1e-12)
        assert p_h_dirty == pytest.approx(1.0)
        assert bstats.kruskal_wallis_exact([clean_a, all_nonfinite]) == (0.0, 1.0)

    # Restore SciPy and verify 2x2 Pearson chi-square parity with pure-NumPy fallback
    monkeypatch.undo()
    table_2x2 = np.array([[12, 5], [4, 15]], dtype=np.int64)
    p_scipy = bstats.chi2_contingency_exact(table_2x2)
    monkeypatch.setattr(bstats, "_scipy_stats", None)
    p_numpy = bstats.chi2_contingency_exact(table_2x2)
    assert p_scipy == pytest.approx(p_numpy, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. cohort_reporting.py: XML attribute escaping & sheet name sanitization
# ---------------------------------------------------------------------------


def test_cohort_reporting_xlsx_escapes_quotes_and_sanitizes_sheet_names(
    tmp_path: Path,
) -> None:
    from annolid.behavior.cohort_reporting import (
        _clean_xml_text,
        _sanitize_sheet_name,
        write_xlsx_sheets,
    )

    cleaned = _clean_xml_text("A \"quoted\" & 'single' <tag>\x00")
    assert "&quot;" in cleaned
    assert "&apos;" in cleaned
    assert "&amp;" in cleaned
    assert "&lt;tag&gt;" in cleaned
    assert '"' not in cleaned
    assert "'" not in cleaned
    assert "\x00" not in cleaned

    used: set[str] = set()
    s1 = _sanitize_sheet_name('Run "Alpha" / 1', used)
    assert '"' not in s1
    assert "/" not in s1

    xlsx_path = write_xlsx_sheets(
        tmp_path / "quoted_sheets.xlsx",
        [
            ('Group "A" & B', ['Col "1"', "Note's"], [['Val "x"', "O'Brien & <Co>"]]),
            ("'LeadingQuote'", ["Metric"], [[1.25]]),
        ],
    )
    assert xlsx_path.is_file()
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        wb_xml = zf.read("xl/workbook.xml")
        wb_root = ET.fromstring(wb_xml)
        sheets = [
            el.attrib["name"]
            for el in wb_root.iter(
                "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet"
            )
        ]
        assert len(sheets) == 2
        assert all('"' not in name for name in sheets)
        for idx in (1, 2):
            ws_root = ET.fromstring(zf.read(f"xl/worksheets/sheet{idx}.xml"))
            assert ws_root.tag.endswith("worksheet")


# ---------------------------------------------------------------------------
# 4. keypoint_moseq_analysis.py: 3+-group omnibus labeling & post-hoc contrasts
# ---------------------------------------------------------------------------


def test_keypoint_moseq_three_group_omnibus_not_mislabeled_as_pairwise() -> None:
    from annolid.behavior.keypoint_moseq_analysis import (
        MoSeqProjectResults,
        MoSeqRecordingResult,
        compare_syllable_groups,
        compute_syllable_dendrogram,
        compute_syllable_stats,
        compute_syllable_trajectories,
        compute_syllable_transitions,
        render_keypoint_moseq_html_report,
    )

    def _rec(name: str, group: str, syls: list[int]) -> MoSeqRecordingResult:
        arr = np.asarray(syls, dtype=np.int64)
        n = arr.size
        return MoSeqRecordingResult(
            name=name,
            group=group,
            fps=10.0,
            frames=np.arange(n, dtype=np.int64),
            syllable=arr,
            latent_state=np.zeros((n, 2), dtype=np.float64),
            centroid=np.zeros((n, 2), dtype=np.float64),
            heading=np.zeros((n,), dtype=np.float64),
            linear_velocity=np.ones((n,), dtype=np.float64),
            angular_velocity=np.zeros((n,), dtype=np.float64),
        )

    # 3 distinct groups where Group A & Group B are identical (0.10 usage of syl 1),
    # while Group C is strongly elevated (0.80 usage of syl 1).
    # Previously, groups[0] vs groups[1] showed "A vs B" with log2FC=0 even though omnibus p << 0.05!
    recs = {
        "a1": _rec("a1", "A", [1] * 2 + [0] * 18),
        "a2": _rec("a2", "A", [1] * 2 + [0] * 18),
        "a3": _rec("a3", "A", [1] * 3 + [0] * 17),
        "b1": _rec("b1", "B", [1] * 2 + [0] * 18),
        "b2": _rec("b2", "B", [1] * 2 + [0] * 18),
        "b3": _rec("b3", "B", [1] * 3 + [0] * 17),
        "c1": _rec("c1", "C", [1] * 16 + [0] * 4),
        "c2": _rec("c2", "C", [1] * 17 + [0] * 3),
        "c3": _rec("c3", "C", [1] * 15 + [0] * 5),
    }
    proj = MoSeqProjectResults(
        bodyparts=("nose", "tail"),
        skeleton=(("nose", "tail"),),
        recordings=recs,
        fps=10.0,
    )

    for nonparametric, expected_test in (
        (True, "Kruskal-Wallis H"),
        (False, "One-way ANOVA"),
    ):
        rows = compare_syllable_groups(proj, nonparametric=nonparametric)
        row_1 = next(r for r in rows if r.syllable == 1)
        assert row_1.comparison_type == "omnibus"
        assert row_1.groups == ("A", "B", "C")
        assert row_1.test_name == expected_test
        assert row_1.comparison_label() == "A vs B vs C"
        assert f"{row_1.group_a} vs {row_1.group_b}" == "A vs B vs C"
        assert set(row_1.group_means.keys()) == {"A", "B", "C"}
        assert row_1.group_means["C"] > 0.7
        assert row_1.group_means["A"] < 0.2
        assert row_1.log2_fc == 0.0
        assert row_1.cohens_d == 0.0
        assert len(row_1.posthoc) == 3

        payload = row_1.to_dict()
        assert payload["comparison_type"] == "omnibus"
        assert payload["comparison"] == "A vs B vs C"
        assert payload["mean_a"] is None
        assert payload["mean_b"] is None
        assert payload["log2_fc"] is None
        assert payload["cohens_d"] is None
        assert len(payload["posthoc"]) == 3

    stats_rows = compute_syllable_stats(proj)
    dend = compute_syllable_dendrogram(compute_syllable_trajectories(proj))
    trans = compute_syllable_transitions(proj)
    html_doc = render_keypoint_moseq_html_report(
        proj,
        stats_rows=stats_rows,
        dendrogram=dend,
        transitions=trans,
        comparisons=compare_syllable_groups(proj, nonparametric=True),
    )
    assert "A vs B vs C" in html_doc
    assert "Cohort Group Comparisons (Omnibus)" in html_doc
    assert "Post-Hoc Pairwise Contrasts" in html_doc
    assert "<th>Mean A</th>" not in html_doc
    assert "<th>log2FC</th>" not in html_doc


# ---------------------------------------------------------------------------
# 5. polygon_frame_classifier.py & polygon_classifier_workflow.py
# ---------------------------------------------------------------------------


def test_polygon_dataset_all_nan_column_unsorted_frame_number_and_convnet_smoothing(
    tmp_path: Path,
) -> None:
    import torch
    from annolid.behavior.models.polygon_frame_classifier import (
        ImprovedFrameLabelConvNet,
        ModelConfig,
        PolygonFeatureConfig,
        PolygonFrameDataset,
    )
    from annolid.behavior.polygon_classifier_workflow import (
        predict_polygon_classifier_csv,
    )

    # 5a. Empty / all-NaN polygon column must not raise ValueError in _infer_polygon_lengths
    nan_df = pd.DataFrame(
        {
            "video": ["v1", "v1", "v1"],
            "frame_number": [2, 0, 1],
            "label": ["bg", "walk", "bg"],
            "intruder_features": [np.nan, np.nan, np.nan],
            "resident_features": ["[1.0, 2.0]", "[3.0, 4.0]", "[5.0, 6.0]"],
        }
    )
    nan_csv = tmp_path / "all_nan_unsorted.csv"
    nan_df.to_csv(nan_csv, index=False)

    ds = PolygonFrameDataset(
        nan_csv,
        PolygonFeatureConfig(
            polygon_cols=("intruder_features", "resident_features"),
            extra_cols=(),
            compute_dynamic_features=False,
            normalize_features=False,
        ),
        window_size=1,
    )
    assert ds.polygon_lengths["intruder_features"] == 0
    assert ds.polygon_lengths["resident_features"] == 2
    # Must be sorted by frame_number: [0 (walk), 1 (bg), 2 (bg)] with resident_features [3,4], [5,6], [1,2]
    assert ds.video_features["v1"][:, 0].tolist() == [3.0, 5.0, 1.0]
    assert [ds.index_to_label[int(lbl)] for lbl in ds.video_labels["v1"]] == [
        "walk",
        "bg",
        "bg",
    ]

    # 5b. Unsorted frame_number (no `frame` column) + gap-aware ConvNet smoothing_window
    # Contiguous run 1: frames 0, 1, 2, 3, 4 (all low x=0.0 EXCEPT 1-frame spike x=10.0 at frame 2)
    # Gap to contiguous run 2: frames 50, 51, 52 (all high x=10.0)
    rows = [
        {"video": "v1", "frame_number": 52, "poly_features": "[10.0, 0.0]"},
        {"video": "v1", "frame_number": 2, "poly_features": "[10.0, 0.0]"},
        {"video": "v1", "frame_number": 0, "poly_features": "[0.0, 0.0]"},
        {"video": "v1", "frame_number": 4, "poly_features": "[0.0, 0.0]"},
        {"video": "v1", "frame_number": 50, "poly_features": "[10.0, 0.0]"},
        {"video": "v1", "frame_number": 1, "poly_features": "[0.0, 0.0]"},
        {"video": "v1", "frame_number": 51, "poly_features": "[10.0, 0.0]"},
        {"video": "v1", "frame_number": 3, "poly_features": "[0.0, 0.0]"},
    ]
    infer_csv = tmp_path / "unsorted_gapped.csv"
    pd.DataFrame(rows).to_csv(infer_csv, index=False)

    fcfg = PolygonFeatureConfig(
        polygon_cols=("poly_features",),
        extra_cols=(),
        polygon_pad_len={"poly_features": 2},
        compute_dynamic_features=False,
        compute_motion_index=False,
        normalize_features=False,
    )
    mcfg = ModelConfig(
        window_size=1,
        hidden_dim=2,
        kernel_size=1,
        num_residual_blocks=0,
        dropout=0.0,
        use_attention=False,
    )
    # Build deterministic linear-like ConvNet whose logit[1] - logit[0] increases sharply with feature[0]
    feature_dim = 2 + 8  # poly_features(2) + _relative_features(8)
    model = ImprovedFrameLabelConvNet(
        feature_dim=feature_dim,
        num_classes=2,
        window_size=1,
        hidden_dim=2,
        kernel_size=1,
        num_residual_blocks=0,
        dropout=0.0,
        use_attention=False,
    )
    with torch.no_grad():
        model.initial_conv.weight.zero_()
        model.initial_conv.weight[0, 0, 0] = -1.0
        model.initial_conv.weight[1, 0, 0] = 1.0
        model.initial_bn.weight.fill_(1.0)
        model.initial_bn.bias.zero_()
        model.initial_bn.running_mean.zero_()
        model.initial_bn.running_var.fill_(1.0)
        model.fc.weight.zero_()
        model.fc.weight[0, 0] = 1.0
        model.fc.weight[1, 1] = 1.0
        model.fc.bias[0] = 4.0
        model.fc.bias[1] = -4.0

    ckpt = tmp_path / "convnet.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "label_to_index": {"bg": 0, "attack": 1},
            "feature_config": fcfg,
            "model_config": mcfg,
            "polygon_lengths": {"poly_features": 2},
            "feature_dim": feature_dim,
            "normalization": None,
        },
        ckpt,
    )

    raw_out = predict_polygon_classifier_csv(
        feature_csv=infer_csv,
        checkpoint_path=ckpt,
        output_csv=tmp_path / "pred_raw.csv",
        device="cpu",
        smoothing_window=1,
    )
    raw_df = pd.read_csv(raw_out.output_csv)
    assert raw_df["frame_number"].tolist() == [0, 1, 2, 3, 4, 50, 51, 52]
    # Frame 2 (spike) is predicted as "attack" without smoothing; frames 0,1,3,4 are "bg"; 50,51,52 are "attack"
    assert raw_df["predicted_label"].tolist() == [
        "bg",
        "bg",
        "attack",
        "bg",
        "bg",
        "attack",
        "attack",
        "attack",
    ]

    smooth_out = predict_polygon_classifier_csv(
        feature_csv=infer_csv,
        checkpoint_path=ckpt,
        output_csv=tmp_path / "pred_smooth.csv",
        device="cpu",
        smoothing_window=3,
    )
    smooth_df = pd.read_csv(smooth_out.output_csv)
    assert smooth_df["frame_number"].tolist() == [0, 1, 2, 3, 4, 50, 51, 52]
    # 1-frame spike at frame 2 is smoothed back to "bg"
    assert (
        smooth_df.loc[smooth_df["frame_number"] == 2, "predicted_label"].item() == "bg"
    )
    # Gap-aware: frame 4 (end of run 1) and frame 50 (start of run 2) must NOT bleed across gap
    raw_p4_attack = float(raw_df.loc[raw_df["frame_number"] == 4, "prob_attack"].item())
    raw_p50_attack = float(
        raw_df.loc[raw_df["frame_number"] == 50, "prob_attack"].item()
    )
    p4_attack = float(
        smooth_df.loc[smooth_df["frame_number"] == 4, "prob_attack"].item()
    )
    p50_attack = float(
        smooth_df.loc[smooth_df["frame_number"] == 50, "prob_attack"].item()
    )
    assert p4_attack == pytest.approx(raw_p4_attack, abs=1e-6)
    assert p50_attack == pytest.approx(raw_p50_attack, abs=1e-6)
    assert p4_attack < 0.05
    assert p50_attack > 0.85


# ---------------------------------------------------------------------------
# 6. social_hierarchy.py: consistent filtering of zero/negative weights
# ---------------------------------------------------------------------------


def test_social_hierarchy_ignores_non_positive_weights_consistently() -> None:
    from annolid.behavior.social_hierarchy import (
        DirectedInteraction,
        SocialHierarchyError,
        analyze_social_hierarchy,
    )

    positive_only = [
        DirectedInteraction("Alpha", "Beta", timestamp_s=1.0, weight=1.0),
        DirectedInteraction("Alpha", "Beta", timestamp_s=2.0, weight=1.0),
    ]
    with_zero_and_neg = [
        *positive_only,
        DirectedInteraction("Beta", "Alpha", timestamp_s=3.0, weight=0.0),
        DirectedInteraction("Beta", "Alpha", timestamp_s=4.0, weight=0.0),
        DirectedInteraction("Beta", "Alpha", timestamp_s=5.0, weight=-3.0),
        DirectedInteraction("Beta", "Alpha", timestamp_s=6.0, weight=float("nan")),
    ]

    rep_clean = analyze_social_hierarchy(positive_only)
    rep_mixed = analyze_social_hierarchy(with_zero_and_neg)

    assert rep_mixed.interaction_count == rep_clean.interaction_count == 2
    assert rep_mixed.elo_stability == pytest.approx(rep_clean.elo_stability)
    assert rep_mixed.sociomatrix == rep_clean.sociomatrix
    assert [r.to_dict() for r in rep_mixed.individuals] == [
        r.to_dict() for r in rep_clean.individuals
    ]
    assert rep_mixed.individuals[0].subject == "Alpha"
    assert rep_mixed.individuals[0].elo_rating > rep_mixed.individuals[1].elo_rating

    with pytest.raises(SocialHierarchyError):
        analyze_social_hierarchy(
            [
                DirectedInteraction("Alpha", "Beta", timestamp_s=1.0, weight=0.0),
                DirectedInteraction("Beta", "Alpha", timestamp_s=2.0, weight=-1.0),
            ]
        )


# ---------------------------------------------------------------------------
# 7. unified_reporting_html.py: embed trajectory_plot & activity_budget_plot
# ---------------------------------------------------------------------------


def test_unified_reporting_html_embeds_trajectory_and_activity_budget_plots(
    tmp_path: Path,
) -> None:
    from annolid.services.unified_reporting import build_unified_analysis_report
    from annolid.services.unified_reporting_html import _render_kinematics_section

    html_frag = _render_kinematics_section(
        {"instances": [{"instance": "m1", "total_distance_px": 100.0}]},
        svg_trajectory="",
        svg_activity="",
        kinematics_plots={
            "trajectory_plot": "data:image/svg+xml;base64,VHJhag==",
            "activity_budget_plot": "data:image/svg+xml;base64,QWN0",
            "speed_plot": "data:image/png;base64,U3Bk",
        },
    )
    assert 'src="data:image/svg+xml;base64,VHJhag=="' in html_frag
    assert 'src="data:image/svg+xml;base64,QWN0"' in html_frag
    assert 'src="data:image/png;base64,U3Bk"' in html_frag

    # End-to-end report with include_plots=True embeds generated kinematics plot URIs in HTML
    csv_path = tmp_path / "track_plots.csv"
    rows = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(15):
        cx = 20.0 + f * 4.0
        rows.append(f"{f},m1,{cx - 5},45,{cx + 5},55,{cx},50,0.95")
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    artifacts = build_unified_analysis_report(
        csv_path,
        fps=10.0,
        output_dir=tmp_path / "uni_plots",
        include_plots=True,
    )
    html_text = artifacts.html_path.read_text(encoding="utf-8")
    assert 'class="plot-embed"' in html_text
    assert 'alt="Trajectory Plot"' in html_text
    assert 'alt="Activity Budget Plot"' in html_text


# ---------------------------------------------------------------------------
# 8. mouse_mujoco_dominance.py: FPCT harvester cues, corridor_w XML, triad subjects
# ---------------------------------------------------------------------------


def test_mouse_mujoco_dominance_cues_corridor_xml_and_triad_subjects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mujoco = pytest.importorskip("mujoco")
    from annolid.simulation import mouse_mujoco_dominance as dom_mod
    from annolid.simulation.mouse_mujoco_tasks import MouseBehaviorTaskConfig

    # 8a. build_dominance_task_scene_spec accepts corridor_w directly without corrupting XML
    cfg = MouseBehaviorTaskConfig(task="tube_test", seed=7)
    _agents, xml, ctx = dom_mod.build_dominance_task_scene_spec(
        "tube_test",
        strain="agouti",
        partner_strain="c57bl6",
        cfg=cfg,
        rng=np.random.default_rng(7),
        corridor_w=0.019,
    )
    assert ctx["corridor_w"] == pytest.approx(0.019)
    root = ET.fromstring(xml)
    geoms = {el.attrib.get("name"): el.attrib for el in root.iter("geom")}
    assert geoms["tube_wall_north"]["pos"].split()[1] == "0.0240"
    assert geoms["tube_wall_south"]["pos"].split()[1] == "-0.0240"
    assert geoms["tube_wall_west"]["size"].split()[1] == "0.0290"
    assert geoms["tube_wall_east"]["size"].split()[1] == "0.0290"
    assert geoms["tube_midline_mark"]["size"].split()[1] == "0.0190"
    # Verify m0_eye geoms (or any eye geom) are untouched when corridor_w != 0.025
    _, xml_default, _ = dom_mod.build_dominance_task_scene_spec(
        "tube_test",
        strain="agouti",
        partner_strain="c57bl6",
        cfg=cfg,
        rng=np.random.default_rng(7),
    )
    default_geoms = {
        el.attrib.get("name"): el.attrib
        for el in ET.fromstring(xml_default).iter("geom")
    }
    for gname, attrs in default_geoms.items():
        if gname and "eye" in gname:
            assert geoms[gname] == attrs

    # 8b. compute_dominance_whole_brain_cues honors actual pellet_harvester even when block reverses
    _, fpct_xml, fpct_ctx = dom_mod.build_dominance_task_scene_spec(
        "fpct_competition",
        strain="agouti",
        partner_strain="c57bl6",
        cfg=MouseBehaviorTaskConfig(task="fpct_competition", seed=7),
        rng=np.random.default_rng(7),
    )
    model = mujoco.MjModel.from_xml_string(fpct_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid_blk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "movable_block")
    # Force block_x > +0.025 (reversed in favor of left) after contender_right already harvested!
    data.xpos[bid_blk, 0] = 0.045

    controller = SimpleNamespace(
        task="fpct_competition",
        dominant_side="left",
        ctx=fpct_ctx,
        pellet_harvested=True,
        pellet_harvester="contender_right",
        pellet_harvest_latency_sec=1.5,
    )
    poses = [
        {
            "pos": np.array([-0.03, 0.0, 0.024]),
            "nose_pos": np.array([-0.01, 0.0, 0.024]),
            "yaw": 0.0,
        },
        {
            "pos": np.array([0.03, 0.0, 0.024]),
            "nose_pos": np.array([0.01, 0.0, 0.024]),
            "yaw": np.pi,
        },
    ]
    # agent_idx=1 (contender_right) IS the harvester -> high olfactory reward, near_target=True, threat=0.0
    olf_l_r, olf_r_r, threat_r, _nov_r, _gb_r, near_r = (
        dom_mod.compute_dominance_whole_brain_cues(
            controller, agent_idx=1, poses=poses, t_sec=2.0, model=model, data=data
        )
    )
    assert near_r is True
    assert threat_r == 0.0
    assert olf_l_r == pytest.approx(2.15)
    assert olf_r_r == pytest.approx(2.15)

    # agent_idx=0 (contender_left) is NOT the harvester -> must not get near_target=True
    olf_l_l, olf_r_l, threat_l, _nov_l, _gb_l, near_l = (
        dom_mod.compute_dominance_whole_brain_cues(
            controller, agent_idx=0, poses=poses, t_sec=2.0, model=model, data=data
        )
    )
    assert near_l is False
    assert threat_l == pytest.approx(0.72)
    assert olf_l_l == pytest.approx(0.15)
    assert olf_r_l == pytest.approx(0.15)

    # 8c. run_whole_brain_dominance_triad_experiment keeps all-draw subjects via subjects=subjects
    def _fake_dyad_trial(**kwargs: object) -> dict[str, object]:
        left_s = str(kwargs["left_subject"])
        right_s = str(kwargs["right_subject"])
        task = str(kwargs["task"])
        if "Gamma" in (left_s, right_s):
            winner, loser, side = "draw", "draw", "draw"
        else:
            winner, loser, side = left_s, right_s, "left"
        return {
            "task": task,
            "left_subject": left_s,
            "right_subject": right_s,
            "left_perturbed": bool(kwargs["left_perturbations"]),
            "right_perturbed": bool(kwargs["right_perturbations"]),
            "winner": winner,
            "loser": loser,
            "winner_side": side,
            "block_displacement_x_m": 0.0,
            "left_advance_m": 0.0,
            "right_advance_m": 0.0,
            "centerline_end_x_m": 0.0,
            "min_dx_m": 0.05,
            "max_roll_rad": [0.0, 0.0],
            "left_mean_snr_lr": [0.1, 0.1],
            "right_mean_snr_lr": [0.1, 0.1],
            "left_mean_scm_asym": 0.0,
            "right_mean_scm_asym": 0.0,
        }

    monkeypatch.setattr(
        dom_mod, "_run_symmetric_whole_brain_dyad_trial", _fake_dyad_trial
    )
    exp = dom_mod.run_whole_brain_dominance_triad_experiment(
        tasks=("fpct_competition",),
        counterbalance_sides=False,
        include_recovery=False,
        duration_sec=1.0,
        seed=7,
    )
    for sess_key, ranks in exp["session_rankings"].items():
        assert set(ranks.keys()) == {"Alpha", "Beta", "Gamma"}, (
            f"All-draw subject Gamma dropped from {sess_key}: {ranks}"
        )


# ---------------------------------------------------------------------------
# 9. behavior_timeline_agent.py & segmentation_agent/agent.py
# ---------------------------------------------------------------------------


def test_smooth_timeline_suppresses_single_frame_spike_and_preserves_bout() -> None:
    from annolid.agents.behavior_timeline_agent import smooth_timeline

    # 1-frame noise spike in a 5-frame window must be divided by window length (0.9 / 5 = 0.18 < 0.5)
    spike = [[], [], [("attack", 0.9)], [], []]
    smoothed_spike = smooth_timeline(spike, window=5, min_conf=0.5)
    assert smoothed_spike == [[], [], [], [], []]

    # Exact average when min_conf=0.0 checks normalization by full window length (end - start)
    smoothed_all = smooth_timeline(spike, window=5, min_conf=0.0)
    assert dict(smoothed_all[0])["attack"] == pytest.approx(0.9 / 3.0)
    assert dict(smoothed_all[2])["attack"] == pytest.approx(0.9 / 5.0)

    # Sustained behavior across all frames keeps full confidence
    sustained = [[("groom", 0.8)] for _ in range(5)]
    smoothed_bout = smooth_timeline(sustained, window=3, min_conf=0.5)
    assert all(
        len(step) == 1 and step[0][0] == "groom" and step[0][1] == pytest.approx(0.8)
        for step in smoothed_bout
    )


def test_segmentation_agent_does_not_double_count_matching_label_and_meta_event() -> (
    None
):
    from annolid.agents.segmentation_agent.agent import BehaviorSegmentationAgent
    from annolid.domain.behavior_agent import TaskPlan, TrackArtifact

    agent = BehaviorSegmentationAgent()
    plan = TaskPlan(assay_type="aggression")
    artifacts = [
        # Same sub-event in both label and meta["event_type"]
        TrackArtifact(
            artifact_id="a1",
            frame_index=10,
            track_id="m1",
            label="attack",
            meta={"event_type": "attack", "count": 2},
        ),
        # Alias match between label and meta["event_type"]
        TrackArtifact(
            artifact_id="a2",
            frame_index=12,
            track_id="m1",
            label="slap in the face",
            meta={"event_type": "slap_face", "count": 3},
        ),
        # Non-aggression label with valid meta["event_type"] must still be captured
        TrackArtifact(
            artifact_id="a3",
            frame_index=14,
            track_id="m2",
            label="mouse_2",
            meta={"event_type": "run_away", "count": 1},
        ),
    ]

    result = agent.segment(plan=plan, artifacts=artifacts)
    assert len(result.segments) == 1
    sub_events = result.segments[0].sub_events
    # Exactly one sub-event per matching artifact (never double-counted!)
    by_artifact = {ev.meta["artifact_id"]: ev for ev in sub_events}
    assert len(sub_events) == len(by_artifact)
    assert by_artifact["a2"].event_type == "slap_face"
    assert by_artifact["a2"].count == 3
    assert by_artifact["a3"].event_type == "run_away"
    assert by_artifact["a3"].count == 1
    # If "attack" normalizes to an aggression sub-event, it must appear once (not twice)
    assert sum(1 for ev in sub_events if ev.meta["artifact_id"] == "a1") <= 1
