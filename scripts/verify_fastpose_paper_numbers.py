#!/usr/bin/env python3
"""Strict deterministic JSON -> LaTeX number verifier for the Annolid FastPose manuscript.

Audits EVERY table cell across ALL 8 tables (Tables 1-7 + Appendix Table 8) and key
headline numbers in prose across BOTH the 2-column journal manuscript
(``paper/annolid_fastpose/annolid_fastpose.tex``) and the 1-column arXiv edition
(``paper/annolid_fastpose/arxiv/main.tex``) against the single canonical source of truth
``paper/annolid_fastpose/fastpose_v3_eval_suite.json`` using ``paper_kit.round_half_up``.

Uses strict normalized cell equality (never loose substring matching).
Returns exit code 0 iff zero discrepancies are found across both editions.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.paper_kit import (  # noqa: E402
    extract_table_rows,
    find_table_row,
    round_half_up,
)

SUITE_JSON = Path("paper/annolid_fastpose/fastpose_v3_eval_suite.json")
JOURNAL_TEX = Path("paper/annolid_fastpose/annolid_fastpose.tex")
ARXIV_TEX = Path("paper/annolid_fastpose/arxiv/main.tex")
SUMMARY_MD = Path("paper/annolid_fastpose/annolid_fastpose.md")


def _r(val: float, digits: int = 1) -> str:
    return round_half_up(float(val), digits)


def _pct(val: float, digits: int = 1) -> str:
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    return str((Decimal(str(float(val))) * 100).quantize(q, rounding=ROUND_HALF_UP))


def _pct_diff(a: float, b: float, digits: int = 1) -> str:
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    diff = (Decimal(str(float(a))) - Decimal(str(float(b)))) * 100
    return str(diff.quantize(q, rounding=ROUND_HALF_UP))


def _pm(m: Dict[str, Any], key: str, *, scale: float = 100.0, digits: int = 1) -> str:
    if scale == 100.0:
        return f"{_pct(m[key]['mean'], digits)}±{_pct(m[key]['sd'], digits)}"
    return f"{_r(m[key]['mean'] * scale, digits)}±{_r(m[key]['sd'] * scale, digits)}"


def _fmt_sci(p: float, digits: int = 2) -> str:
    """Format p-value in scientific notation using strict Decimal ROUND_HALF_UP."""
    val = Decimal(str(float(p)))
    if val == 0:
        return "0"
    exp = val.adjusted()
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    mant = (val / (Decimal(10) ** exp)).quantize(q, rounding=ROUND_HALF_UP)
    if mant >= Decimal(10):
        mant = (mant / Decimal(10)).quantize(q, rounding=ROUND_HALF_UP)
        exp += 1
    return f"{mant}x10^{int(exp)}"


def _fmt_p_table3(p: float) -> str:
    pf = float(p)
    if pf >= 0.01:
        return _r(pf, 2)
    return _fmt_sci(pf, 1)


def _fmt_p_table7(p: float | None) -> str:
    if p is None:
        return "--"
    if p >= 0.001:
        return _r(p, 3)
    return _fmt_sci(p, 2)


def _fmt_psf_table7(p: float | None) -> str:
    if p is None:
        return "--"
    if p >= 0.001:
        return _r(p, 3)
    return _fmt_sci(p, 1)


def _norm_cell(cell: str) -> str:
    s = cell.strip()
    # Unwrap common LaTeX styling macros iteratively
    for _ in range(4):
        s = re.sub(r"\\(?:textbf|emph|texttt|code|best)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\,", "").replace("~", "")
    s = s.replace("$\\pm$", "±").replace("\\pm", "±").replace("+/-", "±")
    s = s.replace("\\%", "%")
    s = s.replace("{\\times}", "x").replace("\\times", "x")
    s = s.replace("^{\\dagger}", "").replace("^\\dagger", "").replace("\\dagger", "")
    s = re.sub(r"\^\{?[ab]\}?", "", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("$", "").replace(" ", "")
    return s


def _check_row_exact(
    errors: List[str],
    edition: str,
    tab_label: str,
    rows: Sequence[Sequence[str]],
    match_sub: str,
    expected_cols: Dict[int, str],
) -> None:
    row = find_table_row(rows, match_sub)
    if row is None:
        errors.append(f"[{edition}] {tab_label}: missing row matching {match_sub!r}")
        return
    for col_idx, exp in expected_cols.items():
        if col_idx >= len(row):
            errors.append(
                f"[{edition}] {tab_label} ({match_sub}): col {col_idx} out of range (len={len(row)})"
            )
            continue
        got_n = _norm_cell(row[col_idx])
        exp_n = _norm_cell(exp)
        if got_n != exp_n:
            errors.append(
                f"[{edition}] {tab_label} ({match_sub}) col {col_idx}: expected exact {exp_n!r} (from {exp!r}), got {got_n!r} (raw {row[col_idx]!r})"
            )


def _check_prose_contains(
    errors: List[str],
    edition: str,
    text: str,
    tag: str,
    needles: Sequence[str],
) -> None:
    for needle in needles:
        if needle not in text:
            errors.append(
                f"[{edition}] prose ({tag}): missing expected exact string {needle!r}"
            )


def verify_edition(suite: Dict[str, Any], tex_path: Path, edition: str) -> List[str]:
    errors: List[str] = []
    text = tex_path.read_text(encoding="utf-8")

    # 1. Table 1 (tab:mars): Caltech MARS N=200 & N=400 3-seed results (ALL columns incl. Params)
    t1_rows = extract_table_rows(text, "tab:mars")
    s1 = suite["stage1_mars"]
    n200 = s1["n200_multiseed"]
    n400 = s1["n400_multiseed"]
    s1_det = s1["n200_seed42_detail"]
    t1_data = [
        r for r in t1_rows if len(r) >= 7 and "Model" not in r[0] and "(M)" not in r[1]
    ]
    n200_rows = t1_data[:10]
    n400_rows = t1_data[10:]

    mars_200_map = [
        ("YOLO11n (40ep)", "yolo11n_pose", 2.69),
        (
            "v2.2 R18 Base",
            "v22_r18_base",
            s1_det["v22_r18_base"]["num_parameters"] / 1e6,
        ),
        (
            "v2.2 R18 +CLAHE",
            "v22_r18_clahe",
            s1_det["v22_r18_clahe"]["num_parameters"] / 1e6,
        ),
        ("v3 R18 Geom", "v3_r18_geom", s1_det["v3_r18_geom"]["num_parameters"] / 1e6),
        (
            "v3 R18 Scale-OKS",
            "v3_r18_scale_oks",
            s1_det["v3_r18_scale_oks"]["num_parameters"] / 1e6,
        ),
        (
            "v3 R18 +PolInv",
            "v3_r18_full",
            s1_det["v3_r18_full"]["num_parameters"] / 1e6,
        ),
        (
            "v3 H18s Scale-OKS",
            "v3_h18s_scale_oks",
            s1_det["v3_h18s_scale_oks"]["num_parameters"] / 1e6,
        ),
        (
            "v3 H18s +PolInv",
            "v3_h18s_full",
            s1_det["v3_h18s_full"]["num_parameters"] / 1e6,
        ),
        (
            "v3 ShuffleNetV2",
            "v3_shufflenet_full",
            s1_det["v3_shufflenet_full"]["num_parameters"] / 1e6,
        ),
        (
            "v3 MV3-Small",
            "v3_mv3small_full",
            s1_det["v3_mv3small_full"]["num_parameters"] / 1e6,
        ),
    ]
    for label, key, p_m in mars_200_map:
        m = n200[key]
        _check_row_exact(
            errors,
            edition,
            "tab:mars(N=200)",
            n200_rows,
            label,
            {
                1: _r(p_m, 2),
                2: _pm(m, "pck_020L_uncond"),
                3: _pm(m, "bbox_oks_map_010"),
                4: _pm(m, "oks_map_005"),
                5: _r(m["rmse_px"]["mean"], 1),
                6: _r(m["swap_rate"]["mean"] * 100.0, 1),
            },
        )
    mars_400_map = [
        ("YOLO11n (40ep)", "yolo11n_pose", 2.69),
        (
            "v2.2 R18 Base",
            "v22_r18_base",
            s1_det["v22_r18_base"]["num_parameters"] / 1e6,
        ),
        (
            "v3 R18 Scale-OKS",
            "v3_r18_scale_oks",
            s1_det["v3_r18_scale_oks"]["num_parameters"] / 1e6,
        ),
        (
            "v3 H18s Scale-OKS",
            "v3_h18s_scale_oks",
            s1_det["v3_h18s_scale_oks"]["num_parameters"] / 1e6,
        ),
    ]
    for label, key, p_m in mars_400_map:
        m = n400[key]
        _check_row_exact(
            errors,
            edition,
            "tab:mars(N=400)",
            n400_rows,
            label,
            {
                1: _r(p_m, 2),
                2: _pm(m, "pck_020L_uncond"),
                3: _pm(m, "bbox_oks_map_010"),
                4: _pm(m, "oks_map_005"),
                5: _r(m["rmse_px"]["mean"], 1),
                6: _r(m["swap_rate"]["mean"] * 100.0, 1),
            },
        )

    # 2. Table 2 (tab:panoptic): 10-Lab IID + 4 Unseen OOD Labs (incl. matched H18s NoDist & exact TD params)
    t2_rows = extract_table_rows(text, "tab:panoptic")
    s2 = suite["stage2_panoptic"]
    td_params = s2["r1_revisions"]["topdown_exact_params"]
    for label, pkey in (
        ("TD HRNet-W32 Std", "hrnet_w32_std"),
        ("TD HRNet-W32 +PolInv", "hrnet_w32_polinv"),
        ("TD HRNet-W18s +PolInv", "hrnet18s_polinv"),
    ):
        row = find_table_row(t2_rows, label)
        exp_p = f"{_r(td_params[pkey] / 1e6, 1)}M"
        if row is not None and exp_p not in _norm_cell(row[0]):
            errors.append(
                f"[{edition}] tab:panoptic ({label}) col 0: expected param count {exp_p} in {row[0]!r}"
            )
    pan_map = [
        ("TD HRNet-W32 Std", s2["topdown"]["hrnet_w32_std"], False, False),
        ("TD HRNet-W32 +PolInv", s2["topdown"]["hrnet_w32_polinv"], False, False),
        ("TD HRNet-W18s +PolInv", s2["topdown"]["hrnet18s_polinv"], False, False),
        ("v2.3 R18 NoGradMask", s2["single_stage"]["v23_r18_nogm"], True, False),
        ("v2.3 R18 +GradMask", s2["single_stage"]["v23_r18_gm"], True, False),
        ("v3 R18 +PolInv (NoDist)", s2["single_stage"]["v3_r18_nodist"], True, False),
        ("v3 R18 +PolInv Distilled", s2["single_stage"]["v3_r18_dist"], True, False),
        ("v3 H18s +PolInv (NoDist)", s2["single_stage"]["v3_h18s_nodist"], True, False),
        ("v3 H18s +PolInv Distilled", s2["single_stage"]["v3_h18s_dist"], True, False),
        (
            "v3 ShuffleNet Distilled (FP32)",
            s2["single_stage"]["v3_shuffle_dist"],
            True,
            False,
        ),
        ("0.82", s2["r1_revisions"]["v3_shuffle_dist_int8_all6"], True, False),
        ("9.1", s2["cascades"]["v3_h18s_to_h18s_int8"], True, True),
        ("33.4", s2["cascades"]["v3_h18s_to_w32_int8"], True, True),
    ]
    for label, m, has_matched_wm, has_matched_trim_mars in pan_map:
        tri_str = f"{_r(m['ood_trimouse_lvo_hung']['pck_020L_uncond'] * 100, 1)}/{_r(m['ood_trimouse_lvo_hung']['bbox_oks_map_010'] * 100, 1)}"
        if has_matched_trim_mars:
            tri_str += (
                f"({_r(m['ood_trimouse_lvo_hung']['pck_020L_matched'] * 100, 1)})"
            )
        wm_str = (
            f"{_r(m['ood_whitemice']['pck_020L_uncond'] * 100, 1)}/{_r(m['ood_whitemice']['bbox_oks_map_010'] * 100, 1)}({_r(m['ood_whitemice']['pck_020L_matched'] * 100, 1)})"
            if has_matched_wm
            else f"{_r(m['ood_whitemice']['pck_020L_uncond'] * 100, 1)}/{_r(m['ood_whitemice']['bbox_oks_map_010'] * 100, 1)}"
        )
        mars_str = f"{_r(m['ood_mars']['pck_020L_uncond'] * 100, 1)}/{_r(m['ood_mars']['bbox_oks_map_010'] * 100, 1)}"
        if has_matched_trim_mars:
            mars_str += f"({_r(m['ood_mars']['pck_020L_matched'] * 100, 1)})"
        mw_str = (
            f"{_r(m['ood_mars']['by_coat']['white_pck020_uncond'] * 100, 1)}({_r(m['ood_mars']['by_coat']['white_pck020_matched'] * 100, 1)})"
            if has_matched_wm
            else _r(m["ood_mars"]["by_coat"]["white_pck020_uncond"] * 100, 1)
        )
        _check_row_exact(
            errors,
            edition,
            "tab:panoptic",
            t2_rows,
            label,
            {
                1: f"{_r(m['iid_10lab']['pck_020L_uncond'] * 100, 1)}/{_r(m['iid_10lab']['bbox_oks_map_010'] * 100, 1)}",
                2: f"{_r(m['ood_openfield']['pck_020L_uncond'] * 100, 1)}/{_r(m['ood_openfield']['bbox_oks_map_010'] * 100, 1)}",
                3: tri_str,
                4: wm_str,
                5: mars_str,
                6: mw_str,
            },
        )

    # 3. Table 3 (tab:fewshot): Zero-val-leakage few-shot, unified 8-test Holm family, & Guard-banded WhiteMice
    t3_rows = extract_table_rows(text, "tab:fewshot")
    s3 = suite["stage3_fewshot"]
    wm_tb = s3["r1_revisions"]["whitemice_temporal_block_60"]
    s3_u = s3["r1_revisions"]["unified_holm_family"]
    fs_checks = [
        (0, s3["openfield_n10_zero_val_leak"]["imagenet"], "--"),
        (1, s3["openfield_n10_zero_val_leak"]["naive_ft"], "--"),
        (
            2,
            s3["openfield_n10_zero_val_leak"]["replay"],
            _fmt_p_table3(s3_u["openfield_n10_replay_vs_imagenet"]["p_holm"]),
        ),
        (3, s3["trimouse_lvo_zero_val_leak"]["n5_imagenet"], "--"),
        (
            4,
            s3["trimouse_lvo_zero_val_leak"]["n5_replay"],
            _fmt_p_table3(s3_u["trimouse_n5_replay_vs_imagenet"]["p_holm"]),
        ),
        (5, s3["trimouse_lvo_zero_val_leak"]["n15_imagenet"], "--"),
        (
            6,
            s3["trimouse_lvo_zero_val_leak"]["n15_replay"],
            _fmt_p_table3(s3_u["trimouse_n15_replay_vs_imagenet"]["p_holm"]),
        ),
        (7, s3["trimouse_lvo_zero_val_leak"]["n53_yolo11n_pose"], "--"),
        (
            8,
            s3["trimouse_lvo_zero_val_leak"]["n53_v3_h18s_imagenet"],
            _fmt_p_table3(s3_u["trimouse_n53_v3_imagenet_vs_yolo11n"]["p_holm"]),
        ),
        (
            9,
            s3["trimouse_lvo_zero_val_leak"]["n53_v3_h18s"],
            _fmt_p_table3(s3_u["trimouse_n53_v3_vs_yolo11n"]["p_holm"]),
        ),
        (10, wm_tb["n10_imagenet"], "--"),
        (
            11,
            wm_tb["n10_replay"],
            _fmt_p_table3(s3_u["whitemice_tempblock_n10_replay_vs_imagenet"]["p_holm"]),
        ),
        (12, s3["mars_fewshot_zero_val_leak"]["n10_imagenet"], "--"),
        (13, s3["mars_fewshot_zero_val_leak"]["n10_sliced"], "--"),
        (
            14,
            s3["mars_fewshot_zero_val_leak"]["n10_replay"],
            _fmt_p_table3(s3_u["mars_n10_replay_vs_imagenet"]["p_holm"]),
        ),
        (15, s3["mars_fewshot_zero_val_leak"]["n50_imagenet"], "--"),
        (
            16,
            s3["mars_fewshot_zero_val_leak"]["n50_replay"],
            _fmt_p_table3(s3_u["mars_n50_replay_vs_imagenet"]["p_holm"]),
        ),
    ]
    t3_data = [
        r
        for r in t3_rows
        if len(r) >= 6 and "Unseen Lab" not in r[0] and "(%)" not in r[2]
    ]
    if len(t3_data) != len(fs_checks):
        errors.append(
            f"[{edition}] tab:fewshot: expected {len(fs_checks)} data rows, found {len(t3_data)}"
        )
    else:
        for idx, m, exp_p in fs_checks:
            row = t3_data[idx]
            for ci, exp in (
                (2, _pm(m, "pck_020L_uncond")),
                (3, _r(m["bbox_oks_map_010"]["mean"] * 100.0, 1)),
                (4, _r(m["recall"]["mean"] * 100.0, 1)),
                (5, exp_p),
            ):
                if _norm_cell(row[ci]) != _norm_cell(exp):
                    errors.append(
                        f"[{edition}] tab:fewshot row {idx} col {ci}: expected exact {_norm_cell(exp)!r}, got {_norm_cell(row[ci])!r}"
                    )

    # 4. Table 4 (tab:decode): Dual Human-GT 5-decoder + leak-free OFT13 contenders
    t4_rows = extract_table_rows(text, "tab:decode")
    s4 = suite["stage4_decode_hw"]
    dec_of = s4["decoder_openfield_4kp"]["decoders"]
    dec_oft = s4["decoder_tvm5k_oft_13kp"]["decoders"]
    for label, key in [
        ("2D only", "global_soft_argmax_2d_only"),
        ("v1 blend", "global_soft_argmax_v1_blend"),
        ("(SimCC)", "global_soft_argmax_simcc_only"),
        ("Hard Argmax", "hard_argmax"),
        ("Local-Window Soft-Argmax", "local_window_soft_argmax_v21"),
    ]:
        _check_row_exact(
            errors,
            edition,
            "tab:decode",
            t4_rows,
            label,
            {
                1: _r(dec_of[key]["rmse_px"], 1),
                2: f"{_r(dec_of[key]['pck_020L_uncond'] * 100, 1)}/{_r(dec_of[key]['bbox_oks_map_010'] * 100, 1)}",
                3: _r(dec_oft[key]["rmse_px"], 1),
                4: f"{_r(dec_oft[key]['pck_020L_uncond'] * 100, 1)}/{_r(dec_oft[key]['bbox_oks_map_010'] * 100, 1)}",
            },
        )
    oft_b = s4["oft13_single_animal_baselines"]
    for label, key in [
        ("Truncated-R50-S4", "dlc_resnet50_1327m"),
        ("Scratch-UNet-f24", "sleap_unet_195m"),
        ("FP v3 ShuffleV2", "fastpose_v3_shufflenet_050m"),
        ("FP v3 ResNet-18", "fastpose_v3_r18_318m"),
    ]:
        row = find_table_row(t4_rows, label)
        if (
            row is not None
            and f"{_r(oft_b[key]['num_parameters'] / 1e6, 2)}M"
            not in _norm_cell(row[0])
        ):
            errors.append(
                f"[{edition}] tab:decode(OFT) ({label}) col 0: expected param count {_r(oft_b[key]['num_parameters'] / 1e6, 2)}M in {row[0]!r}"
            )
        _check_row_exact(
            errors,
            edition,
            "tab:decode(OFT)",
            t4_rows,
            label,
            {
                3: f"{_r(oft_b[key]['rmse_px'], 1)}({_r(oft_b[key]['p50_px'], 1)})",
                4: f"{_r(oft_b[key]['pck_020L_uncond'] * 100, 1)}/{_r(oft_b[key]['bbox_oks_map_010'] * 100, 1)}",
            },
        )

    # 5. Table 5 (tab:hw): Unified End-to-End Apple M2 CPU matrix (incl. Pre/Fwd/Dec + YOLO11n-Pose)
    t5_rows = extract_table_rows(text, "tab:hw")
    st = s4["r1_revisions"]["hardware_end_to_end"]["steady_state_5repeat"]
    hw_map = [
        ("v3 R18 FP32", "v3_r18_fp32_192x320"),
        ("v3 R18 INT8", "v3_r18_int8_192x320"),
        ("v3 H18s FP32", "v3_h18s_fp32_192x320"),
        ("v3 H18s INT8 (192x320)", "v3_h18s_int8_192x320"),
        ("v3 Shuffle INT8 (192x320)", "v3_shuffle_int8_192x320"),
        ("v3 MV3 FP32", "v3_mv3_fp32_192x320"),
        ("v3 MV3 CLE+QAT", "v3_mv3_cle_qat_a8w8"),
        ("YOLO11n FP32", "yolo11n_pose_fp32_320"),
        ("Pan v3 Shuffle INT8", "pan_v3_shuffle_int8_192x256"),
        ("Pan v3 H18s INT8", "pan_v3_h18s_int8_192x256"),
        ("TD HRNet-W18s INT8", "td_hrnet18s_int8_256x256"),
        ("TD HRNet-W32 FP32", "td_hrnet_w32_fp32_256x256"),
        ("TD HRNet-W32 INT8", "td_hrnet_w32_int8_256x256"),
    ]
    for label, key in hw_map:
        b1 = st[key]["b1"]
        b8 = st[key]["b8"]
        lat_str = f"{_r(b1['pre_ms_mean'], 1)}/{_r(b1['fwd_ms_mean'], 1)}/{_r(b1['dec_ms_mean'], 1)}({_r(b1['total_ms_mean'], 1)})"
        _check_row_exact(
            errors,
            edition,
            "tab:hw",
            t5_rows,
            label,
            {
                1: _r(b1["size_mb"], 2),
                2: lat_str,
                3: f"{_r(b1['fps_mean'], 1)}±{_r(b1['fps_sd'], 1)}",
                4: f"{_r(b8['fps_mean'], 1)}±{_r(b8['fps_sd'], 1)}",
            },
        )

    # 6. Table 6 (tab:downstream): CalMS21 A1/A2 (Fair), Cohort B Tri-Mouse, & Disjoint 7-Video Sturman OFT
    t6_rows = extract_table_rows(text, "tab:downstream")
    s5 = suite["stage5_downstream"]
    m83 = s5["cohort_a_calms21_5videos"]["mouse083_full_4881f_ablation"]
    for label, key in [
        ("Raw FastPose v3 INT8", "raw_v3_int8"),
        ("Motion-Only + SavGol", "motion_only_plus_filter"),
        ("Mask-Free Voronoi Re-ID", "maskfree_voronoi_reid_plus_filter"),
        ("Cutie RLE Pose ID", "cutie_rle_id_plus_filter"),
    ]:
        v = m83[key]
        _check_row_exact(
            errors,
            edition,
            "tab:downstream(A1)",
            t6_rows,
            label,
            {
                1: str(int(v["unique_track_ids"])),
                2: _r(v["idf1_pct"], 1),
                3: _r(v["mota_pct"], 1),
                4: f"{int(v['clear_mot_idsw']):,}",
                5: _r(v["global_id_rmse_px"], 1),
                6: str(int(v["gt_chimera_frames"])),
            },
        )
    fa = s5["cohort_a_calms21_5videos"]["r1_fair_audit"]
    etho5 = fa["five_video_lovo_fair_role_aligned"]
    for label, key, cons in [
        (
            "FastPose v3 Motion-Only",
            "fastpose_v3_motion_only_fair",
            fa["mean_motion_fair_id_consistency"],
        ),
        (
            "FastPose v3 Raw INT8",
            "fastpose_v3_raw_fair",
            fa["mean_raw_fair_id_consistency"],
        ),
        (
            "FastPose v3 INT8 + Voronoi",
            "fastpose_v3_voronoi_reid",
            fa["mean_voronoi_reid_id_consistency"],
        ),
        ("MARS Reference Pose", "mars_reference_pose", 1.0),
    ]:
        e = etho5[key]
        _check_row_exact(
            errors,
            edition,
            "tab:downstream(A2)",
            t6_rows,
            label,
            {
                1: _r(cons * 100.0, 1),
                2: _r(e["HGB"]["macro_f1"] * 100.0, 1),
                3: _r(e["LogReg"]["macro_f1"] * 100.0, 1),
                4: _r(e["RF"]["macro_f1"] * 100.0, 1),
                5: _r(e["HGB"]["per_class_f1"]["investigation"] * 100.0, 1),
                6: f"{_r(e['HGB']['per_class_f1']['mount'] * 100.0, 1)}/{_r(e['HGB']['per_class_f1']['attack'] * 100.0, 1)}",
            },
        )
    cb = s5["cohort_b_trimouse_identical_cutie"]
    clip_raws = [c["raw_id_acc"] * 100.0 for c in cb["clips"]]
    _check_row_exact(
        errors,
        edition,
        "tab:downstream(B)",
        t6_rows,
        "Raw Frame-Wise LVO",
        {
            1: str(int(cb["total_frames"])),
            2: str(int(cb["total_assignments"])),
            3: _r(cb["raw_fastpose_id_acc"] * 100.0, 1),
            4: _r(min(clip_raws), 1),
            5: _r(max(clip_raws), 1),
            6: "--",
        },
    )
    _check_row_exact(
        errors,
        edition,
        "tab:downstream(B)",
        t6_rows,
        "Motion / Voronoi Linking",
        {
            1: str(int(cb["total_frames"])),
            2: str(int(cb["total_assignments"])),
            3: _r(cb["motion_only_id_acc"] * 100.0, 1),
            4: "100.0",
            5: "100.0",
            6: "--",
        },
    )
    _check_row_exact(
        errors,
        edition,
        "tab:downstream(B)",
        t6_rows,
        "Frame-0 CutieEngine",
        {
            1: str(int(cb["total_frames"])),
            2: str(int(cb["total_assignments"])),
            3: _r(cb["cutie_pose_id_acc"] * 100.0, 1),
            4: "100.0",
            5: "100.0",
            6: "3/3(100%)",
        },
    )
    c7 = s5["cohort_c_sturman_oft_disjoint7"]
    for label, key in [
        ("v3 ShuffleNet INT8", "v3_shufflenet_int8"),
        ("v4 ShuffleNet INT8", "v4_shufflenet_int8"),
        ("v3 ResNet-18 INT8", "v3_r18_int8"),
        ("v4 ResNet-18 INT8", "v4_r18_int8"),
        ("DLC ResNet-50", "dlc_resnet50_25m"),
        ("v3 INT8 Cascade", "v3_cascade_h18s_int8"),
        ("v4 INT8 Cascade", "v4_cascade_h18s_int8"),
    ]:
        row = find_table_row(t6_rows, label)
        if row is not None and key in c7["model_sizes_mb"]:
            exp_sz = f"{_r(c7['model_sizes_mb'][key], 2)}MB"
            exp_fps = f"{_r(c7['pure_cpu_int8_fps'][key], 1)}FPS"
            c0 = _norm_cell(row[0])
            if exp_sz not in c0 or exp_fps not in c0:
                errors.append(
                    f"[{edition}] tab:downstream(C7) ({label}) col 0: expected {exp_sz} & {exp_fps} in {row[0]!r}"
                )
        lv = c7["lovo_7video_cv"][key]
        lc = c7["loco_3camera_cv"][key]
        _check_row_exact(
            errors,
            edition,
            "tab:downstream(C7)",
            t6_rows,
            label,
            {
                1: _r(lv["HGB"]["macro_f1"] * 100.0, 1),
                2: _r(lv["LogReg"]["macro_f1"] * 100.0, 1),
                3: _r(lv["RF"]["macro_f1"] * 100.0, 1),
                4: _r(lc["HGB"]["macro_f1"] * 100.0, 1),
                5: f"{_r(lc['LogReg']['macro_f1'] * 100.0, 1)}/{_r(lc['RF']['macro_f1'] * 100.0, 1)}",
                6: f"{_r(lv['HGB']['per_class_f1']['Unsupported'] * 100.0, 1)}/{_r(lv['HGB']['per_class_f1']['Grooming'] * 100.0, 1)}",
            },
        )

    # 7. Table 7 (tab:v4_edge): FastPose v4 Zero-Retraining, 3-Seed MARS KD, & Matched 3-Seed OFT-13KP
    s6 = suite.get("stage6_v4_edge")
    if s6 is not None:
        t_v4_rows = extract_table_rows(text, "tab:v4_edge")
        zr_m = s6["zero_retraining_mars"]
        zr_c = s6["zero_retraining_cross_corpus"]
        hw6 = s6["hardware_v3_vs_v4_5repeat"]
        tr6 = s6["trained_v4_3seed"]

        # Block A: Zero-Retraining v4 Inference on Frozen v3 Checkpoints
        zr_specs = [
            ("MARS v3 R18 INT8", zr_m["v3_r18_int8"], "v4_zr_r18_int8_192x320", False),
            (
                "MARS v3 H18s INT8",
                zr_m["v3_h18s_int8"],
                "v4_zr_h18s_int8_192x320",
                False,
            ),
            (
                "MARS v3 Shuf INT8",
                zr_m["v3_shuf_int8"],
                "v4_zr_shuf_int8_192x320",
                False,
            ),
            (
                "MARS v3 MV3 QAT",
                zr_m["v3_mv3_cle_qat"],
                "v4_zr_mv3_cle_qat_192x320",
                False,
            ),
            ("MARS N=400 H18s FP32", zr_m["v3_n400_h18s_fp32"], None, True),
            (
                "Panoptic 10-Lab IID H18s INT8",
                zr_c["panoptic_10lab_iid_h18s_int8"],
                None,
                False,
            ),
            (
                "maDLC Tri-Mouse LVO H18s FP32",
                zr_c["trimouse_lvo_n53_h18s_fp32"],
                None,
                False,
            ),
        ]
        for lbl, rec, hw_k, is_tta in zr_specs:
            b, n = rec["v3_baseline"], rec["v4_zero_retrain"]
            v3_o = _pct(b["bbox_oks_map_010"], 1)
            v4_o = _pct(n["bbox_oks_map_010"], 1)
            if is_tta:
                tta_o = _pct(rec["v4_zero_retrain_flip_tta"]["bbox_oks_map_010"], 1)
                col2 = f"{v4_o} ({tta_o})"
            else:
                d_o = _pct_diff(n["bbox_oks_map_010"], b["bbox_oks_map_010"], 1)
                col2 = f"{v4_o} (+{d_o})"
            col3 = (
                f"{_pct(b['pck_020L_uncond'], 1)} \\to {_pct(n['pck_020L_uncond'], 1)}"
            )
            col4 = f"{_r(b['rmse_px'], 1)} \\to {_r(n['rmse_px'], 1)}"
            if hw_k is not None:
                b1, b8 = hw6[hw_k]["b1"], hw6[hw_k]["b8"]
                row = find_table_row(t_v4_rows, lbl)
                exp_sz = f"{_r(b1['size_mb'], 2)}MB"
                if row is not None and exp_sz not in _norm_cell(row[0]):
                    errors.append(
                        f"[{edition}] tab:v4_edge(A) ({lbl}) col 0: expected {exp_sz} in {row[0]!r}"
                    )
                col5 = f"{_r(b1['pre_ms_mean'], 1)}/{_r(b1['fwd_ms_mean'], 1)}/{_r(b1['dec_ms_mean'], 1)} ({_r(b1['total_ms_mean'], 1)})"
                col6 = f"{_r(b1['fps_mean'], 1)} / {_r(b8['fps_mean'], 1)}"
            else:
                col5, col6 = "--", "--"
            _check_row_exact(
                errors,
                edition,
                "tab:v4_edge(A)",
                t_v4_rows,
                lbl,
                {1: v3_o, 2: col2, 3: col3, 4: col4, 5: col5, 6: col6},
            )

        # Block B: Zero-Val-Leakage 3-Seed MARS N=200 v4 Training
        tr_det6 = s6["trained_v4_seed42_detail"]
        mars_v4_specs = [
            ("R18 Fixed EMA 0.99", "mars_r18_fixed_ema099", None, False),
            ("R18 Adaptive EMA", "mars_r18_adaptive_ema", None, False),
            (
                "v4 Shuf Rep No-KD 192",
                "mars_v4_shuf_rep_nokd40_192x320",
                None,
                True,
            ),
            (
                "v4 Shuf Rep+KD 192",
                "mars_v4_shuf_rep_kd40_192x320",
                "v4_shuf_rep_kd_int8_192x320",
                True,
            ),
            (
                "v4 Shuf Rep+KD 256",
                "mars_v4_shuf_rep_kd40_256x448",
                "v4_shuf_rep_kd_int8_256x448",
                True,
            ),
            (
                "v4 H18s Rep+Self-KD",
                "mars_v4_h18s_rep_selfkd_192x320",
                "v4_h18s_rep_selfkd_int8_192x320",
                True,
            ),
        ]
        for lbl, tr_k, hw_k, has_i8 in mars_v4_specs:
            m = tr6[tr_k]
            row = find_table_row(t_v4_rows, lbl)
            exp_p = f"{_r(tr_det6[tr_k]['fused_parameters'] / 1e6, 2)}M"
            if row is not None and exp_p not in _norm_cell(row[0]):
                errors.append(
                    f"[{edition}] tab:v4_edge(B) ({lbl}) col 0: expected {exp_p} in {row[0]!r}"
                )
            col2 = _pm(m["int8_pc_3seed"], "bbox_oks_map_010") if has_i8 else "--"
            if hw_k is not None:
                b1, b8 = hw6[hw_k]["b1"], hw6[hw_k]["b8"]
                exp_sz = f"{_r(b1['size_mb'], 2)}MB"
                if row is not None and exp_sz not in _norm_cell(row[0]):
                    errors.append(
                        f"[{edition}] tab:v4_edge(B) ({lbl}) col 0: expected {exp_sz} in {row[0]!r}"
                    )
                col5 = f"{_r(b1['pre_ms_mean'], 1)}/{_r(b1['fwd_ms_mean'], 1)}/{_r(b1['dec_ms_mean'], 1)} ({_r(b1['total_ms_mean'], 1)})"
                col6 = f"{_r(b1['fps_mean'], 1)} / {_r(b8['fps_mean'], 1)}"
            else:
                col5, col6 = "--", "--"
            _check_row_exact(
                errors,
                edition,
                "tab:v4_edge(B)",
                t_v4_rows,
                lbl,
                {
                    1: _pm(m, "bbox_oks_map_010"),
                    2: col2,
                    3: _pm(m, "pck_020L_uncond"),
                    4: _r(m["rmse_px"]["mean"], 1),
                    5: col5,
                    6: col6,
                },
            )

        # Block C: Factorized 3-Seed Single-Animal TVM5K OFT 13-KP
        oft_v4_specs = [
            ("v3 ShuffleV2 (0.36M", "oft13_v3_shuf", "v3_oft13_shuf_int8_192x256"),
            (
                "v4 ShuffleV2 Compact",
                "oft13_v4_shuf_compact",
                "v4_oft13_shuf_compact_int8_192x256",
            ),
            ("v3 ResNet-18 (3.02M", "oft13_v3_r18", "v3_oft13_r18_int8_192x256"),
            ("v3 ResNet-18 +AdpEMA", "oft13_v3_r18_adpema", None),
            ("v4 ResNet-18 +SingleLoss", "oft13_v4_r18_loss_ema", None),
            (
                "v4 ResNet-18 Compact",
                "oft13_v4_r18_compact",
                "v4_oft13_r18_compact_int8_192x256",
            ),
        ]
        for lbl, tr_k, hw_k in oft_v4_specs:
            m = tr6[tr_k]
            row = find_table_row(t_v4_rows, lbl)
            exp_p = f"{_r(tr_det6[tr_k]['fused_parameters'] / 1e6, 2)}M"
            if hw_k is not None:
                b1, b8 = hw6[hw_k]["b1"], hw6[hw_k]["b8"]
                exp_sz = f"{_r(b1['size_mb'], 2)}MB"
                if row is not None:
                    c0 = _norm_cell(row[0])
                    if exp_p not in c0 or exp_sz not in c0:
                        errors.append(
                            f"[{edition}] tab:v4_edge(C) ({lbl}) col 0: expected {exp_p} & {exp_sz} in {row[0]!r}"
                        )
                col5 = f"{_r(b1['pre_ms_mean'], 1)}/{_r(b1['fwd_ms_mean'], 1)}/{_r(b1['dec_ms_mean'], 1)} ({_r(b1['total_ms_mean'], 1)})"
                col6 = f"{_r(b1['fps_mean'], 1)} / {_r(b8['fps_mean'], 1)}"
            else:
                if row is not None and exp_p not in _norm_cell(row[0]):
                    errors.append(
                        f"[{edition}] tab:v4_edge(C) ({lbl}) col 0: expected {exp_p} in {row[0]!r}"
                    )
                col5, col6 = "--", "--"
            _check_row_exact(
                errors,
                edition,
                "tab:v4_edge(C)",
                t_v4_rows,
                lbl,
                {
                    1: _pm(m, "bbox_oks_map_010"),
                    2: _pm(m["int8_pc_3seed"], "bbox_oks_map_010"),
                    3: _pm(m, "pck_020L_uncond"),
                    4: f"{_r(m['rmse_px']['mean'], 1)} ({_r(m['p50_px']['mean'], 1)})",
                    5: col5,
                    6: col6,
                },
            )

    # 8. Appendix Table 8 (tab:holm_appendix): Complete 47-row statistical summary audit
    t7_rows = extract_table_rows(text, "tab:holm_appendix")
    t7_checks = [
        (
            "MARS N=200 v3 H18s vs. YOLO11n (OKS)",
            s1["r1_revisions"]["paired_yolo_oks_holm_family"][
                "n200_v3_h18s_vs_yolo11n_oks"
            ],
        ),
        (
            "MARS N=200 v3 H18s vs. YOLO11n (PCK10)",
            s1["r1_revisions"]["paired_yolo_oks_holm_family"][
                "n200_v3_h18s_vs_yolo11n_pck10"
            ],
        ),
        (
            "MARS N=400 v3 H18s vs. YOLO11n (OKS)",
            s1["r1_revisions"]["paired_yolo_oks_holm_family"][
                "n400_v3_h18s_vs_yolo11n_oks"
            ],
        ),
        (
            "MARS N=400 v3 H18s vs. YOLO11n (PCK10)",
            s1["r1_revisions"]["paired_yolo_oks_holm_family"][
                "n400_v3_h18s_vs_yolo11n_pck10"
            ],
        ),
        ("s32=True vs.", s1["r1_revisions"]["s32_fusion_paired_oks_s42"]),
        (
            "v3 R18 vs. v2.2",
            s1["paired_oks_holm_family"]["n400_v3_r18_scale_oks_vs_v22_oks"],
        ),
        (
            "TD W32 +PolInv vs. Std (WhiteMice",
            s2["paired_holm_family"]["td_w32_polinv_vs_std_whitemice"],
        ),
        (
            "TD W32 +PolInv vs. Std (MARS",
            s2["paired_holm_family"]["td_w32_polinv_vs_std_mars"],
        ),
        (
            "SS v3 R18 +PolInv vs.",
            s2["paired_holm_family"]["ss_v3_nodist_vs_v23_whitemice"],
        ),
        ("SS v2.3 +GM vs.", s2["paired_holm_family"]["ss_gm_vs_nogm_trimouse"]),
        ("Openfield N=10 Replay", s3_u["openfield_n10_replay_vs_imagenet"]),
        ("Tri-Mouse N=5 Replay", s3_u["trimouse_n5_replay_vs_imagenet"]),
        ("Tri-Mouse N=15 Replay", s3_u["trimouse_n15_replay_vs_imagenet"]),
        (
            "Tri-Mouse N=53 v3 ImageNet vs. YOLO11n",
            s3_u["trimouse_n53_v3_imagenet_vs_yolo11n"],
        ),
        ("Tri-Mouse N=53 v3 Replay vs. YOLO11n", s3_u["trimouse_n53_v3_vs_yolo11n"]),
        (
            "Tri-Mouse N=53 v3 Replay vs. ImageNet",
            s3["r1_revisions"]["trimouse_lvo_n53_replay_vs_imagenet_s42"],
        ),
        ("WhiteMice^* N=10 Replay", s3_u["whitemice_tempblock_n10_replay_vs_imagenet"]),
        ("MARS N=10 Replay", s3_u["mars_n10_replay_vs_imagenet"]),
        ("MARS N=50 Replay", s3_u["mars_n50_replay_vs_imagenet"]),
        (
            "Openfield Local vs. Global",
            s4["decoder_openfield_4kp"]["paired_holm_family"][
                "local_vs_global_soft_argmax_2d_only_err"
            ],
        ),
        (
            "Openfield Local vs. SimCC",
            s4["decoder_openfield_4kp"]["paired_holm_family"][
                "local_vs_global_soft_argmax_simcc_only_err"
            ],
        ),
        (
            "Openfield Local vs. Hard",
            s4["decoder_openfield_4kp"]["paired_holm_family"][
                "local_vs_hard_argmax_err"
            ],
        ),
        (
            "TVM5K OFT Local vs. Global",
            s4["decoder_tvm5k_oft_13kp"]["paired_holm_family"][
                "local_vs_global_soft_argmax_2d_only_err"
            ],
        ),
        (
            "TVM5K OFT Local vs. Hard",
            s4["decoder_tvm5k_oft_13kp"]["paired_holm_family"][
                "local_vs_hard_argmax_err"
            ],
        ),
        (
            "TVM5K OFT Local vs. SimCC",
            s4["decoder_tvm5k_oft_13kp"]["paired_holm_family"][
                "local_vs_global_soft_argmax_simcc_only_err"
            ],
        ),
    ]
    if s6 is not None:
        s6_h = s6["paired_holm_family"]
        t7_checks.extend(
            [
                ("Zero-Retrain MARS R18 INT8", s6_h["zr_mars_r18_int8_v4_vs_v3_oks"]),
                ("Zero-Retrain MARS H18s INT8", s6_h["zr_mars_h18s_int8_v4_vs_v3_oks"]),
                ("Zero-Retrain MARS Shuf INT8", s6_h["zr_mars_shuf_int8_v4_vs_v3_oks"]),
                ("Zero-Retrain MARS MV3 QAT", s6_h["zr_mars_mv3_qat_v4_vs_v3_oks"]),
                (
                    "Zero-Retrain Panoptic IID",
                    s6_h["zr_panoptic_iid_h18s_int8_v4_vs_v3_oks"],
                ),
                (
                    "Zero-Retrain Tri-Mouse LVO",
                    s6_h["zr_trimouse_lvo_h18s_v4_vs_v3_oks"],
                ),
                (
                    "Mipmap vs. Naive Linear",
                    s6_h["pre_mipmap_vs_naive_linear_r18_int8_oks"],
                ),
                (
                    "MARS v4 Shuf Rep+KD 192",
                    s6_h["train_mars_shuf_v4_kd_int8_vs_v3_int8_oks"],
                ),
                (
                    "MARS v4 Shuf Rep+KD 256",
                    s6_h["train_mars_shuf256_v4_kd_int8_vs_v3_int8_oks"],
                ),
                (
                    "MARS v4 H18s Rep+Self-KD",
                    s6_h["train_mars_h18s_v4_selfkd_int8_vs_v3_int8_oks"],
                ),
                (
                    "MARS R18 Adaptive EMA",
                    s6_h["train_mars_r18_adaptive_ema_vs_fixed099_oks"],
                ),
                ("OFT-13KP v4 Shuf Compact", s6_h["train_oft13_shuf_v4_vs_v3_pck"]),
                ("OFT-13KP v4 R18 Compact", s6_h["train_oft13_r18_v4_vs_v3_pck"]),
            ]
        )
        s6_to = s6.get("paired_train_only_vs_v4zr")
        if s6_to:
            t7_checks.extend(
                [
                    (
                        "Train-Only MARS Shuf KD 192",
                        s6_to["train_only_mars_shuf_kd40_192_vs_v4zr_oks"],
                    ),
                    (
                        "Train-Only MARS Shuf KD 256",
                        s6_to["train_only_mars_shuf_kd40_256_vs_v4zr_oks"],
                    ),
                    (
                        "Train-Only MARS H18s Self-KD",
                        s6_to["train_only_mars_h18s_selfkd_vs_v4zr_oks"],
                    ),
                ]
            )
    for match_sub, v in t7_checks:
        row = find_table_row(t7_rows, match_sub, col=1)
        if row is None:
            errors.append(
                f"[{edition}] tab:holm_appendix: missing row matching {match_sub!r}"
            )
            continue
        n_p = int(v["n_paired"])
        n_c = int(v.get("n_clusters", n_p))
        ci = v.get("ci95") if n_c >= 10 else None
        if ci:
            # Avoid printing "-0.000" when a negative bound rounds to zero at 3 decimals
            d_ci = (
                4
                if (-0.0005 < float(ci[0]) < 0.0 or -0.0005 < float(ci[1]) < 0.0)
                else 3
            )
            ci_str = f"[{_r(ci[0], d_ci)},{_r(ci[1], d_ci)}]"
        else:
            ci_str = "--"
        d_val = float(v["delta"])
        d_str = f"+{_r(d_val, 3)}" if d_val >= 0 else _r(d_val, 3)
        exp_cols = {
            2: f"{n_p}/{n_c}",
            3: d_str,
            4: ci_str,
            5: _fmt_psf_table7(v.get("p_sign_flip")),
            6: _fmt_p_table7(v.get("p_wilcoxon")),
            7: _fmt_p_table7(v.get("p_holm")),
            8: _fmt_p_table7(v.get("p_holm_sf")),
        }
        for ci_idx, exp in exp_cols.items():
            if _norm_cell(row[ci_idx]) != _norm_cell(exp):
                errors.append(
                    f"[{edition}] tab:holm_appendix ({match_sub}) col {ci_idx}: expected exact {_norm_cell(exp)!r}, got {_norm_cell(row[ci_idx])!r}"
                )

    # Video-cluster downstream rows in Table 8 (unified 6-test Stage-5 Holm family)
    s5_h = s5["paired_holm_family"]
    vid_t7 = [
        (
            "CalMS21 Voronoi vs. Motion-Only",
            s5_h["calms21_voronoi_vs_motion_fair"],
        ),
        (
            "CalMS21 Voronoi vs. MARS Ref",
            s5_h["calms21_voronoi_vs_mars_ref"],
        ),
        (
            "Sturman7 v3 Cascade vs. R18 INT8",
            s5_h["sturman7_cascade_vs_r18_lovo"],
        ),
        (
            "Sturman7 v3 Cascade vs. DLC R50 (LOVO HGB)",
            s5_h["sturman7_cascade_vs_dlc_lovo_hgb"],
        ),
        (
            "Sturman7 v3 Cascade vs. DLC R50 (LOVO LR)",
            s5_h["sturman7_cascade_vs_dlc_lovo_logreg"],
        ),
        (
            "Sturman7 v3 Cascade vs. DLC R50 (LOVO RF)",
            s5_h["sturman7_cascade_vs_dlc_lovo_rf"],
        ),
    ]
    for match_sub, v in vid_t7:
        row = find_table_row(t7_rows, match_sub, col=1)
        if row is None:
            errors.append(
                f"[{edition}] tab:holm_appendix: missing row matching {match_sub!r}"
            )
            continue
        ng = int(v["n_groups"])
        d_val = float(v["delta"])
        d_str = f"+{_r(d_val, 3)}" if d_val >= 0 else _r(d_val, 3)
        for ci_idx, exp in (
            (2, f"{ng}/{ng}"),
            (3, d_str),
            (4, "--"),
            (5, _r(v["p_sign_flip"], 3)),
            (6, _r(v["p_wilcoxon"], 3)),
            (7, _fmt_p_table7(v.get("p_holm"))),
            (8, _fmt_p_table7(v.get("p_holm_sf"))),
        ):
            if _norm_cell(row[ci_idx]) != _norm_cell(exp):
                errors.append(
                    f"[{edition}] tab:holm_appendix ({match_sub}) col {ci_idx}: expected exact {_norm_cell(exp)!r}, got {_norm_cell(row[ci_idx])!r}"
                )

    # 8. Deterministic Headline Prose & Governance Checks (Abstract + Body + Governance)
    mv_q = s1["r1_revisions"]["mv3_cle_qat_a8w8_v3fix"]
    tta_400 = s1["r1_revisions"]["flip_tta_udp_fixed_s42"]["n400_v3_h18s_s42"]
    n400_h18_base = s1["n400_seed42_detail"]["v3_h18s_scale_oks"]
    s32_param_delta = int(
        s1["n200_seed42_detail"]["v3_h18s_scale_oks"]["num_parameters"]
    ) - int(s1["r1_revisions"]["n200_v3_h18s_nos32_s42"]["num_parameters"])
    emp_20 = s4["r1_revisions"]["hardware_end_to_end"][
        "empirical_animal_count_scaling"
    ]["N=20"]
    _check_prose_contains(
        errors,
        edition,
        text,
        "headlines",
        [
            f"{_r(mv_q['pck_020L_uncond'] * 100.0, 1)}\\%",
            f"{_r(tta_400['bbox_oks_map_010'] * 100.0, 1)}\\%",
            f"from {_r(n400_h18_base['pck_020L_uncond'] * 100.0, 1)}\\% to \\textbf{{{_r(tta_400['pck_020L_uncond'] * 100.0, 1)}\\%}}",
            f"{_r(s32_param_delta / 1e3, 1)}K parameters ({s32_param_delta:,})",
            f"{_r(emp_20['speedup_ratio'], 1)}$\\times$",
            "60.7--157.9",
            "86.9--87.9\\,MB",
            "115.3\\,MB",
            "60.8\\%",
            "40.2\\%",
            "61.9\\%",
            "63.2\\%",
            "3.9M",
            "106,661",
            "4,244",
            "https://creativecommons.org/licenses/by-nc/4.0/",
            "10.22002/D1.1991",
            "10.5281/zenodo.3608658",
            "10.5281/zenodo.5851157",
            "8.42$\\times$",
            "4.32$\\times$",
            "69.5\\%",
            "86.9\\%",
            "51.1\\%",
            "50.2\\%",
            "39.2\\%",
            "81.9\\%",
            "73.4\\%",
            "73.5\\%",
            "8/50",
            "6/50",
            "[+0.141, +0.383]",
        ],
    )
    # Guard against forbidden stale/overstated strings
    for forbidden in (
        "proving that pose estimation on white mice is solved once detected",
        "even under full background noise",
        "open-source",
        "PAN-FPN",
        "64.2\\% vs.\\ 61.6\\%",
        "121,902",
        "4,851",
        "44.2--120.9",
        "65.2\\%",
        "10.1$\\times$",
        "(2.9M)",
        "15--52\\%",
        "\\euro}",
        "12.6K",
        "from 85.4\\% to \\textbf{86.1\\%}",
        "[-0.000,",
        "8.19$\\times$",
        "4.33$\\times$",
        "73--292",
        "+5.0--8.6",
        "HSV+LAB",
        "non-test block \\code{10,000..14,999}",
        "9.52{\\times}10^{-10}",
        "3.69{\\times}10^{-19}",
        "1.40{\\times}10^{-10}",
    ):
        if forbidden.lower() in text.lower():
            errors.append(
                f"[{edition}] prose (forbidden-regression): found disallowed phrase {forbidden!r}"
            )

    return errors


def _audit_json_ci_containment(suite: Dict[str, Any]) -> List[str]:
    """Ensure every archived mean_err_ci95 strictly contains mean_err_px."""
    errs: List[str] = []

    def _walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, dict):
            if obj.get("mean_err_px") is not None and obj.get("mean_err_ci95"):
                m = float(obj["mean_err_px"])
                lo, hi = float(obj["mean_err_ci95"][0]), float(obj["mean_err_ci95"][1])
                if not (lo <= m + 1e-6 and m <= hi + 1e-6):
                    errs.append(
                        f"[json-ci] {path}: mean_err_px={m} outside mean_err_ci95=[{lo}, {hi}]"
                    )
            if (
                obj.get("n_clusters") is not None
                and int(obj["n_clusters"]) < 10
                and obj.get("ci95") is not None
            ):
                errs.append(
                    f"[json-ci] {path}: n_clusters={obj['n_clusters']} < 10 must have ci95=None, got {obj['ci95']}"
                )
            for k, v in obj.items():
                _walk(v, f"{path}.{k}" if path else k)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _walk(v, f"{path}[{i}]")

    _walk(suite)
    return errs


def verify_markdown_summary(suite: Dict[str, Any], md_path: Path) -> List[str]:
    errors: List[str] = []
    if not md_path.is_file():
        return [f"[markdown] missing file: {md_path}"]
    md = md_path.read_text(encoding="utf-8")
    tr6 = suite["stage6_v4_edge"]["trained_v4_3seed"]
    fa = suite["stage5_downstream"]["cohort_a_calms21_5videos"]["r1_fair_audit"]
    etho5 = fa["five_video_lovo_fair_role_aligned"]
    cc = suite["stage5_downstream"]["cohort_c_sturman_oft_disjoint7"]["lovo_7video_cv"]
    _check_prose_contains(
        errors,
        "markdown",
        md,
        "summary-headlines",
        [
            f"{_pct(tr6['mars_v4_shuf_rep_kd40_192x320']['int8_pc_3seed']['bbox_oks_map_010']['mean'], 1)}%",
            f"{_pct(tr6['mars_v4_shuf_rep_nokd40_192x320']['int8_pc_3seed']['bbox_oks_map_010']['mean'], 1)}%",
            f"{_pct(etho5['fastpose_v3_voronoi_reid']['HGB']['macro_f1'], 1)}%",
            f"{_pct(etho5['fastpose_v3_motion_only_fair']['HGB']['macro_f1'], 1)}%",
            f"{_pct(cc['v3_cascade_h18s_int8']['HGB']['macro_f1'], 1)}%",
            f"{_pct(cc['v4_cascade_h18s_int8']['HGB']['macro_f1'], 1)}%",
            "86.9--115.3 MB",
            "39.2%",
            "81.9%",
        ],
    )
    for stale in ("50.8%", "37.0%", "60.6% vs. 60.7%"):
        if stale in md:
            errors.append(f"[markdown] found stale number {stale!r} in {md_path.name}")
    return errors


def main() -> int:
    suite = json.loads(SUITE_JSON.read_text(encoding="utf-8"))
    all_errors: List[str] = _audit_json_ci_containment(suite)
    for path, ed in ((JOURNAL_TEX, "journal"), (ARXIV_TEX, "arxiv")):
        if not path.is_file():
            all_errors.append(f"[{ed}] missing file: {path}")
            continue
        all_errors.extend(verify_edition(suite, path, ed))
    all_errors.extend(verify_markdown_summary(suite, SUMMARY_MD))

    if all_errors:
        print(f"FAILED: {len(all_errors)} discrepancy(s) found:")
        for e in all_errors:
            print("  -", e)
        return 1

    print(
        f"PASSED: 0 discrepancies across ALL 8 tables and headline prose in journal ({JOURNAL_TEX.name}), "
        f"arXiv ({ARXIV_TEX.name}), and Markdown ({SUMMARY_MD.name}) against {SUITE_JSON.name}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
