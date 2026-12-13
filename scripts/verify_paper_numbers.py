#!/usr/bin/env python3
"""Deterministic JSON-to-LaTeX verification for Parts Before Points manuscripts.

Verifies numeric cells of Tables 1, 2, 3 (detector rows), 5, 6, 7, 8, 9, 10,
and 11 in both the two-column journal edition (``parts_before_points.tex``) and
the single-column arXiv edition (``arxiv/main.tex``) against the five
authoritative JSON bundles using strict ``ROUND_HALF_UP`` decimal rounding.
Also checks 11/11 edition table parity, unescaped percent signs, path/internal-
name leaks, and prose rounding.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from paper_kit import (  # noqa: E402
    check_unescaped_percent,
    extract_table_rows,
    find_table_row as find_row,
    round_half_up as rhu,
    round_half_up_no_lead_zero as rhu_no_lead_zero,
)

REPO_ROOT = SCRIPTS_DIR.parent
PAPER_DIR = REPO_ROOT / "paper" / "parts_before_points"


def assert_contains(errors: list[str], ctx: str, actual: str, expected: str) -> None:
    if expected not in actual:
        errors.append(
            f"[MISMATCH] {ctx}: expected substring {expected!r} in {actual!r}"
        )


def assert_eq(errors: list[str], ctx: str, actual: str, expected: str) -> None:
    if actual != expected:
        errors.append(f"[MISMATCH] {ctx}: expected {expected!r}, got {actual!r}")


def pooled_7unt(by_group: dict[str, dict[str, Any]]) -> float:
    num = sum(
        v["n"] * v["pck020"] for k, v in by_group.items() if k != "videocompressed0"
    )
    den = sum(v["n"] for k, v in by_group.items() if k != "videocompressed0")
    return num / den


def verify_tables_for_edition(
    tex_path: Path,
    j1: dict[str, Any],
    j2: dict[str, Any],
    j3: dict[str, Any],
    j4: dict[str, Any],
    j5: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    tag = tex_path.name
    tex = tex_path.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 1: tab:main_200f
    # ------------------------------------------------------------------
    t1 = extract_table_rows(tex, "tab:main_200f")
    t1_map = {
        "YOLO11n-pose Sim v1": "sim_v1",
        "YOLO11n-pose Sim v2 (DR)": "sim_v2_dr",
        "YOLO11n-pose Sim v3 (3D)": "sim_v3",
        "Points2Points (Ctrl)": "pts2pts_gated",
        "YOLO11n-seg Parts": "yolo_seg",
        "P2P-Distill (Unfilt.)": "p2p_unfilt",
        "P2P-Distill (Gated)": "p2p_gated",
        "YOLO11n-pose + AL-20*": "al20",
    }
    for needle, key in t1_map.items():
        row = find_row(t1, needle)
        d = j1["eval_200_unified"][key]
        ci_lo, ci_hi = j1["bootstrap_95ci_200f"][key]["p50_ci95"]
        assert_eq(errors, f"{tag} T1 {key} fps", row[3], rhu(d["fps"], 1))
        assert_eq(errors, f"{tag} T1 {key} rec", row[4], rhu(d["recall"] * 100.0, 1))
        assert_eq(
            errors, f"{tag} T1 {key} cls", row[5], rhu(d["class_accuracy"] * 100.0, 1)
        )
        assert_eq(errors, f"{tag} T1 {key} rmse", row[6], rhu(d["rmse_px"], 2))
        assert_eq(errors, f"{tag} T1 {key} mae", row[7], rhu(d["mae_px"], 2))
        exp_p50 = f"{rhu(d['p50_px'], 2)} [{rhu(ci_lo, 1)}, {rhu(ci_hi, 1)}]"
        assert_eq(errors, f"{tag} T1 {key} p50+CI", row[8], exp_p50)
        assert_eq(errors, f"{tag} T1 {key} p90", row[9], rhu(d["p90_px"], 2))
        assert_eq(errors, f"{tag} T1 {key} pck16", row[10], rhu(d["pck16"] * 100.0, 1))
        assert_eq(errors, f"{tag} T1 {key} pck32", row[11], rhu(d["pck32"] * 100.0, 1))
        assert_eq(errors, f"{tag} T1 {key} moks", row[12], rhu(d["mean_oks"], 3))
        assert_eq(
            errors, f"{tag} T1 {key} swap", row[13], rhu(d["swap_rate"] * 100.0, 2)
        )

    # ------------------------------------------------------------------
    # Table 2: tab:per_kp
    # ------------------------------------------------------------------
    t2 = extract_table_rows(tex, "tab:per_kp")
    t2_models = ["sim_v3", "pts2pts_gated", "yolo_seg", "p2p_gated", "al20"]
    for kp in [
        "nose",
        "left_ear",
        "right_ear",
        "neck",
        "left_hip",
        "right_hip",
        "tail_base",
    ]:
        row = find_row(t2, kp)
        for ci_idx, mkey in enumerate(t2_models, 1):
            kp_map = {
                item["keypoint"]: item["p50_px"]
                for item in j1["eval_200_unified"][mkey]["per_keypoint"]
            }
            assert_eq(errors, f"{tag} T2 {kp} {mkey}", row[ci_idx], rhu(kp_map[kp], 2))
    for cohort, row_lbl, pair in [
        ("resident", "Res Rec / p50", ("recall", "p50_px")),
        ("resident", "Res PCK16/Swp", ("pck16", "swap_rate")),
        ("intruder", "Int Rec / p50", ("recall", "p50_px")),
        ("intruder", "Int PCK16/Swp", ("pck16", "swap_rate")),
    ]:
        row = find_row(t2, row_lbl)
        for ci_idx, mkey in enumerate(t2_models, 1):
            cd = j1["eval_200_unified"][mkey][cohort]
            v1 = cd[pair[0]] * 100.0
            v2 = cd[pair[1]] * 100.0 if pair[1] == "swap_rate" else cd[pair[1]]
            assert_eq(
                errors,
                f"{tag} T2 {row_lbl} {mkey}",
                row[ci_idx],
                f"{rhu(v1, 1)}/{rhu(v2, 1)}",
            )

    # ------------------------------------------------------------------
    # Table 3: tab:clips (detector rows from j1 clip_0_299 & clip_4400_4699)
    # ------------------------------------------------------------------
    t3 = extract_table_rows(tex, "tab:clips")
    t3_models = [
        ("YOLO11n-pose Sim v3", "sim_v3"),
        ("Points2Points (Ctrl)", "pts2pts_gated"),
        ("YOLO11n-seg Parts", "yolo_seg"),
        ("P2P-Distill (Gated)", "p2p_gated"),
        ("YOLO11n-pose + AL-20*", "al20"),
    ]
    clip_blocks = [
        ("clip_0_299_filtered_full", t3[2:11]),
        ("clip_4400_4699_full", t3[11:20]),
    ]
    for clip_key, block_rows in clip_blocks:
        for needle, mkey in t3_models:
            row = find_row(block_rows, needle, col=1)
            d = j1[clip_key][mkey]
            assert_eq(
                errors,
                f"{tag} T3 {clip_key} {mkey} rec",
                row[3],
                rhu(d["recall"] * 100.0, 1),
            )
            assert_eq(
                errors, f"{tag} T3 {clip_key} {mkey} rmse", row[4], rhu(d["rmse_px"], 2)
            )
            assert_eq(
                errors, f"{tag} T3 {clip_key} {mkey} mae", row[5], rhu(d["mae_px"], 2)
            )
            assert_eq(
                errors, f"{tag} T3 {clip_key} {mkey} p50", row[6], rhu(d["p50_px"], 2)
            )
            assert_eq(
                errors,
                f"{tag} T3 {clip_key} {mkey} pck16",
                row[7],
                rhu(d["pck16"] * 100.0, 1),
            )
            assert_eq(
                errors,
                f"{tag} T3 {clip_key} {mkey} pck32",
                row[8],
                rhu(d["pck32"] * 100.0, 1),
            )
            assert_eq(
                errors,
                f"{tag} T3 {clip_key} {mkey} oks_map",
                row[9],
                rhu(d["oks_map"], 4),
            )
            assert_eq(
                errors,
                f"{tag} T3 {clip_key} {mkey} swap",
                row[10],
                rhu(d["swap_rate"] * 100.0, 2),
            )
            exp_ri = (
                f"{rhu(d['resident']['p50_px'], 1)} / {rhu(d['intruder']['p50_px'], 1)}"
            )
            assert_eq(errors, f"{tag} T3 {clip_key} {mkey} res/int", row[11], exp_ri)

    # ------------------------------------------------------------------
    # Table 5: tab:kinematics
    # ------------------------------------------------------------------
    t5 = extract_table_rows(tex, "tab:kinematics")
    t5_map = {
        "Sim v3 (n=228)": "sim_v3",
        "Pts2Pts (n=246)": "pts2pts_gated",
        "YOLO-Seg (n=280)": "yolo_seg",
        "VOS-Fus. f0-GT": "hybrid_f0",
        "VOS-Fus. 0-sd": "hybrid_zero_seed",
        "P2P Unfilt.": "p2p_unfilt",
        "P2P Gated": "p2p_gated",
        "AL-20*": "al20",
    }
    for needle, key in t5_map.items():
        row = find_row(t5, needle)
        d = j1["dyadic_kinematics_clip_0_299"][key]
        assert_eq(errors, f"{tag} T5 {key} nn_r", row[1], rhu(d["nn_pearson_r"], 3))
        assert_eq(errors, f"{tag} T5 {key} nn_mae", row[2], rhu(d["nn_mae_px"], 1))
        assert_eq(errors, f"{tag} T5 {key} cont_f1", row[3], rhu(d["nn_contact_f1"], 3))
        assert_eq(errors, f"{tag} T5 {key} ag_r", row[4], rhu(d["ag_pearson_r"], 3))
        assert_eq(errors, f"{tag} T5 {key} ag_mae", row[5], rhu(d["ag_mae_px"], 1))
        exp_cos = f"{rhu(d['res_heading_cos'], 3)}/{rhu(d['int_heading_cos'], 3)}"
        assert_eq(errors, f"{tag} T5 {key} cos", row[6], exp_cos)

    # ------------------------------------------------------------------
    # Table 6: tab:mars400
    # ------------------------------------------------------------------
    t6 = extract_table_rows(tex, "tab:mars400")
    j2_by_name = {r["name"]: r for r in j2["mars_400_comparison"]}
    t6_cis = j4["supplement"]["table6_uniform_cluster_cis"]

    # 6a. External baselines from j4["external_baselines"]
    ext_rows = [
        ("FastPose-TVM5K R18", "supermouse_tvm5k_r18"),
        ("ImageNet-R18 N=10", "imagenet_r18_mars_n10"),
        ("ImageNet-R18 N=50", "imagenet_r18_mars_n50"),
        ("FastPose-TVM5K+N=10*", "fastpose_tvm5k_mars_n10"),
        ("FastPose-TVM5K+N=50*", "fastpose_tvm5k_mars_n50"),
        ("ImageNet-R18 N=200*", "imagenet_r18_mars_n200"),
    ]
    for needle, key in ext_rows:
        row = find_row(t6, needle)
        d = j4["external_baselines"][key]["mars_400"]
        lo, hi = d["uncond_pck020_ci95_cluster"]
        assert_eq(errors, f"{tag} T6 {key} rec", row[2], rhu(d["recall_pct"], 1))
        exp_pck = f"{rhu(d['uncond_pck020'], 1)} [{rhu(lo, 1)}, {rhu(hi, 1)}] ({rhu(d['matched_pck020'], 1)})"
        assert_eq(errors, f"{tag} T6 {key} pck", row[3], exp_pck)
        assert_eq(errors, f"{tag} T6 {key} p50", row[4], rhu(d["matched_p50_norm"], 3))
        assert_eq(errors, f"{tag} T6 {key} pol", row[5], rhu(d["matched_polarity"], 1))
        assert_eq(errors, f"{tag} T6 {key} swp", row[6], rhu(d["matched_swap"], 1))
        b = rhu(d["by_strain"]["black_c57"], 0)
        w = rhu(d["by_strain"]["white_balbc"], 0)
        assert_eq(errors, f"{tag} T6 {key} B/W", row[8], f"{b}/{w}")
        assert_eq(
            errors,
            f"{tag} T6 {key} Std",
            row[9],
            rhu(d["by_group"]["standard_separated"]["uncond_pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {key} Soc",
            row[10],
            rhu(d["by_group"]["close_social"]["uncond_pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {key} Impl",
            row[11],
            rhu(d["by_group"]["head_implant"]["uncond_pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {key} Curl",
            row[12],
            rhu(d["by_group"]["curled_compact"]["uncond_pck020"], 1),
        )

    # 6b. Auto-box rows from j4["auto_mask_latency"]
    auto_rows = [
        ("Auto YOLO-Seg+SAM2", "auto_yolo_seg_sam2_mars400"),
        ("Auto P2P-Box+SAM2", "auto_p2p_boxes_sam2_mars400"),
    ]
    for needle, key in auto_rows:
        row = find_row(t6, needle)
        top = j4["auto_mask_latency"][key]
        d = top["cutie_v2_dt_v4_full0L"]
        lo, hi = d["uncond_ci95_cluster"]
        assert_eq(errors, f"{tag} T6 {key} rec", row[2], rhu(top["recall_pct"], 1))
        exp_pck = f"{rhu(d['uncond_pck020'], 1)} [{rhu(lo, 1)}, {rhu(hi, 1)}] ({rhu(d['matched_pck020'], 1)})"
        assert_eq(errors, f"{tag} T6 {key} pck", row[3], exp_pck)
        assert_eq(errors, f"{tag} T6 {key} pol", row[5], rhu(d["matched_polarity"], 1))
        assert_eq(errors, f"{tag} T6 {key} swp", row[6], rhu(d["matched_swap"], 1))
        b = rhu(d["by_strain_uncond"]["black_c57"], 0)
        w = rhu(d["by_strain_uncond"]["white_balbc"], 0)
        assert_eq(errors, f"{tag} T6 {key} B/W", row[8], f"{b}/{w}")

    # 6c. Legacy j2 rows with uniform 200-frame cluster CIs from j4["supplement"]
    legacy_rows = [
        ("Weak-KP", "Weak-KP->Part->Pose Oracle", "Weak-KP->Part->Pose Oracle", False),
        (
            "YOLO11n-pose Sim v3",
            "YOLO11n-pose Sim v3 (0-shot)",
            "YOLO11n-pose Sim v3 (0-shot)",
            True,
        ),
        (
            "Points2Points (Ctrl)",
            "Points2Points-Distill (Ctrl)",
            "Points2Points-Distill (Ctrl)",
            True,
        ),
        (
            "YOLO11n-seg Parts",
            "YOLO11n-seg Body-Parts->Pose",
            "YOLO11n-seg Body-Parts->Pose",
            True,
        ),
        (
            "P2P-Distill (Gated)",
            "Parts2Points-Distill (Gated)",
            "Parts2Points-Distill (Gated)",
            True,
        ),
        (
            "YOLO11n-pose+AL-20*",
            "YOLO11n-pose Sim v3 + AL-20*",
            "YOLO11n-pose Sim v3 + AL-20*",
            True,
        ),
        (
            "Cutie-Pose v1",
            "Cutie-Pose v1 (582KB, Sim v3)",
            "Cutie-Pose v1 (582KB, Sim v3)",
            False,
        ),
        (
            "Cutie-BPS v1",
            "Cutie-BodyPartSeg v1 (580KB, Sim v3)",
            "Cutie-BPS v1 (580KB, Sim v3)",
            False,
        ),
        (
            "Cutie-BPS v2 (Sim3, 1x)",
            "Cutie-BodyPartSeg v2 (Sim v3, 1x)",
            "Cutie-BPS v2 (Sim3, 1x)",
            False,
        ),
        (
            "Cutie-BPS v2+0L (1x)",
            "Cutie-BPS v2 + 0-Label MARS Distill (1x)",
            "Cutie-BPS v2+0L (1x)",
            False,
        ),
        (
            "Cutie-v2+Weak N=50",
            "Cutie-BPS v2 + Weak-KP MARS (N=50, D4)",
            "Cutie-v2+Weak N=50 (D4)",
            False,
        ),
        (
            "Cutie-v2+Weak N=200",
            "Cutie-BPS v2 + Weak-KP MARS (N=200, D4)",
            "Cutie-v2+Weak N=200 (D4)",
            False,
        ),
        (
            "Cutie-v2+Weak N=600",
            "Cutie-BPS v2 + Weak-KP MARS (N=600, D4)",
            "Cutie-v2+Weak N=600 (D4)",
            False,
        ),
    ]
    for needle, j2_key, ci_key, show_matched in legacy_rows:
        row = find_row(t6, needle)
        d = j2_by_name[j2_key]
        ci_lo, ci_hi = t6_cis[ci_key]["ci95_cluster"]
        exp_rec = "100" if d["recall"] == 1.0 else rhu(d["recall"] * 100.0, 1)
        assert_eq(errors, f"{tag} T6 {j2_key} rec", row[2], exp_rec)
        exp_pck = (
            f"{rhu(d['pck020_all'] * 100.0, 1)} [{rhu(ci_lo, 1)}, {rhu(ci_hi, 1)}]"
        )
        if show_matched:
            exp_pck += f" ({rhu(d['pck020_matched'] * 100.0, 1)})"
        assert_eq(errors, f"{tag} T6 {j2_key} pck", row[3], exp_pck)
        assert_eq(errors, f"{tag} T6 {j2_key} p50", row[4], rhu(d["p50_norm"], 3))
        assert_eq(
            errors, f"{tag} T6 {j2_key} pol", row[5], rhu(d["polarity"] * 100.0, 1)
        )
        assert_eq(
            errors, f"{tag} T6 {j2_key} swp", row[6], rhu(d["swap_rate"] * 100.0, 1)
        )
        if d["auroc"] is not None:
            exp_au = f"{rhu(d['auroc'], 3)} ({rhu(d['pck020_at_80'] * 100.0, 1)})"
            assert_eq(errors, f"{tag} T6 {j2_key} auroc", row[7], exp_au)
        b = rhu(d["per_strain"]["black_c57"]["pck020_all"] * 100.0, 0)
        w = rhu(d["per_strain"]["white_balbc"]["pck020_all"] * 100.0, 0)
        assert_eq(errors, f"{tag} T6 {j2_key} B/W", row[8], f"{b}/{w}")
        assert_eq(
            errors,
            f"{tag} T6 {j2_key} Std",
            row[9],
            rhu(d["per_regime"]["standard_separated"]["pck020_all"] * 100.0, 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {j2_key} Soc",
            row[10],
            rhu(d["per_regime"]["close_social"]["pck020_all"] * 100.0, 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {j2_key} Impl",
            row[11],
            rhu(d["per_regime"]["head_implant"]["pck020_all"] * 100.0, 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {j2_key} Curl",
            row[12],
            rhu(d["per_regime"]["curled_compact"]["pck020_all"] * 100.0, 1),
        )

    # 6d. DT-v4 Full+0L (s42, 1x) from j3 seed0_detail + j4 saved_s42_cluster_summaries
    dt4_row = find_row(t6, "DT-v4 Full+0L (s42, 1x)")
    dt4_s0 = j3["experiment_1b_zero_label_distill"]["dt_v4_full_distill0"]["mars_400"][
        "seed0_detail"
    ]
    dt4_cl = j4["e1b_3seed_clusters"]["saved_s42_cluster_summaries"][
        "dt_v4_full_distill0"
    ]["mars_400"]
    ci_lo, ci_hi = dt4_cl["ci95_cluster"]
    assert_eq(
        errors,
        f"{tag} T6 DT4+0L pck",
        dt4_row[3],
        f"{rhu(dt4_s0['pck020'], 1)} [{rhu(ci_lo, 1)}, {rhu(ci_hi, 1)}]",
    )
    assert_eq(errors, f"{tag} T6 DT4+0L p50", dt4_row[4], rhu(dt4_s0["p50_norm"], 3))
    assert_eq(errors, f"{tag} T6 DT4+0L pol", dt4_row[5], rhu(dt4_s0["polarity"], 1))
    assert_eq(errors, f"{tag} T6 DT4+0L swp", dt4_row[6], rhu(dt4_s0["swap"], 1))
    assert_eq(
        errors,
        f"{tag} T6 DT4+0L auroc",
        dt4_row[7],
        f"{rhu(dt4_s0['auroc'], 3)} ({rhu(dt4_s0['pck020_at_80cov'], 1)})",
    )
    assert_eq(
        errors,
        f"{tag} T6 DT4+0L B/W",
        dt4_row[8],
        f"{rhu(dt4_s0['by_strain']['black_c57'], 0)}/{rhu(dt4_s0['by_strain']['white_balbc'], 0)}",
    )
    assert_eq(
        errors,
        f"{tag} T6 DT4+0L Std",
        dt4_row[9],
        rhu(dt4_s0["by_group"]["standard_separated"]["pck020"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T6 DT4+0L Soc",
        dt4_row[10],
        rhu(dt4_s0["by_group"]["close_social"]["pck020"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T6 DT4+0L Impl",
        dt4_row[11],
        rhu(dt4_s0["by_group"]["head_implant"]["pck020"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T6 DT4+0L Curl",
        dt4_row[12],
        rhu(dt4_s0["by_group"]["curled_compact"]["pck020"], 1),
    )

    # 6e. Residual-suite HRNet-W32, HRNet-W18s & FastPose-v2.4 27kp rows in Table 6
    hr_b = j5["parts"]["hrnet_baselines"]
    for needle, key in [
        ("FastPose-TVM5K HRN18s", "fastpose_tvm5k_hrnet18s"),
        ("FastPose-v2.4 27kp N=10*", "fastpose_tvm5k_mars_n10_replay"),
        ("FastPose-v2.4 27kp N=50*", "fastpose_tvm5k_mars_n50_replay"),
    ]:
        row = find_row(t6, needle)
        d = hr_b[key]["mars_400"]
        lo, hi = d["uncond_pck020_ci95_cluster"]
        assert_eq(errors, f"{tag} T6 {key} rec", row[2], rhu(d["recall_pct"], 1))
        exp_pck = f"{rhu(d['uncond_pck020'], 1)} [{rhu(lo, 1)}, {rhu(hi, 1)}] ({rhu(d['matched_pck020'], 1)})"
        assert_eq(errors, f"{tag} T6 {key} pck", row[3], exp_pck)
        assert_eq(errors, f"{tag} T6 {key} p50", row[4], rhu(d["matched_p50_norm"], 3))
        assert_eq(errors, f"{tag} T6 {key} pol", row[5], rhu(d["matched_polarity"], 1))
        assert_eq(errors, f"{tag} T6 {key} swp", row[6], rhu(d["matched_swap"], 1))
        b = rhu(d["by_strain"]["black_c57"], 0)
        w = rhu(d["by_strain"]["white_balbc"], 0)
        assert_eq(errors, f"{tag} T6 {key} B/W", row[8], f"{b}/{w}")
        assert_eq(
            errors,
            f"{tag} T6 {key} Std",
            row[9],
            rhu(d["by_group"]["standard_separated"]["uncond_pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {key} Soc",
            row[10],
            rhu(d["by_group"]["close_social"]["uncond_pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {key} Impl",
            row[11],
            rhu(d["by_group"]["head_implant"]["uncond_pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T6 {key} Curl",
            row[12],
            rhu(d["by_group"]["curled_compact"]["uncond_pck020"], 1),
        )

    td_row = find_row(t6, "TD HRNet-W32")
    td_m = hr_b["topdown_hrnet_w32_tvm5k"]["mars_400"]
    lo, hi = td_m["pck020_ci95_cluster"]
    assert_eq(
        errors,
        f"{tag} T6 TD-HRN32 pck",
        td_row[3],
        f"{rhu(td_m['pck020'], 1)} [{rhu(lo, 1)}, {rhu(hi, 1)}]",
    )
    assert_eq(errors, f"{tag} T6 TD-HRN32 p50", td_row[4], rhu(td_m["p50_norm"], 3))
    assert_eq(errors, f"{tag} T6 TD-HRN32 pol", td_row[5], rhu(td_m["polarity"], 1))
    assert_eq(errors, f"{tag} T6 TD-HRN32 swp", td_row[6], rhu(td_m["swap"], 1))
    assert_eq(
        errors,
        f"{tag} T6 TD-HRN32 B/W",
        td_row[8],
        f"{rhu(td_m['by_strain']['black_c57'], 0)}/{rhu(td_m['by_strain']['white_balbc'], 0)}",
    )
    assert_eq(
        errors,
        f"{tag} T6 TD-HRN32 Std",
        td_row[9],
        rhu(td_m["by_group"]["standard_separated"]["pck020"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T6 TD-HRN32 Soc",
        td_row[10],
        rhu(td_m["by_group"]["close_social"]["pck020"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T6 TD-HRN32 Impl",
        td_row[11],
        rhu(td_m["by_group"]["head_implant"]["pck020"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T6 TD-HRN32 Curl",
        td_row[12],
        rhu(td_m["by_group"]["curled_compact"]["pck020"], 1),
    )

    # ------------------------------------------------------------------
    # Table 7: tab:latency (Unified single-session steady-state CPU & MPS)
    # ------------------------------------------------------------------
    t7 = extract_table_rows(tex, "tab:latency")
    lat = j4["auto_mask_latency"]["full_latency_breakdown"]
    rlat = j5["parts"]["mps_latency"]
    assert_contains(
        errors,
        f"{tag} T7 P2P CPU",
        find_row(t7, "P2P-Distill")[1],
        f"{rhu(lat['cpu']['yolo11n_pose_p2p_ms_per_frame'], 1)} ms ({rhu(lat['cpu']['yolo11n_pose_p2p_fps'], 1)} FPS)",
    )
    assert_contains(
        errors,
        f"{tag} T7 P2P MPS",
        find_row(t7, "P2P-Distill")[2],
        f"{rhu(lat['mps']['yolo11n_pose_p2p_ms_per_frame'], 1)} ms ({rhu(lat['mps']['yolo11n_pose_p2p_fps'], 1)} FPS)",
    )
    for col_i, dev in [(1, "cpu"), (2, "mps")]:
        d = rlat[dev]
        assert_contains(
            errors,
            f"{tag} T7 Cutie35 {dev}",
            find_row(t7, "Cutie 35.0M")[col_i],
            f"{rhu(d['cutie_orig_35m_streaming_ms'], 1)} ms",
        )
        assert_contains(
            errors,
            f"{tag} T7 Cutie15 {dev}",
            find_row(t7, "Cutie 15.8M")[col_i],
            f"{rhu(d['cutie_comp_15m_streaming_ms'], 1)} ms ({rhu(d['cutie_speedup_x'], 2)}x)",
        )
        assert_contains(
            errors,
            f"{tag} T7 DecodeROI {dev}",
            find_row(t7, "Mask Decode + Sync")[col_i],
            f"{rhu(d['mask_decode_roi_transfer_2roi_ms'], 1)} ms",
        )
        assert_contains(
            errors,
            f"{tag} T7 CropWarp {dev}",
            find_row(t7, "ROI Crop + Prev-Prob")[col_i],
            f"{rhu(d['roi_sample_warp_2roi_ms'], 2)} ms",
        )
        assert_contains(
            errors,
            f"{tag} T7 Head {dev}",
            find_row(t7, "Cutie-BPS v2 Head")[col_i],
            f"{rhu(d['cutie_bps_v2_head_2roi_ms'], 1)} / {rhu(d['cutie_bps_v2_head_per_roi_ms'], 1)} ms",
        )
        assert_contains(
            errors,
            f"{tag} T7 Solver {dev}",
            find_row(t7, "Geometric Solver")[col_i],
            f"{rhu(d['pose_solver_2roi_ms'], 2)} ms",
        )
        assert_contains(
            errors,
            f"{tag} T7 StreamNoGlue {dev}",
            find_row(t7, "Streaming VOS (No Glue)")[col_i],
            f"{rhu(d['streaming_vos_no_glue_ms'], 1)} ms ({rhu(d['streaming_vos_no_glue_fps'], 2)} FPS)",
        )
        assert_contains(
            errors,
            f"{tag} T7 StreamE2E {dev}",
            find_row(t7, "Streaming VOS (Full E2E")[col_i],
            f"{rhu(d['streaming_vos_e2e_measured_ms'], 1)} ms ({rhu(d['streaming_vos_e2e_measured_fps'], 2)} FPS)",
        )
        c1 = f"{int(rhu(d['cold_auto_detect_1x_ms'], 0)):,}"
        c2 = f"{int(rhu(d['cold_auto_detect_2x_ms'], 0)):,}"
        assert_contains(
            errors,
            f"{tag} T7 ColdAuto {dev}",
            find_row(t7, "Cold Auto-Det.")[col_i],
            f"{c1} / {c2} ms",
        )

    # ------------------------------------------------------------------
    # Table 8: tab:dtv4_multilab
    # ------------------------------------------------------------------
    t8 = extract_table_rows(tex, "tab:dtv4_multilab")
    e1_ddof1 = j4["e1b_3seed_clusters"]["e1_3seed_ddof1_converted"]
    e1_7unt = j4["supplement"]["e1_s42_7unt_pooled"]
    e1_map = [
        ("Sim v3 (legacy", "sim_v3"),
        ("DT-v4 Core (100%", "dt_v4_core"),
        ("DT-v4 MultiLab", "dt_v4_multilab"),
        ("DT-v4 ADTS-MARS", "dt_v4_adts_mars"),
        ("DT-v4 All (Iso)", "dt_v4_all_iso"),
        ("DT-v4 Full (0-label", "dt_v4_full"),
    ]
    for needle, key in e1_map:
        row = find_row(t8, needle)
        d = e1_ddof1[key]
        assert_eq(
            errors,
            f"{tag} T8 {key} mars",
            row[2],
            f"{rhu(d['mars_400']['pck020_mean'], 1)} +/- {rhu(d['mars_400']['pck020_sd_ddof1'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} tvm",
            row[3],
            f"{rhu(d['tvm5k_13labs']['pck020_mean'], 1)} +/- {rhu(d['tvm5k_13labs']['pck020_sd_ddof1'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} tvmpol",
            row[4],
            rhu(d["tvm5k_13labs"]["polarity_mean"], 1),
        )
        exp_trim = f"{rhu(d['trimouse_3mice']['pck020_mean'], 1)} +/- {rhu(d['trimouse_3mice']['pck020_sd_ddof1'], 1)} (s42: {rhu(e1_7unt[key]['s42_7unt_pooled'], 1)})"
        assert_eq(errors, f"{tag} T8 {key} trim", row[5], exp_trim)
        assert_eq(
            errors,
            f"{tag} T8 {key} trimpol",
            row[6],
            rhu(d["trimouse_3mice"]["polarity_mean"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} ood",
            row[7],
            rhu(d["threejs_9scen"]["ood_macro_miou_mean"], 3),
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} dt4val",
            row[8],
            rhu(d["dt_v4_val"]["sem5_miou_mean"], 3),
        )

    e1b_3s = j4["e1b_3seed_clusters"]["e1b_true_end2end_3seed_ddof1"]
    e1b_7unt = j4["supplement"]["e1b_3seed_7unt_pooled"]
    for needle, key in [
        ("Sim v3 + 0-Lbl Distill", "sim_v3_distill0"),
        ("DT-v4 Full + 0-Lbl Distill", "dt_v4_full_distill0"),
    ]:
        row = find_row(t8, needle)
        d = e1b_3s[key]
        u = e1b_7unt[key]
        assert_eq(
            errors,
            f"{tag} T8 {key} mars",
            row[2],
            f"{rhu(d['mars_400']['pck020']['mean'], 1)} +/- {rhu(d['mars_400']['pck020']['sd'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} tvm",
            row[3],
            f"{rhu(d['tvm5k_13labs']['pck020']['mean'], 1)} +/- {rhu(d['tvm5k_13labs']['pck020']['sd'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} tvmpol",
            row[4],
            rhu(d["tvm5k_13labs"]["polarity"]["mean"], 1),
        )
        exp_trim = f"{rhu(d['trimouse_3mice']['pck020']['mean'], 1)} +/- {rhu(d['trimouse_3mice']['pck020']['sd'], 1)} (7unt: {rhu(u['mean'], 1)}+/-{rhu(u['sd'], 1)})"
        assert_eq(errors, f"{tag} T8 {key} trim", row[5], exp_trim)
        assert_eq(
            errors,
            f"{tag} T8 {key} trimpol",
            row[6],
            rhu(d["trimouse_3mice"]["polarity"]["mean"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} ood",
            row[7],
            rhu(d["threejs_9scen"]["ood_macro_miou"]["mean"], 3),
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} dt4val",
            row[8],
            rhu(d["dt_v4_val"]["sem5_miou"]["mean"], 3),
        )

    # 8c. MorphNet-v3 (s42 controls + 3-seed pure-syn/all_iso) & 3-seed Calibrated Pooling
    ma = j4["morphnet_and_hybrid"]["morphnet_audit"]
    e3 = j3["experiment_3_morphnet_and_hybrid"]
    for needle, key, e3_key in [
        ("MorphNet-v3 (svf_only", "morphnet_v3_svf_only", None),
        ("MorphNet-v3 (direct_only", "morphnet_v3_direct_only", None),
        (
            "MorphNet-v3 (Atlas,",
            "morphnet_v3_atlas_dual_gated",
            "morphnet_v3_atlas_0shot",
        ),
    ]:
        row = find_row(t8, needle)
        d = ma[key]
        assert_eq(
            errors,
            f"{tag} T8 {key} mars",
            row[2],
            rhu(d["mars_400_roi64"]["pck020"], 1),
        )
        assert_eq(
            errors, f"{tag} T8 {key} tvm", row[3], rhu(d["tvm5k_13labs"]["pck020"], 1)
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} tvmpol",
            row[4],
            rhu(d["tvm5k_13labs"]["polarity"], 1),
        )
        if e3_key is not None:
            p7 = pooled_7unt(e3[e3_key]["trimouse_3mice"]["by_group"])
            assert_eq(
                errors,
                f"{tag} T8 {key} trim",
                row[5],
                f"{rhu(d['trimouse_3mice']['pck020'], 1)} (7unt: {rhu(p7, 1)})",
            )
        else:
            assert_eq(
                errors,
                f"{tag} T8 {key} trim",
                row[5],
                rhu(d["trimouse_3mice"]["pck020"], 1),
            )
        assert_eq(
            errors,
            f"{tag} T8 {key} trimpol",
            row[6],
            rhu(d["trimouse_3mice"]["polarity"], 1),
        )

    m3_t = j5["parts"]["morphnet_3seed_target_calib"]["morphnet_3seed_tiers"]
    for needle, key in [
        ("MorphNet-v3 Pure-Syn", "morphnet_v3_dt_v4_core_puresyn"),
        ("MorphNet-v3 (dt_v4_all", "morphnet_v3_dt_v4_all_iso"),
    ]:
        row = find_row(t8, needle)
        d = m3_t[key]
        assert_eq(
            errors,
            f"{tag} T8 {key} mars",
            row[2],
            f"{rhu(d['mars_400_roi64_pck020']['mean'], 1)}+/-{rhu(d['mars_400_roi64_pck020']['sd'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} tvm",
            row[3],
            f"{rhu(d['tvm5k_pck020']['mean'], 1)}+/-{rhu(d['tvm5k_pck020']['sd'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} tvmpol",
            row[4],
            rhu(d["tvm5k_polarity"]["mean"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} trim",
            row[5],
            f"{rhu(d['trimouse_pck020']['mean'], 1)}+/-{rhu(d['trimouse_pck020']['sd'], 1)} (7u: {rhu(d['trimouse_7unt_pooled']['mean'], 1)}+/-{rhu(d['trimouse_7unt_pooled']['sd'], 1)})",
        )
        assert_eq(
            errors,
            f"{tag} T8 {key} trimpol",
            row[6],
            rhu(d["trimouse_polarity"]["mean"], 1),
        )

    p3 = j5["parts"]["morphnet_3seed_target_calib"]["pooling_3seed_target_calib"]
    for needle, mkey in [
        ("SynVal-Z Log-Pool", "synval_z_log_pool"),
        ("Target-Z Log-Pool", "target_z_log_pool"),
    ]:
        row = find_row(t8, needle)
        for col_i, bk in [(2, "mars_400"), (3, "tvm5k_13labs"), (5, "trimouse_3mice")]:
            v = p3[bk]["modes_3seed_ddof1"][mkey]["pck020"]
            assert_eq(
                errors,
                f"{tag} T8 {mkey} {bk}",
                row[col_i],
                f"{rhu(v['mean'], 1)}+/-{rhu(v['sd'], 1)}",
            )
        assert_eq(
            errors,
            f"{tag} T8 {mkey} tvmpol",
            row[4],
            rhu(p3["tvm5k_13labs"]["modes_3seed_ddof1"][mkey]["polarity"]["mean"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T8 {mkey} trimpol",
            row[6],
            rhu(p3["trimouse_3mice"]["modes_3seed_ddof1"][mkey]["polarity"]["mean"], 1),
        )

    # 8d. Zero-GT-Box multi-lab auto-mask pipelines
    am = j5["parts"]["automask_multilab"]
    for needle, bsrc, head_k in [
        ("P2P-Box\\toSAM2+Cutie-v2", "p2p_distill", "cutie_v2_dt_v4_full0L"),
        ("FP7kp-Box\\toSAM2+MorphNet", "fastpose_tvm5k", "morphnet_v3_dt_v4"),
        ("FP7kp-Box\\toSAM2+Cutie-v2", "fastpose_tvm5k", "cutie_v2_dt_v4_full0L"),
    ]:
        row = find_row(t8, needle)
        tv_top = am[f"tvm5k_13labs__{bsrc}"]
        tr_top = am[f"trimouse_3mice__{bsrc}"]
        tv = tv_top[head_k]
        tr = tr_top[head_k]
        assert_eq(
            errors,
            f"{tag} T8d {needle} tvm",
            row[3],
            f"{rhu(tv['uncond_pck020'], 1)}/{rhu(tv['matched_pck020'], 1)} @{rhu(tv_top['recall_pct'], 0)}",
        )
        assert_eq(
            errors, f"{tag} T8d {needle} tvmpol", row[4], rhu(tv["matched_polarity"], 1)
        )
        assert_eq(
            errors,
            f"{tag} T8d {needle} trim",
            row[5],
            f"{rhu(tr['uncond_pck020'], 1)}/{rhu(tr['matched_pck020'], 1)} @{rhu(tr_top['recall_pct'], 0)} (7u: {rhu(tr['untouched_7vid_pooled_pck020'], 1)})",
        )
        assert_eq(
            errors,
            f"{tag} T8d {needle} trimpol",
            row[6],
            rhu(tr["matched_polarity"], 1),
        )

    # 8e. Supervised Top-Down HRNet-W32 & Raw-RGB FastPose baselines
    td_t8 = find_row(t8, "TD HRNet-W32")
    td_all = hr_b["topdown_hrnet_w32_tvm5k"]
    assert_eq(
        errors,
        f"{tag} T8e TD-HRN32 mars",
        td_t8[2],
        f"{rhu(td_all['mars_400']['pck020'], 1)} (100%)",
    )
    assert_eq(
        errors,
        f"{tag} T8e TD-HRN32 tvm",
        td_t8[3],
        f"{rhu(td_all['tvm5k_13labs']['pck020'], 1)} (100%)",
    )
    assert_eq(
        errors,
        f"{tag} T8e TD-HRN32 tvmpol",
        td_t8[4],
        rhu(td_all["tvm5k_13labs"]["polarity"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T8e TD-HRN32 trim",
        td_t8[5],
        f"{rhu(td_all['trimouse_3mice']['pck020'], 1)} (100%; 7u: {rhu(td_all['trimouse_3mice']['untouched_7vid_pooled_pck020'], 1)})",
    )
    assert_eq(
        errors,
        f"{tag} T8e TD-HRN32 trimpol",
        td_t8[6],
        rhu(td_all["trimouse_3mice"]["polarity"], 1),
    )

    for needle, src_dict, key in [
        ("FastPose-TVM5K R18 (Raw)", j4["external_baselines"], "supermouse_tvm5k_r18"),
        ("FastPose-TVM5K HRN18s (Raw)", hr_b, "fastpose_tvm5k_hrnet18s"),
        (
            "FastPose-TVM5K + N=10 (no rep.)",
            j4["external_baselines"],
            "fastpose_tvm5k_mars_n10",
        ),
        (
            "FastPose-TVM5K + N=50 (no rep.)",
            j4["external_baselines"],
            "fastpose_tvm5k_mars_n50",
        ),
        ("FastPose-v2.4 27kp N=10", hr_b, "fastpose_tvm5k_mars_n10_replay"),
        ("FastPose-v2.4 27kp N=50", hr_b, "fastpose_tvm5k_mars_n50_replay"),
        ("ImageNet-R18 MARS N=200", j4["external_baselines"], "imagenet_r18_mars_n200"),
    ]:
        row = find_row(t8, needle)
        d = src_dict[key]
        m, tv, tr = d["mars_400"], d["tvm5k_13labs"], d["trimouse_3mice"]
        assert_eq(
            errors,
            f"{tag} T8e {key} mars",
            row[2],
            f"{rhu(m['uncond_pck020'], 1)}/{rhu(m['matched_pck020'], 1)} @{rhu(m['recall_pct'], 0)}",
        )
        assert_eq(
            errors,
            f"{tag} T8e {key} tvm",
            row[3],
            f"{rhu(tv['uncond_pck020'], 1)}/{rhu(tv['matched_pck020'], 1)} @{rhu(tv['recall_pct'], 0)}",
        )
        assert_eq(
            errors, f"{tag} T8e {key} tvmpol", row[4], rhu(tv["matched_polarity"], 1)
        )
        assert_eq(
            errors,
            f"{tag} T8e {key} trim",
            row[5],
            f"{rhu(tr['uncond_pck020'], 1)}/{rhu(tr['matched_pck020'], 1)} @{rhu(tr['recall_pct'], 0)} (7u: {rhu(tr['untouched_7vid_pooled_pck020'], 1)})",
        )
        assert_eq(
            errors, f"{tag} T8e {key} trimpol", row[6], rhu(tr["matched_polarity"], 1)
        )

    # ------------------------------------------------------------------
    # Table 9: tab:fewshot
    # ------------------------------------------------------------------
    t9 = extract_table_rows(tex, "tab:fewshot")
    e2 = j3["experiment_2_few_shot_efficiency"]
    for needle, fam, nk in [
        ("Real-Only Scratch (N=10)", "real_only_scratch", "N=10"),
        ("Real-Only Scratch (N=25)", "real_only_scratch", "N=25"),
        ("Real-Only Scratch (N=50)", "real_only_scratch", "N=50"),
        ("Real-Only Scratch (N=200)", "real_only_scratch", "N=200"),
        ("DT-v4 All Replay (N=10)", "dt_v4_all_replay", "N=10"),
        ("DT-v4 All Replay (N=50)", "dt_v4_all_replay", "N=50"),
        ("DT-v4 All Replay (N=200)", "dt_v4_all_replay", "N=200"),
    ]:
        row = find_row(t9, needle)
        d = e2[fam][nk]
        assert_eq(
            errors, f"{tag} T9 {fam}_{nk} mars", row[1], rhu(d["mars_400"]["pck020"], 1)
        )
        assert_eq(
            errors,
            f"{tag} T9 {fam}_{nk} tvm",
            row[2],
            rhu(d["tvm5k_13labs"]["pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T9 {fam}_{nk} trim",
            row[3],
            rhu(d["trimouse_3mice"]["pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T9 {fam}_{nk} ood",
            row[4],
            rhu(d["threejs_9scen"]["ood_macro_miou"], 3),
        )

    sr = find_row(t9, "Sim v3 Replay")
    s10, s200 = e2["sim_v3_replay"]["N=10"], e2["sim_v3_replay"]["N=200"]
    assert_eq(
        errors,
        f"{tag} T9 sim_replay mars",
        sr[1],
        f"{rhu(s10['mars_400']['pck020'], 1)}/{rhu(s200['mars_400']['pck020'], 1)}",
    )
    assert_eq(
        errors,
        f"{tag} T9 sim_replay tvm",
        sr[2],
        f"{rhu(s10['tvm5k_13labs']['pck020'], 1)}/{rhu(s200['tvm5k_13labs']['pck020'], 1)}",
    )
    assert_eq(
        errors,
        f"{tag} T9 sim_replay trim",
        sr[3],
        f"{rhu(s10['trimouse_3mice']['pck020'], 1)}/{rhu(s200['trimouse_3mice']['pck020'], 1)}",
    )
    assert_eq(
        errors,
        f"{tag} T9 sim_replay ood",
        sr[4],
        f"{rhu_no_lead_zero(s10['threejs_9scen']['ood_macro_miou'], 3)}/{rhu_no_lead_zero(s200['threejs_9scen']['ood_macro_miou'], 3)}",
    )

    dt4_t9 = find_row(t9, "DT-v4 Full+0L (N=0, s42)")
    dt4_s42 = j4["e1b_3seed_clusters"]["saved_s42_cluster_summaries"][
        "dt_v4_full_distill0"
    ]
    dt4_e1b = j3["experiment_1b_zero_label_distill"]["dt_v4_full_distill0"]
    assert_eq(
        errors, f"{tag} T9 dt4 mars", dt4_t9[1], rhu(dt4_s42["mars_400"]["pck020"], 1)
    )
    assert_eq(
        errors,
        f"{tag} T9 dt4 tvm",
        dt4_t9[2],
        rhu(dt4_s42["tvm5k_13labs"]["pck020"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T9 dt4 trim",
        dt4_t9[3],
        rhu(dt4_s42["trimouse_3mice"]["pck020"], 1),
    )
    assert_eq(
        errors,
        f"{tag} T9 dt4 ood",
        dt4_t9[4],
        rhu(dt4_e1b["threejs_9scen"]["seed0_detail"]["ood_macro_miou"], 3),
    )

    for needle, key in [
        ("ImageNet-R18 (Raw, 50f", "imagenet_r18_mars_n50"),
        ("ImageNet-R18 (Raw, 200f", "imagenet_r18_mars_n200"),
    ]:
        row = find_row(t9, needle)
        d = j4["external_baselines"][key]
        assert_eq(
            errors,
            f"{tag} T9 {key} mars",
            row[1],
            rhu(d["mars_400"]["uncond_pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T9 {key} tvm",
            row[2],
            rhu(d["tvm5k_13labs"]["uncond_pck020"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T9 {key} trim",
            row[3],
            rhu(d["trimouse_3mice"]["uncond_pck020"], 1),
        )

    fp_nr = find_row(t9, "FastPose-TVM5K (20m/100m)")
    nr10 = j4["external_baselines"]["fastpose_tvm5k_mars_n10"]
    nr50 = j4["external_baselines"]["fastpose_tvm5k_mars_n50"]
    assert_eq(
        errors,
        f"{tag} T9 fp_nr mars",
        fp_nr[1],
        f"{rhu(nr10['mars_400']['uncond_pck020'], 1)}/{rhu(nr50['mars_400']['uncond_pck020'], 1)}",
    )
    assert_eq(
        errors,
        f"{tag} T9 fp_nr tvm",
        fp_nr[2],
        f"{rhu(nr10['tvm5k_13labs']['uncond_pck020'], 1)}/{rhu(nr50['tvm5k_13labs']['uncond_pck020'], 1)}",
    )
    assert_eq(
        errors,
        f"{tag} T9 fp_nr trim",
        fp_nr[3],
        f"{rhu(nr10['trimouse_3mice']['uncond_pck020'], 1)}/{rhu(nr50['trimouse_3mice']['uncond_pck020'], 1)}",
    )

    fp_rep = find_row(t9, "FastPose-v2.4 27kp (20m/100m)")
    r10 = hr_b["fastpose_tvm5k_mars_n10_replay"]
    r50 = hr_b["fastpose_tvm5k_mars_n50_replay"]
    assert_eq(
        errors,
        f"{tag} T9 fp_rep mars",
        fp_rep[1],
        f"{rhu(r10['mars_400']['uncond_pck020'], 1)}/{rhu(r50['mars_400']['uncond_pck020'], 1)}",
    )
    assert_eq(
        errors,
        f"{tag} T9 fp_rep tvm",
        fp_rep[2],
        f"{rhu(r10['tvm5k_13labs']['uncond_pck020'], 1)}/{rhu(r50['tvm5k_13labs']['uncond_pck020'], 1)}",
    )
    assert_eq(
        errors,
        f"{tag} T9 fp_rep trim",
        fp_rep[3],
        f"{rhu(r10['trimouse_3mice']['uncond_pck020'], 1)}/{rhu(r50['trimouse_3mice']['uncond_pck020'], 1)}",
    )

    # ------------------------------------------------------------------
    # Table 10: tab:sturman_oft
    # ------------------------------------------------------------------
    t10 = extract_table_rows(tex, "tab:sturman_oft")
    st = j4["sturman_oft"]["ablation_table"]
    t10_map = [
        ("Silhouette-Only", "silhouette_only"),
        ("Sim v3 Sil+Parts (0 OFT)", "sim_v3_sil_plus_parts"),
        ("DT-v4 All Sil+Parts (0 OFT)", "dt_v4_all_iso_sil_plus_parts"),
        ("DT-v4 Full+0L Sil+Parts (0 OFT)", "dt_v4_full_distill0_sil_plus_parts"),
        ("Static DLC Keypoints", "static_dlc_12d"),
        ("Silhouette + Static DLC", "sil_plus_static_dlc"),
        (
            "DT-v4 Full+0L Parts-Only + Static DLC",
            "dt_v4_full_distill0_parts_only_plus_static_dlc",
        ),
        ("Sim v3 Sil+Parts + Static DLC", "sim_v3_sil_parts_plus_static_dlc"),
        (
            "DT-v4 Full+0L Sil+Parts + Static DLC",
            "dt_v4_full_distill0_sil_parts_plus_static_dlc",
        ),
        ("Temporal DLC Kinematics", "temporal_dlc_36d"),
        ("Silhouette + Temporal DLC", "sil_plus_temporal_dlc"),
        (
            "DT-v4 Full+0L Parts-Only + Temp.",
            "dt_v4_full_distill0_parts_only_plus_temporal_dlc",
        ),
        ("Sim v3 Sil+Parts + Temp.", "sim_v3_sil_parts_plus_temporal_dlc"),
        (
            "MorphNet DT-v4 Sil+Parts + Temp.",
            "morphnet_dt_v4_sil_parts_plus_temporal_dlc",
        ),
        (
            "DT-v4 Full+0L Sil+Parts + Temp.",
            "dt_v4_full_distill0_sil_parts_plus_temporal_dlc",
        ),
        (
            "DT-v4 All (Iso) Sil+Parts + Temp.",
            "dt_v4_all_iso_sil_parts_plus_temporal_dlc",
        ),
    ]
    for needle, key in t10_map:
        row = find_row(t10, needle)
        d = st[key]
        assert_eq(
            errors, f"{tag} T10 {key} pooled", row[1], rhu(d["pooled_macro_f1"], 1)
        )
        assert_eq(
            errors,
            f"{tag} T10 {key} 8v",
            row[2],
            f"{rhu(d['vid8_mean_f1'], 1)} +/- {rhu(d['vid8_sd_f1'], 1)}",
        )
        assert_eq(
            errors, f"{tag} T10 {key} 6unt", row[3], rhu(d["untouched6_mean_f1"], 1)
        )
        pc = d["per_class_f1"]
        assert_eq(errors, f"{tag} T10 {key} groom", row[4], rhu(pc["Grooming"], 1))
        assert_eq(errors, f"{tag} T10 {key} unsup", row[5], rhu(pc["Unsupported"], 1))
        assert_eq(errors, f"{tag} T10 {key} supp", row[6], rhu(pc["Supported"], 1))
        assert_eq(errors, f"{tag} T10 {key} expl", row[7], rhu(pc["Exploring"], 1))
    sim_temp_row = find_row(t10, "Sim v3 Sil+Parts + Temp.")
    assert_contains(errors, f"{tag} T10 sim_v3_temp win_dir", sim_temp_row[8], "1/8")

    # 10c. DLC-Free detection & 5-frame strided (+/-12f) MorphNet temporal kinematics
    st_df = j5["parts"]["sturman_dlcfree_temporal"]["lovo_table"]
    for needle, key in [
        ("DLC-Free Static Cutie Parts (0 DLC)", "dlcfree_static_cutie_0dlc"),
        ("DLC-Free Temp. Sil. (5-fr +/- 12f, 0 DLC)", "dlcfree_temp_sil_0dlc"),
        ("DLC-Free Temp. Sil+Parts (MorphNet, 0 DLC)", "dlcfree_temp_parts_0dlc"),
        ("DLC-Free Static Cutie + Temp. DLC", "dlcfree_static_cutie_plus_temp_dlc"),
        ("DLC-Free Temp. Sil. + Temp. DLC", "dlcfree_temp_sil_plus_temp_dlc"),
        ("DLC-Free Temp. Sil+Parts (MorphNet)+DLC", "dlcfree_temp_parts_plus_temp_dlc"),
    ]:
        row = find_row(t10, needle)
        d = st_df[key]
        assert_eq(
            errors, f"{tag} T10c {key} pooled", row[1], rhu(d["pooled_macro_f1"], 1)
        )
        assert_eq(
            errors,
            f"{tag} T10c {key} 8v",
            row[2],
            f"{rhu(d['vid8_mean_f1'], 1)} +/- {rhu(d['vid8_sd_f1'], 1)}",
        )
        assert_eq(
            errors, f"{tag} T10c {key} 6unt", row[3], rhu(d["untouched6_mean_f1"], 1)
        )
        pc = d["per_class_f1"]
        assert_eq(errors, f"{tag} T10c {key} groom", row[4], rhu(pc["Grooming"], 1))
        assert_eq(errors, f"{tag} T10c {key} unsup", row[5], rhu(pc["Unsupported"], 1))
        assert_eq(errors, f"{tag} T10c {key} supp", row[6], rhu(pc["Supported"], 1))
        assert_eq(errors, f"{tag} T10c {key} expl", row[7], rhu(pc["Exploring"], 1))

    # ------------------------------------------------------------------
    # Table 11: tab:ablations
    # ------------------------------------------------------------------
    t11 = extract_table_rows(tex, "tab:ablations")
    ab = j4["ablations"]["tiers_3seed_ddof1"]
    ss = j4["e1b_3seed_clusters"]["component_controls"]["dt_v4_core_single_scale_p0"]
    t11_map = [
        ("DT-v4 Core (Gauss", ab["dt_v4_core"]),
        ("Core Single-Scale", ss),
        ("Core Loco-Only", ab["dt_v4_core_loco"]),
        ("Core Cones", ab["dt_v4_core_cones"]),
        ("Home-Cage Uniform", ab["dt_v4_homecage_uniform"]),
        ("ADTS Pure-Syn", ab["dt_v4_adts_pure_syn"]),
    ]
    for needle, d in t11_map:
        row = find_row(t11, needle)
        assert_eq(
            errors,
            f"{tag} T11 {needle} mars",
            row[1],
            f"{rhu(d['mars_400']['pck020']['mean'], 1)}+/-{rhu(d['mars_400']['pck020']['sd'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T11 {needle} tvm",
            row[2],
            f"{rhu(d['tvm5k_13labs']['pck020']['mean'], 1)}+/-{rhu(d['tvm5k_13labs']['pck020']['sd'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T11 {needle} trim",
            row[3],
            f"{rhu(d['trimouse_3mice']['pck020']['mean'], 1)}+/-{rhu(d['trimouse_3mice']['pck020']['sd'], 1)}",
        )
        if "threejs_9scen" in d:
            assert_eq(
                errors,
                f"{tag} T11 {needle} ood",
                row[4],
                rhu(d["threejs_9scen"]["ood_macro_miou"]["mean"], 3),
            )

    cm = j4["calms21_streaming"]["modes"]
    t11_3ep_rows = [r for r in t11 if len(r) >= 5 and "/" in r[1]]
    for needle, key in [
        ("Cold Single-Frame", "cold_single_frame"),
        ("True Streaming VOS", "true_streaming_vos_only"),
    ]:
        row = find_row(t11_3ep_rows, needle)
        d = cm[key]
        assert_eq(
            errors,
            f"{tag} T11 3ep {key} pck",
            row[1],
            f"{rhu(d['all_3ep']['pck020'], 1)} / {rhu(d['untouched_2ep']['pck020'], 1)}",
        )
        assert_eq(
            errors,
            f"{tag} T11 3ep {key} all_pol",
            row[2],
            rhu(d["all_3ep"]["polarity"], 1),
        )
        assert_eq(
            errors,
            f"{tag} T11 3ep {key} unt_pol",
            row[3],
            rhu(d["untouched_2ep"]["polarity"], 1),
        )
        assert_eq(
            errors, f"{tag} T11 3ep {key} cswp", row[4], rhu(d["curled_all"]["swap"], 1)
        )

    # 11c. Expanded 8-episode strictly untouched CalMS21 block
    c8 = j5["parts"]["calms21_expanded"]["modes_pooled"]
    t11_8ep_rows = [
        r for r in t11 if len(r) >= 5 and "/" not in r[1] and "+/-" not in r[1]
    ]
    for needle, key, expect_wins in [
        ("Cold Single-Frame", "cold_single_frame", False),
        ("True Streaming VOS", "true_streaming_vos_only", True),
    ]:
        row = find_row(t11_8ep_rows, needle)
        d = c8[key]
        assert_eq(errors, f"{tag} T11 8ep {key} pck", row[1], rhu(d["pck020"], 1))
        assert_eq(errors, f"{tag} T11 8ep {key} pol", row[2], rhu(d["polarity"], 1))
        exp_swp = f"{rhu(d['swap'], 1)} (7/8)" if expect_wins else rhu(d["swap"], 1)
        assert_eq(errors, f"{tag} T11 8ep {key} swp", row[3], exp_swp)
        assert_eq(errors, f"{tag} T11 8ep {key} cswp", row[4], rhu(d["curled_swap"], 1))

    # ------------------------------------------------------------------
    # Hygiene & prose consistency checks
    # ------------------------------------------------------------------
    for item in check_unescaped_percent(tex):
        errors.append(f"[UNESCAPED %] {tag}:{item['line']}: {item['excerpt'][:100]}")

    if "22.9\\,px MAE" in tex:
        errors.append(
            f"[PROSE ROUNDING] {tag}: '22.9\\,px MAE' should be '23.0\\,px MAE' (22.95 half-up, matching Table 5)"
        )
    if "$r=0.875$" in tex:
        errors.append(
            f"[PROSE ROUNDING] {tag}: '$r=0.875$' should be '$r=0.876$' (0.8755 half-up, matching Table 5)"
        )
    for stale_needle, fix_hint in [
        ("1.27$\\times$", "stale CPU speedup (use 1.18x steady-state)"),
        (">93\\%", "false on 8-ep CalMS21 (882/960 = 91.9%; use 91.9--93.6%)"),
        (
            "0.0008\\%",
            "stale single-seed MorphNet folding ceiling (use <=0.0015% 3-seed)",
        ),
        (
            "anterior--posterior swaps",
            "swap metric is left/right (L/R) ear+hip swap, not AP",
        ),
        (
            "Table~\\ref{tab:dtv4_multilab}d): raw-RGB",
            "supervised block moved to Table 8e",
        ),
    ]:
        if stale_needle in tex:
            errors.append(
                f"[STALE PROSE] {tag}: contains {stale_needle!r} ({fix_hint})"
            )

    return errors


def check_hygiene() -> list[str]:
    errors: list[str] = []
    forbidden = [
        ("file:///Users/", "machine-local file:// link"),
        ("/Users/", "machine-local absolute path"),
        ("run_9of10_peer_review", "internal peer-review script name"),
        ("remediation_v2_results", "internal peer-review JSON name"),
    ]
    for path in sorted(PAPER_DIR.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix not in {".tex", ".md", ".bib", ".sty"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle, reason in forbidden:
            if needle in text:
                errors.append(
                    f"[HYGIENE] {path.relative_to(REPO_ROOT)} contains {reason}: {needle!r}"
                )
        if path.suffix in {".tex", ".md"} and "SuperMouse" in text:
            errors.append(
                f"[HYGIENE] {path.relative_to(REPO_ROOT)} still mentions 'SuperMouse' (use 'FastPose-TVM5K')"
            )
    return errors


def main() -> int:
    j1 = json.loads((PAPER_DIR / "paper_stats_and_kinematics.json").read_text())
    j2 = json.loads((PAPER_DIR / "caltech_mars_cutie_v2_results.json").read_text())
    j3 = json.loads((PAPER_DIR / "digital_twin_v4_benchmark_results.json").read_text())
    j4 = json.loads((PAPER_DIR / "parts_before_points_eval_suite.json").read_text())
    j5 = json.loads((PAPER_DIR / "parts_before_points_residual_suite.json").read_text())

    all_errors: list[str] = []
    for tex_path in [
        PAPER_DIR / "parts_before_points.tex",
        PAPER_DIR / "arxiv" / "main.tex",
    ]:
        all_errors.extend(verify_tables_for_edition(tex_path, j1, j2, j3, j4, j5))
    all_errors.extend(check_hygiene())

    j_tex = (PAPER_DIR / "parts_before_points.tex").read_text()
    a_tex = (PAPER_DIR / "arxiv" / "main.tex").read_text()
    for lbl in [
        "tab:main_200f",
        "tab:per_kp",
        "tab:clips",
        "tab:oft54",
        "tab:kinematics",
        "tab:mars400",
        "tab:latency",
        "tab:dtv4_multilab",
        "tab:fewshot",
        "tab:sturman_oft",
        "tab:ablations",
    ]:
        jr = extract_table_rows(j_tex, lbl)
        ar = extract_table_rows(a_tex, lbl)
        if jr != ar:
            all_errors.append(
                f"[PARITY] Table {lbl} differs between journal and arXiv editions"
            )

    if all_errors:
        print(f"[FAIL] {len(all_errors)} verification error(s):")
        for e in all_errors:
            print("  " + e)
        return 1

    print(
        "[PASS] Tables 1-3, 5-11 match JSON ground truth (ROUND_HALF_UP), 11/11 edition parity=100%, hygiene=clean."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
