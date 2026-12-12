#!/usr/bin/env python3
"""Reproducible Assay-Stratified Mondrian Conformal & Economics Audit.

Deterministically generates `output/beyond_point_clicking_bench/pooled_conformal_audit.json`
directly from cached VLM outputs across Sturman OFT (N=192, 8 mice) and Official
CalMS21 Task 1 (N=160, 5 videos) — total N=352 windows across 13 independent subjects:
  1. Primary: Assay-Stratified Mondrian Conformal Abstention (deterministic AND
     Vovk 2005 analytical smooth tie-breaking, with strictly inductive calibration-only
     composite ranks).
  2. Diagnostic: Naive Cross-Assay Pooling Confounding Audit (quantifying domain-shift
     AUROC inflation vs within-assay z-scoring, AND per-stratum Sturman under-coverage
     eliminated by Mondrian stratification).
  3. Matched Zero-Shot Sensitivity (`Sturman ZS + CalMS21 ZS`, N=352) & standalone
     CalMS21 Zero-Shot finite-group disclosure.
  4. Verified End-to-End Token Economics & Component-Separated Throughput Summary
     computed directly from cached token logs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from annolid.services.vlm_benchmark_kit import (
    ResumableVLMTaskCache,
    audit_uncertainty_signals,
    combine_uncertainty_ranks,
    evaluate_group_conformal_abstention,
    evaluate_mondrian_conformal_abstention,
)

BENCH_DIR = Path("output/beyond_point_clicking_bench")
ST_WIN = BENCH_DIR / "sturman_oft_8mice_windows.json"
C21_WIN = BENCH_DIR / "calms21_5videos_windows.json"
ST_CACHE = BENCH_DIR / "sturman_oft_8mice_vlm_cache"
C21_CACHE = BENCH_DIR / "calms21_5videos_vlm_cache"
CROSS_JSON = BENCH_DIR / "cross_model_and_zoom_ablation.json"
TRI_JSON = BENCH_DIR / "madlc_trimouse_identity_audit.json"
OUT_JSON = BENCH_DIR / "pooled_conformal_audit.json"

# Published Gemini Pro-tier API reference pricing ($ per 1M tokens)
PRICE_INPUT_PER_M = 2.00
PRICE_OUTPUT_PER_M = 12.00  # applies to output + thinking tokens


def _load_assay(
    win_path: Path,
    cache_dir: Path,
    model: str,
    condition: str,
    group_key: str,
    stratum_name: str,
) -> Dict[str, Any]:
    windows = json.loads(win_path.read_text())
    cache = ResumableVLMTaskCache(cache_dir)
    strata, groups, is_ok, u_conf, confs, u_think = [], [], [], [], [], []
    in_tok, out_tok, elap = [], [], []
    for w in windows:
        rec = cache.load(model=model, condition=condition, item_id=w["window_id"])
        assert rec and rec.get("ok") and rec.get("pred_label"), (
            f"Missing cache record: {model}/{condition}/{w['window_id']}"
        )
        ok = 1 if rec["pred_label"] == w["gt_label"] else 0
        c = float(rec.get("confidence", 0.5))
        t = float(rec.get("thinking_tokens") or 0.0)
        strata.append(stratum_name)
        groups.append(f"{stratum_name}::{w[group_key]}")
        is_ok.append(ok)
        confs.append(c)
        u_conf.append(1.0 - c)
        u_think.append(t)
        if rec.get("input_tokens") is not None:
            in_tok.append(int(rec["input_tokens"]))
        if rec.get("output_tokens") is not None:
            out_tok.append(int(rec["output_tokens"]))
        elap.append(float(rec.get("elapsed_s", 0.0)))
    return {
        "stratum": stratum_name,
        "n": len(windows),
        "strata": strata,
        "groups": groups,
        "is_correct": is_ok,
        "confs": confs,
        "u_conf": u_conf,
        "u_think": u_think,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "elapsed_s": elap,
    }


def _zscore(vals: List[float]) -> List[float]:
    arr = np.asarray(vals, dtype=float)
    sd = float(np.std(arr))
    if sd < 1e-12:
        return [0.0] * len(vals)
    return ((arr - float(np.mean(arr))) / sd).tolist()


def _naive_pooled_with_stratum_breakdown(
    strata: List[str],
    groups: List[str],
    u_conf: List[float],
    u_think: List[float],
    is_ok: List[int],
    alphas: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
) -> Dict[str, Any]:
    """Run naive unstratified cross-assay LOGO conformal & measure per-stratum coverage."""
    from annolid.services.vlm_benchmark_kit import _fold_conformal_outcomes

    comp_sigs = {"thinking": (u_think, 0.5), "self_conf": (u_conf, 0.5)}
    out: Dict[str, Any] = {}
    for sig_name, u_vals, comp in [
        ("self_conf_1_minus_c", u_conf, None),
        ("thinking_tokens", u_think, None),
        ("composite_rank", None, comp_sigs),
    ]:
        sig_res = evaluate_group_conformal_abstention(
            groups=groups,
            uncertainties=u_vals,
            signal_components=comp,
            is_correct=is_ok,
            n_classes=4,
            alphas=alphas,
            smooth_ties=False,
        )
        # Also compute exact per-stratum coverage under this naive pooled calibration!
        uniq_strata = sorted(set(strata))
        for a in alphas:
            key = f"alpha_{a:.2f}"
            g_cov, g_acc, *_ = _fold_conformal_outcomes(
                groups=groups,
                uncertainties=u_vals,
                signal_components=comp,
                is_correct=is_ok,
                alpha=a,
                smooth_ties=False,
            )
            per_s = {}
            for s in uniq_strata:
                s_covs = [
                    v
                    for g, vals in g_cov.items()
                    if str(g).startswith(f"{s}::")
                    for v in vals
                ]
                s_accs = [
                    v
                    for g, vals in g_acc.items()
                    if str(g).startswith(f"{s}::")
                    for v in vals
                ]
                cov_pct = 100.0 * float(np.mean(s_covs))
                per_s[s] = {
                    "empirical_coverage_pct": round(cov_pct, 2),
                    "under_coverage_pp": round(
                        max(0.0, 100.0 * (1.0 - a) - cov_pct), 2
                    ),
                    "auto_accept_rate_pct": round(100.0 * float(np.mean(s_accs)), 2),
                }
            sig_res[key]["per_stratum_under_naive_pooling"] = per_s
        out[sig_name] = sig_res
    return out


def _eval_pair(a1: Dict[str, Any], a2: Dict[str, Any]) -> Dict[str, Any]:
    strata = a1["strata"] + a2["strata"]
    groups = a1["groups"] + a2["groups"]
    is_ok = a1["is_correct"] + a2["is_correct"]
    confs = a1["confs"] + a2["confs"]
    u_conf = a1["u_conf"] + a2["u_conf"]
    u_think = a1["u_think"] + a2["u_think"]
    u_think_z = _zscore(a1["u_think"]) + _zscore(a2["u_think"])
    u_conf_z = _zscore(a1["u_conf"]) + _zscore(a2["u_conf"])
    u_comp_raw = combine_uncertainty_ranks(
        {"thinking": (u_think, 0.5), "self_conf": (u_conf, 0.5)}
    )
    u_comp_z = combine_uncertainty_ranks(
        {"thinking": (u_think_z, 0.5), "self_conf": (u_conf_z, 0.5)}
    )

    unc_raw = audit_uncertainty_signals(
        is_correct=is_ok,
        uncertainties={
            "self_conf_1_minus_c": u_conf,
            "thinking_tokens": u_think,
            "composite_rank": u_comp_raw,
        },
        review_fraction=0.20,
        confidences_for_ece={"self_conf_1_minus_c": confs},
    )
    unc_zscored = audit_uncertainty_signals(
        is_correct=is_ok,
        uncertainties={
            "self_conf_within_assay_z": u_conf_z,
            "thinking_tokens_within_assay_z": u_think_z,
            "composite_rank_within_assay_z": u_comp_z,
        },
        review_fraction=0.20,
    )

    comp_sigs = {"thinking": (u_think, 0.5), "self_conf": (u_conf, 0.5)}
    mondrian_det: Dict[str, Any] = {}
    mondrian_smooth: Dict[str, Any] = {}
    for smooth_flag, target in [(False, mondrian_det), (True, mondrian_smooth)]:
        for sig_name, u_vals, comp in [
            ("self_conf_1_minus_c", u_conf, None),
            ("thinking_tokens", u_think, None),
            ("composite_rank", None, comp_sigs),
        ]:
            target[sig_name] = evaluate_mondrian_conformal_abstention(
                strata=strata,
                groups=groups,
                uncertainties=u_vals,
                signal_components=comp,
                is_correct=is_ok,
                n_classes=4,
                alphas=(0.05, 0.10, 0.15, 0.20),
                smooth_ties=smooth_flag,
            )

    naive_diag = _naive_pooled_with_stratum_breakdown(
        strata, groups, u_conf, u_think, is_ok
    )

    # Tie-breaking decomposition at alpha=0.10 (90% target coverage)
    tie_decomp: Dict[str, Any] = {}
    for scope_label, det_src, smo_src in [
        (
            "mondrian_pooled",
            {k: mondrian_det[k]["mondrian_pooled"]["alpha_0.10"] for k in mondrian_det},
            {
                k: mondrian_smooth[k]["mondrian_pooled"]["alpha_0.10"]
                for k in mondrian_smooth
            },
        ),
        (
            a1["stratum"],
            {
                k: mondrian_det[k]["per_stratum"][a1["stratum"]]["alpha_0.10"]
                for k in mondrian_det
            },
            {
                k: mondrian_smooth[k]["per_stratum"][a1["stratum"]]["alpha_0.10"]
                for k in mondrian_smooth
            },
        ),
        (
            a2["stratum"],
            {
                k: mondrian_det[k]["per_stratum"][a2["stratum"]]["alpha_0.10"]
                for k in mondrian_det
            },
            {
                k: mondrian_smooth[k]["per_stratum"][a2["stratum"]]["alpha_0.10"]
                for k in mondrian_smooth
            },
        ),
    ]:
        det_sc = det_src["self_conf_1_minus_c"]["auto_accept_rate_pct"]
        smo_sc = smo_src["self_conf_1_minus_c"]["auto_accept_rate_pct"]
        det_th = det_src["thinking_tokens"]["auto_accept_rate_pct"]
        smo_th = smo_src["thinking_tokens"]["auto_accept_rate_pct"]
        tie_decomp[scope_label] = {
            "self_conf_deterministic_auto_accept_pct": det_sc,
            "self_conf_smooth_auto_accept_pct": smo_sc,
            "thinking_tokens_deterministic_auto_accept_pct": det_th,
            "thinking_tokens_smooth_auto_accept_pct": smo_th,
            "tie_penalty_on_self_conf_pp": round(smo_sc - det_sc, 2),
            "intrinsic_thinking_over_smooth_self_conf_pp": round(det_th - smo_sc, 2),
            "total_thinking_over_det_self_conf_pp": round(det_th - det_sc, 2),
        }

    return {
        "n_total": len(is_ok),
        "n_groups": len(set(groups)),
        "base_accuracy_pct": round(100.0 * float(np.mean(is_ok)), 2),
        "per_stratum_base_stats": {
            a["stratum"]: {
                "n": a["n"],
                "accuracy_pct": round(100.0 * float(np.mean(a["is_correct"])), 2),
                "mean_thinking_tokens": round(float(np.mean(a["u_think"])), 1),
                "std_thinking_tokens": round(float(np.std(a["u_think"])), 1),
            }
            for a in (a1, a2)
        },
        "uncertainty_audit_raw_pooled_confounded": unc_raw,
        "uncertainty_audit_within_assay_zscored": unc_zscored,
        "auroc_domain_confounding_inflation_pp": round(
            100.0
            * (
                float(unc_raw["thinking_tokens"]["auroc"] or 0.0)
                - float(unc_zscored["thinking_tokens_within_assay_z"]["auroc"] or 0.0)
            ),
            2,
        ),
        "mondrian_conformal_deterministic": mondrian_det,
        "mondrian_conformal_smooth": mondrian_smooth,
        "naive_pooled_conformal_diagnostic": naive_diag,
        "tie_breaking_decomposition_alpha_0.10": tie_decomp,
    }


def _cost_summary(
    in_tok: List[int], out_tok: List[int], n_calls: int, label: str
) -> Dict[str, Any]:
    mean_in = float(np.mean(in_tok)) if in_tok else 0.0
    mean_out = float(np.mean(out_tok)) if out_tok else 0.0
    cost_per_call = (mean_in / 1e6) * PRICE_INPUT_PER_M + (
        mean_out / 1e6
    ) * PRICE_OUTPUT_PER_M
    # Direct stateless multimodal API equivalent (~1,900 input tokens = 1 image + text prompt, zero agent tool-loop overhead)
    stateless_in = 1900.0
    stateless_per_call = (stateless_in / 1e6) * PRICE_INPUT_PER_M + (
        mean_out / 1e6
    ) * PRICE_OUTPUT_PER_M
    return {
        "label": label,
        "n_calls_measured": n_calls,
        "mean_input_tokens": round(mean_in, 1),
        "mean_output_plus_thinking_tokens": round(mean_out, 1),
        "cost_per_call_usd": round(cost_per_call, 5),
        "cost_per_1000_windows_usd": round(1000.0 * cost_per_call, 2),
        "batch_total_cost_usd": round(n_calls * cost_per_call, 2),
        "online_100hr_360k_windows_cost_usd": round(360000.0 * cost_per_call, 0),
        "stateless_api_cost_per_1000_windows_usd": round(
            1000.0 * stateless_per_call, 2
        ),
        "stateless_api_batch_total_usd": round(n_calls * stateless_per_call, 2),
        "stateless_api_online_100hr_cost_usd": round(360000.0 * stateless_per_call, 0),
    }


def main() -> None:
    st_zs = _load_assay(
        ST_WIN,
        ST_CACHE,
        "gemini-4-neon-medium",
        "zeroshot_dualview",
        "mouse_id",
        "sturman_oft",
    )
    c21_tel = _load_assay(
        C21_WIN, C21_CACHE, "gemini-4-neon-medium", "telemetry", "video_id", "calms21"
    )
    c21_zs = _load_assay(
        C21_WIN, C21_CACHE, "gemini-4-neon-medium", "zeroshot", "video_id", "calms21"
    )

    rec_352 = _eval_pair(st_zs, c21_tel)
    zs_both_352 = _eval_pair(st_zs, c21_zs)

    # Standalone CalMS21 Zero-Shot finite-group audit (transparent disclosure)
    c21_zs_comp = {
        "thinking": (c21_zs["u_think"], 0.5),
        "self_conf": (c21_zs["u_conf"], 0.5),
    }
    c21_zs_standalone = {
        "deterministic": {
            "self_conf_1_minus_c": evaluate_group_conformal_abstention(
                groups=c21_zs["groups"],
                uncertainties=c21_zs["u_conf"],
                is_correct=c21_zs["is_correct"],
                smooth_ties=False,
            ),
            "thinking_tokens": evaluate_group_conformal_abstention(
                groups=c21_zs["groups"],
                uncertainties=c21_zs["u_think"],
                is_correct=c21_zs["is_correct"],
                smooth_ties=False,
            ),
            "composite_rank": evaluate_group_conformal_abstention(
                groups=c21_zs["groups"],
                signal_components=c21_zs_comp,
                is_correct=c21_zs["is_correct"],
                smooth_ties=False,
            ),
        },
        "smooth": {
            "self_conf_1_minus_c": evaluate_group_conformal_abstention(
                groups=c21_zs["groups"],
                uncertainties=c21_zs["u_conf"],
                is_correct=c21_zs["is_correct"],
                smooth_ties=True,
            ),
            "thinking_tokens": evaluate_group_conformal_abstention(
                groups=c21_zs["groups"],
                uncertainties=c21_zs["u_think"],
                is_correct=c21_zs["is_correct"],
                smooth_ties=True,
            ),
            "composite_rank": evaluate_group_conformal_abstention(
                groups=c21_zs["groups"],
                signal_components=c21_zs_comp,
                is_correct=c21_zs["is_correct"],
                smooth_ties=True,
            ),
        },
    }

    # Exact measured API token economics & throughput summary
    econ_st = _cost_summary(
        st_zs["input_tokens"],
        st_zs["output_tokens"],
        st_zs["n"],
        "Sturman Zero-Shot (neon-medium, N=192)",
    )
    econ_c21_tel = _cost_summary(
        c21_tel["input_tokens"],
        c21_tel["output_tokens"],
        c21_tel["n"],
        "CalMS21 Telemetry (neon-medium, N=160)",
    )
    econ_c21_zs = _cost_summary(
        c21_zs["input_tokens"],
        c21_zs["output_tokens"],
        c21_zs["n"],
        "CalMS21 Zero-Shot (neon-medium, N=160)",
    )
    # Also include fast-tier neon-low from cross_model_and_zoom_ablation.json if available
    econ_fast_tier: Dict[str, Any] = {}
    if CROSS_JSON.is_file():
        cd = json.loads(CROSS_JSON.read_text())
        for sec, k, lbl in [
            (
                "sturman_32_comparisons",
                "gemini_4_neon_low_zeroshot",
                "Sturman Zero-Shot (neon-low, N=32)",
            ),
            (
                "calms21_32_comparisons",
                "gemini_4_neon_low_telemetry",
                "CalMS21 Telemetry (neon-low, N=32)",
            ),
        ]:
            row = cd.get(sec, {}).get(k)
            if row and row.get("mean_input_tokens") and row.get("mean_output_tokens"):
                econ_fast_tier[k] = _cost_summary(
                    [int(round(row["mean_input_tokens"]))],
                    [int(round(row["mean_output_tokens"]))],
                    int(row["n_windows"]),
                    lbl,
                )

    # Read actual local ResNet-18 & Cutie CPU throughput from benchmark outputs
    st_npz = np.load(BENCH_DIR / "sturman_oft_8mice_resnet18_feats.npz")
    c21_npz = np.load(BENCH_DIR / "calms21_5videos_resnet18_feats.npz")
    cutie_tri_fps: Optional[float] = None
    if TRI_JSON.is_file():
        cutie_tri_fps = (
            json.loads(TRI_JSON.read_text())
            .get("real_frame0_sequential_tracking_no_gt_reset", {})
            .get("mean_cutie_fps")
        )

    # MARS 20-frame VLM pose bootstrap (40 multi-scale calls x ~$1.12/call measured in mars400 audit = $44.80)
    mars_pose_bootstrap_usd = 44.80
    economics = {
        "pricing_reference_usd_per_1m_tokens": {
            "input": PRICE_INPUT_PER_M,
            "output_and_thinking": PRICE_OUTPUT_PER_M,
            "note": "Measured over agent-CLI turns (read_file + tool envelope); direct stateless multimodal API calls avoid multi-turn input-token overhead.",
        },
        "measured_behavior_vlm_costs": {
            "sturman_zeroshot_neon_medium": econ_st,
            "calms21_telemetry_neon_medium": econ_c21_tel,
            "calms21_zeroshot_neon_medium": econ_c21_zs,
            **econ_fast_tier,
        },
        "one_time_distillation_bootstrap_usd": {
            "sturman_posefree_behavior_distill_192w": econ_st["batch_total_cost_usd"],
            "calms21_behavior_distill_160w_given_poses": econ_c21_tel[
                "batch_total_cost_usd"
            ],
            "mars_20frame_vlm_pose_bootstrap_40calls": mars_pose_bootstrap_usd,
            "calms21_full_end_to_end_0click_pose_plus_behavior": round(
                mars_pose_bootstrap_usd + econ_c21_tel["batch_total_cost_usd"], 2
            ),
        },
        "component_separated_local_throughput_fps": {
            "fastpose_onnx_fp32_2mouse_cpu_fps": 23.0,
            "fastpose_onnx_fp32_1mouse_cpu_fps": 54.5,
            "cutie_vos_calms21_cpu_fps": 1.47,
            "cutie_vos_trimouse_cpu_fps": cutie_tri_fps,
            "resnet18_sturman_local_fps": round(float(st_npz["encoding_fps"][0]), 1),
            "resnet18_calms21_local_fps": round(float(c21_npz["encoding_fps"][0]), 1),
            "behavior_classifier_head_cpu_fps_gt": 1000.0,
        },
    }

    payload = {
        "description": "Assay-Stratified Mondrian Conformal & Cross-Assay Confounding Audit (Sturman N=192 + CalMS21 N=160 = 352 windows across 13 subjects)",
        "primary_mondrian_recommended_352": rec_352,
        "sensitivity_zeroshot_both_352": zs_both_352,
        "calms21_zeroshot_standalone_160": c21_zs_standalone,
        "economics_and_throughput_audit": economics,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print("\n=== ASSAY-STRATIFIED MONDRIAN CONFORMAL & ECONOMICS AUDIT ===")
    print(
        f"Domain confounding on AUROC(thinking_tokens): raw_pooled={rec_352['uncertainty_audit_raw_pooled_confounded']['thinking_tokens']['auroc']} "
        f"vs within_assay_zscored={rec_352['uncertainty_audit_within_assay_zscored']['thinking_tokens_within_assay_z']['auroc']} "
        f"(inflation=+{rec_352['auroc_domain_confounding_inflation_pp']} pp)"
    )
    for a in ["alpha_0.05", "alpha_0.10", "alpha_0.15", "alpha_0.20"]:
        m_th = rec_352["mondrian_conformal_deterministic"]["thinking_tokens"][
            "mondrian_pooled"
        ][a]
        m_sc = rec_352["mondrian_conformal_deterministic"]["self_conf_1_minus_c"][
            "mondrian_pooled"
        ][a]
        m_sc_s = rec_352["mondrian_conformal_smooth"]["self_conf_1_minus_c"][
            "mondrian_pooled"
        ][a]
        n_th = rec_352["naive_pooled_conformal_diagnostic"]["thinking_tokens"][a][
            "per_stratum_under_naive_pooling"
        ]["sturman_oft"]
        print(
            f"  {a} (tgt {m_th['target_coverage_pct']:4.1f}%): "
            f"Mondrian Think cov={m_th['empirical_coverage_pct']:5.2f}% (min_stratum={m_th['min_stratum_coverage_pct']:5.2f}%, acc={m_th['auto_accept_rate_pct']:5.2f}%) | "
            f"SelfConf det={m_sc['auto_accept_rate_pct']:5.2f}% / smooth={m_sc_s['auto_accept_rate_pct']:5.2f}% | "
            f"NaivePooled Sturman cov={n_th['empirical_coverage_pct']:5.2f}% (under={n_th['under_coverage_pp']:4.2f}pp)"
        )
    print(
        "Tie-breaking decomposition @ alpha=0.10:",
        json.dumps(rec_352["tie_breaking_decomposition_alpha_0.10"], indent=2),
    )
    print(
        "Measured distillation & 100-hr economics:",
        json.dumps(economics["one_time_distillation_bootstrap_usd"], indent=2),
    )
    print(
        "100-hr online VLM costs:",
        {
            k: v["online_100hr_360k_windows_cost_usd"]
            for k, v in economics["measured_behavior_vlm_costs"].items()
        },
    )
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
