"""Unit and lean-install tests for vlm_benchmark_kit, perception_router, and workspace skill."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from annolid.core.agent.tools import PerceptionRouterTool
from annolid.services.perception_router import (
    PARADIGM_BODY_PART_REGIONS,
    PARADIGM_DUAL_SYSTEM_HYBRID,
    PARADIGM_POSE_FREE_VLM,
    PARADIGM_SPARSE_KEYPOINTS,
    QUADRANT_Q1,
    QUADRANT_Q2,
    QUADRANT_Q3,
    QUADRANT_Q4,
    PerceptionTaskSpec,
    SegmentTelemetry,
    build_telemetry_grounded_behavior_prompt,
    recommend_perception_representation,
    route_segments_dual_system,
)
from annolid.services.vlm_benchmark_kit import (
    ResumableVLMTaskCache,
    audit_uncertainty_signals,
    combine_uncertainty_ranks,
    compute_cluster_bootstrap_ci,
    extract_json_object,
    holm_bonferroni_adjust,
    paired_cluster_bootstrap_delta,
    paired_cluster_sign_flip_p,
    recommended_agy_timeout_s,
    run_agy_vision_json,
    wilson_ci,
)


def test_vlm_benchmark_kit_cache_bootstrap_and_uncertainty(
    tmp_path: Path, monkeypatch
) -> None:
    assert extract_json_object('```json\n{"label": "walking"}\n```') == {
        "label": "walking"
    }
    # Non-greedy extraction ignores stray prose braces before/after valid JSON
    assert extract_json_object(
        'Note {aside}: {"label": "grooming", "confidence": 0.9} end {x}'
    ) == {
        "label": "grooming",
        "confidence": 0.9,
    }
    assert recommended_agy_timeout_s("gemini-4-neon-xhigh") >= 900
    assert recommended_agy_timeout_s("gemini-4-neon-high") >= 480
    assert recommended_agy_timeout_s("gemini-4-neon-medium") >= 240

    # Mock headless agy call
    img = tmp_path / "grid.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    captured_cmd: list[str] = []

    def _fake_run(cmd, **_kwargs):
        captured_cmd.extend(cmd)
        env = {
            "status": "SUCCESS",
            "response": '{"label": "supported_rearing", "confidence": 0.91}',
            "usage": {
                "input_tokens": 5000,
                "output_tokens": 12000,
                "thinking_tokens": 11800,
            },
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(env), stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    res = run_agy_vision_json(
        prompt="Classify behavior.",
        image_paths=[img],
        model="gemini-4-neon-xhigh",
    )
    assert res.ok is True
    assert res.thinking_tokens == 11800
    assert res.parsed_json == {"label": "supported_rearing", "confidence": 0.91}
    assert "--print-timeout" in captured_cmd
    assert "900s" in captured_cmd
    prompt_arg = captured_cmd[captured_cmd.index("-p") + 1]
    assert "read_file" in prompt_arg

    # Resumable cache skips already-valid cached items on second pass & blocks path traversal
    cache = ResumableVLMTaskCache(tmp_path / "cache")
    with pytest.raises(ValueError):
        cache.item_path(model="..", condition="c", item_id="x")
    with pytest.raises(ValueError):
        cache.item_path(model="m", condition="../escape", item_id="x")
    calls = {"n": 0}

    def _worker(item: dict) -> dict:
        calls["n"] += 1
        return {"ok": True, "id": item["id"], "score": item["id"] * 2}

    items = [{"id": 1}, {"id": 2}, {"id": 3}]
    r1 = cache.run_cached_batch(
        items=items,
        item_id_fn=lambda x: str(x["id"]),
        worker_fn=_worker,
        model="gemini-4-neon-high",
        condition="test",
        max_workers=2,
    )
    assert calls["n"] == 3
    assert len(r1) == 3

    r2 = cache.run_cached_batch(
        items=items,
        item_id_fn=lambda x: str(x["id"]),
        worker_fn=_worker,
        model="gemini-4-neon-high",
        condition="test",
        max_workers=2,
    )
    assert calls["n"] == 3  # 100% cache hit
    assert r2["2"]["score"] == 4

    # Cluster bootstrap & paired delta
    ga = {0: [1, 1, 1], 1: [1, 1, 0], 2: [1, 1, 1], 3: [1, 1, 1]}
    gb = {0: [1, 0, 0], 1: [0, 1, 0], 2: [1, 0, 0], 3: [0, 1, 0]}
    pt, lo, hi = compute_cluster_bootstrap_ci(ga, n_resamples=500, seed=7)
    assert lo <= pt <= hi
    delta = paired_cluster_bootstrap_delta(ga, gb, n_resamples=1000, seed=7)
    assert delta["delta"] > 0.4
    assert delta["ci95_lo"] > 0.0
    assert delta["p_boot"] < 0.05
    assert 0.0 < delta["p_sign_flip"] <= 1.0
    assert paired_cluster_sign_flip_p(ga, gb) == pytest.approx(0.125)
    assert holm_bonferroni_adjust([0.049, 0.30, 0.50]) == pytest.approx(
        [0.147, 0.60, 0.60]
    )
    lo_w, hi_w = wilson_ci(32, 32)
    assert 0.88 < lo_w < 0.92 and hi_w == pytest.approx(1.0)

    # Uncertainty audit + composite ranks (tie-aware AUROC, Spearman rho, ECE)
    correct = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    u_conf = [0.1, 0.2, 0.15, 0.3, 0.25, 0.2, 0.8, 0.9, 0.85, 0.95]
    u_think = [10, 12, 11, 15, 14, 13, 80, 95, 90, 100]
    comp = combine_uncertainty_ranks({"conf": (u_conf, 0.5), "think": (u_think, 0.5)})
    rep = audit_uncertainty_signals(
        is_correct=correct,
        uncertainties={"conf": u_conf, "think": u_think, "composite": comp},
        review_fraction=0.20,
    )
    assert rep["composite"]["auroc"] == pytest.approx(1.0)
    assert rep["composite"]["spearman_rho"] > 0.8
    assert rep["conf"]["ece_5bin"] is not None
    assert rep["composite"]["gain_vs_random_pp"] > 10.0


def test_perception_router_quadrants_dual_system_and_agent_tool() -> None:
    # Quadrant 1: Pure environmental/semantic ethogram on short clip -> skip pose!
    p_skip = recommend_perception_representation(
        PerceptionTaskSpec(
            task_goal="ethogram",
            requires_metric_kinematics=False,
            requires_environmental_context=True,
            num_animals=1,
            recording_minutes=5.0,
        )
    )
    assert p_skip.paradigm == PARADIGM_POSE_FREE_VLM
    assert p_skip.quadrant == QUADRANT_Q1
    assert p_skip.should_estimate_keypoints is False

    # Quadrant 2: High-FPS kinematics, clean single animal -> zero-shot bootstrap pose!
    p_kp = recommend_perception_representation(
        PerceptionTaskSpec(
            task_goal="kinematics",
            requires_metric_kinematics=True,
            requires_environmental_context=False,
            num_animals=1,
            occlusion_or_huddle_risk="low",
            recording_minutes=60.0,
        )
    )
    assert p_kp.paradigm == PARADIGM_SPARSE_KEYPOINTS
    assert p_kp.quadrant == QUADRANT_Q2
    assert p_kp.should_estimate_keypoints is True

    # Medium-occlusion multi-animal kinematics without scene context routes to Q3 (NOT Q4 VLM!)
    p_med_kin = recommend_perception_representation(
        PerceptionTaskSpec(
            task_goal="kinematics",
            requires_metric_kinematics=True,
            requires_environmental_context=False,
            num_animals=2,
            occlusion_or_huddle_risk="medium",
        )
    )
    assert p_med_kin.paradigm == PARADIGM_BODY_PART_REGIONS
    assert p_med_kin.quadrant == QUADRANT_Q3
    assert p_med_kin.should_estimate_keypoints is True

    # Quadrant 3: High occlusion / headstage without open-ended context -> body-part VOS!
    p_bp = recommend_perception_representation(
        PerceptionTaskSpec(
            task_goal="social_contact",
            requires_metric_kinematics=True,
            requires_environmental_context=False,
            num_animals=2,
            occlusion_or_huddle_risk="high",
            has_cranial_implant_or_tether=True,
        )
    )
    assert p_bp.paradigm == PARADIGM_BODY_PART_REGIONS
    assert p_bp.quadrant == QUADRANT_Q3

    # Quadrant 4: Joint kinematics + semantic ethogram -> Dual-System Hybrid Cascade + distillation!
    p_hyb = recommend_perception_representation(
        PerceptionTaskSpec(
            task_goal="hybrid",
            requires_metric_kinematics=True,
            requires_environmental_context=True,
            num_animals=2,
            occlusion_or_huddle_risk="high",
            recording_minutes=30.0,
        )
    )
    assert p_hyb.paradigm == PARADIGM_DUAL_SYSTEM_HYBRID
    assert p_hyb.quadrant == QUADRANT_Q4
    assert p_hyb.distillation_recommended is True

    # Dual-system segment routing saves VLM calls on easy walking & escalates rearing/contact
    segs = [
        SegmentTelemetry(
            "s0",
            0,
            24,
            "walking",
            0.96,
            mean_speed_px=8.5,
            mean_body_length_px=150.0,
            median_body_length_ref_px=155.0,
        ),
        SegmentTelemetry(
            "s1",
            25,
            49,
            "walking",
            0.94,
            mean_speed_px=9.0,
            mean_body_length_px=152.0,
            median_body_length_ref_px=155.0,
        ),
        SegmentTelemetry(
            "s2",
            50,
            74,
            "supported_rearing",
            0.62,
            mean_speed_px=1.2,
            mean_body_length_px=95.0,
            median_body_length_ref_px=155.0,
        ),
        SegmentTelemetry(
            "s3",
            75,
            99,
            "investigation",
            0.70,
            min_inter_animal_dist_px=45.0,
            mask_overlap_ratio=0.08,
        ),
    ]
    decisions, summary = route_segments_dual_system(segs)
    by_id = {d.segment_id: d for d in decisions}
    assert by_id["s0"].route == "system1_fast"
    assert by_id["s1"].route == "system1_fast"
    assert by_id["s2"].route == "system2_vlm"
    assert "foreshortened_posture" in by_id["s2"].reasons
    assert by_id["s3"].route == "system2_vlm"
    assert "mask_overlap_occlusion" in by_id["s3"].reasons
    assert summary["vlm_calls_saved_pct"] == pytest.approx(50.0)

    # Telemetry-grounded prompt embeds quantitative measurements
    prompt = build_telemetry_grounded_behavior_prompt(
        allowed_labels=["walking", "supported_rearing", "unsupported_rearing"],
        behavior_definitions={"walking": "Locomotion across floor"},
        telemetry=segs[2],
        scene_context="Open Field Test",
    )
    assert "95.0 px" in prompt
    assert "0.61x session median" in prompt

    # Recall-gated telemetry blocks sentinel distances & unmeasured speeds on tracker dropouts
    dropout_seg = SegmentTelemetry(
        "s_drop",
        100,
        129,
        "separated",
        1.0,
        min_inter_animal_dist_px=300.0,
        detection_recall=0.0,
    )
    d_drop, _ = route_segments_dual_system([dropout_seg])
    assert d_drop[0].route == "system2_vlm"
    assert "detection_dropout" in d_drop[0].reasons
    drop_prompt = build_telemetry_grounded_behavior_prompt(
        allowed_labels=["close_huddle", "separated"],
        behavior_definitions={"close_huddle": "Touching"},
        telemetry=dropout_seg,
    )
    assert "RECALL GATE TRIGGERED" in drop_prompt
    assert "300.0 px" not in drop_prompt
    assert "0.0 px/frame" not in drop_prompt

    # max_vlm_fraction=1.0 escalates all segments cleanly (including duplicate IDs)
    dup_segs = [
        SegmentTelemetry("dup", 0, 10, "walking", 0.99),
        SegmentTelemetry("dup", 11, 20, "walking", 0.99),
    ]
    d_all, s_all = route_segments_dual_system(dup_segs, max_vlm_fraction=1.0)
    assert s_all["system2_count"] == 2
    assert all(d.route == "system2_vlm" for d in d_all)

    # Agent tool execution
    tool = PerceptionRouterTool()
    rec_json = json.loads(
        asyncio.run(
            tool.execute(
                action="recommend",
                task_goal="ethogram",
                requires_environmental_context=True,
                requires_metric_kinematics=False,
                recording_minutes=5.0,
            )
        )
    )
    assert rec_json["plan"]["paradigm"] == PARADIGM_POSE_FREE_VLM

    route_json = json.loads(
        asyncio.run(
            tool.execute(
                action="route_segments",
                segments=[
                    {
                        "segment_id": "a",
                        "system1_label": "walking",
                        "system1_confidence": 0.95,
                    },
                    {
                        "segment_id": "b",
                        "system1_label": "grooming",
                        "system1_confidence": 0.55,
                    },
                ],
            )
        )
    )
    assert route_json["summary"]["system1_count"] == 1
    assert route_json["summary"]["system2_count"] == 1


def test_vlm_benchmark_kit_and_perception_router_lean_install_safe() -> None:
    code = """
import builtins
BLOCKED = {"torch", "cv2", "PIL", "numpy", "matplotlib", "scipy", "pandas", "openai", "google"}
real_import = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if str(name).split(".", 1)[0] in BLOCKED:
        raise ImportError(f"Blocked optional import: {name}")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
import annolid.services.vlm_benchmark_kit
import annolid.services.perception_router
from annolid.core.agent.tools import PerceptionRouterTool
assert PerceptionRouterTool().name == "perception_router"
print("LEAN_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "LEAN_OK" in proc.stdout


def test_workspace_vlm_research_bench_skill_manifest_present() -> None:
    skill_md = Path(".agents/skills/vlm-research-bench/SKILL.md")
    assert skill_md.is_file()
    text = skill_md.read_text(encoding="utf-8")
    assert "name: vlm-research-bench" in text
    assert "vlm_benchmark_kit" in text


def test_split_conformal_abstention_finite_sample_coverage_and_efficiency() -> None:
    from annolid.services.vlm_benchmark_kit import (
        calibrate_conformal_abstention,
        evaluate_group_conformal_abstention,
        split_conformal_quantile,
    )

    # Exact finite-sample quantile edge cases
    assert split_conformal_quantile([1.0, 2.0, 3.0, 4.0], alpha=0.50) == 3.0
    assert math.isinf(split_conformal_quantile([1.0, 2.0], alpha=0.10))

    # Well-separated uncertainty signal (errors have high thinking_tokens, correct low)
    groups: list[str] = []
    good_u: list[float] = []
    flat_u: list[float] = []
    ok: list[int] = []
    for g in range(10):
        for i in range(10):
            groups.append(f"mouse_{g}")
            is_err = i >= 8  # 20% error rate
            ok.append(0 if is_err else 1)
            good_u.append(2500.0 + 100.0 * i if is_err else 400.0 + 50.0 * i)
            flat_u.append(0.10)  # flat self_conf with ties!

    cal = calibrate_conformal_abstention(good_u, ok, alpha=0.10)
    assert cal["target_coverage"] == pytest.approx(0.90)
    assert 1000.0 < cal["accept_if_uncertainty_lt"] < 3600.0

    res_good = evaluate_group_conformal_abstention(
        groups=groups, uncertainties=good_u, is_correct=ok, n_classes=4, alphas=(0.10,)
    )["alpha_0.10"]
    res_flat = evaluate_group_conformal_abstention(
        groups=groups, uncertainties=flat_u, is_correct=ok, n_classes=4, alphas=(0.10,)
    )["alpha_0.10"]
    assert res_good["empirical_coverage_pct"] >= 90.0
    assert res_good["auto_accept_rate_pct"] >= 70.0
    assert res_good["auto_accept_rate_pct"] > res_flat["auto_accept_rate_pct"]
    assert res_good["avg_set_size"] < res_flat["avg_set_size"]


def test_conformal_nan_rational_smooth_inductive_and_mondrian() -> None:
    from annolid.services.vlm_benchmark_kit import (
        calibrate_conformal_abstention,
        evaluate_group_conformal_abstention,
        evaluate_mondrian_conformal_abstention,
        inductive_composite_ranks,
        inductive_rank_scores,
        split_conformal_quantile,
    )

    # 1. NaN rejection (prevents silent Timsort corruption)
    with pytest.raises(ValueError, match="NaN"):
        split_conformal_quantile([100.0, float("nan"), 1.0, 2.0], alpha=0.50)
    with pytest.raises(ValueError, match="NaN"):
        calibrate_conformal_abstention([0.2, float("nan"), 0.8], [1, 0, 0], alpha=0.10)
    with pytest.raises(ValueError, match="NaN"):
        inductive_rank_scores([1.0, float("nan")], [2.0])

    # 2. Exact rational ceiling avoids float64 overshoot: n=19, alpha=0.85 => ceil(20*0.15)=3
    assert split_conformal_quantile([float(i) for i in range(1, 20)], alpha=0.85) == 3.0

    # 3. Inductive rank scores are strictly independent of held-out evaluation values
    cal_r1, ev_r1 = inductive_rank_scores([10.0, 20.0, 30.0, 40.0], [5.0, 25.0])
    cal_r2, ev_r2 = inductive_rank_scores([10.0, 20.0, 30.0, 40.0], [500.0, 999.0])
    assert cal_r1 == cal_r2
    assert ev_r1 == [0.0, 0.5]
    assert ev_r2 == [1.0, 1.0]

    c_comp, e_comp = inductive_composite_ranks(
        {"a": ([1.0, 2.0, 3.0, 4.0], 0.5), "b": ([10.0, 20.0, 30.0, 40.0], 0.5)},
        {"a": [2.0, 5.0], "b": [10.0, 50.0]},
    )
    assert len(c_comp) == 4 and len(e_comp) == 2
    assert e_comp[1] == pytest.approx(1.0)

    # 4. Smooth tie-breaking recovers analytical ~50% auto-accept on flat tied uncertainty
    #    with 20% error rate at alpha=0.10, while preserving >=90% coverage
    groups = [f"g{g}" for g in range(10) for _ in range(10)]
    ok = [0 if i >= 8 else 1 for _ in range(10) for i in range(10)]
    flat_u = [0.10] * 100
    det = evaluate_group_conformal_abstention(
        groups=groups,
        uncertainties=flat_u,
        is_correct=ok,
        alphas=(0.10,),
        smooth_ties=False,
    )["alpha_0.10"]
    smo = evaluate_group_conformal_abstention(
        groups=groups,
        uncertainties=flat_u,
        is_correct=ok,
        alphas=(0.10,),
        smooth_ties=True,
    )["alpha_0.10"]
    assert det["auto_accept_rate_pct"] == 0.0
    assert 40.0 <= smo["auto_accept_rate_pct"] <= 55.0
    assert smo["empirical_coverage_pct"] >= 89.5

    # 5. Mondrian conformal eliminates cross-assay under-coverage under domain shift
    strata: list[str] = []
    m_groups: list[str] = []
    m_u: list[float] = []
    m_ok: list[int] = []
    # Hard domain: 40% error rate, high uncertainty scale (1000..3000)
    for g in range(6):
        for i in range(20):
            strata.append("hard_assay")
            m_groups.append(f"h{g}")
            is_err = i >= 12
            m_ok.append(0 if is_err else 1)
            m_u.append(2200.0 + 40.0 * i if is_err else 1100.0 + 30.0 * i)
    # Easy domain: 10% error rate, low uncertainty scale (200..900)
    for g in range(6):
        for i in range(20):
            strata.append("easy_assay")
            m_groups.append(f"e{g}")
            is_err = i >= 18
            m_ok.append(0 if is_err else 1)
            m_u.append(750.0 + 40.0 * i if is_err else 250.0 + 20.0 * i)

    mond = evaluate_mondrian_conformal_abstention(
        strata=strata,
        groups=m_groups,
        uncertainties=m_u,
        is_correct=m_ok,
        alphas=(0.10,),
    )
    assert (
        mond["per_stratum"]["hard_assay"]["alpha_0.10"]["empirical_coverage_pct"]
        >= 90.0
    )
    assert (
        mond["per_stratum"]["easy_assay"]["alpha_0.10"]["empirical_coverage_pct"]
        >= 90.0
    )
    assert mond["mondrian_pooled"]["alpha_0.10"]["empirical_coverage_pct"] >= 90.0
    assert mond["mondrian_pooled"]["alpha_0.10"]["max_stratum_under_coverage_pp"] == 0.0

    # 6. Inductive signal_components path inside LOGO evaluator
    comp_res = evaluate_group_conformal_abstention(
        groups=m_groups[:120],
        signal_components={"u1": (m_u[:120], 0.6), "u2": (m_u[:120], 0.4)},
        is_correct=m_ok[:120],
        alphas=(0.10,),
    )["alpha_0.10"]
    assert comp_res["empirical_coverage_pct"] >= 90.0

    # 7. coat_identical multi-animal kinematics routes to Q3 VOS even at low occlusion
    plan_ident = recommend_perception_representation(
        PerceptionTaskSpec(
            task_goal="kinematics",
            requires_metric_kinematics=True,
            requires_environmental_context=False,
            num_animals=3,
            occlusion_or_huddle_risk="low",
            coat_identical=True,
        )
    )
    assert plan_ident.quadrant == QUADRANT_Q3
    assert plan_ident.paradigm == PARADIGM_BODY_PART_REGIONS


def test_reusable_research_stats_helpers() -> None:
    from annolid.services.vlm_benchmark_kit import (
        compute_stratified_zscore_auroc,
        exact_mcnemar_test,
        monte_carlo_active_review_pvalue,
        round_half_up,
    )

    # 1. Deterministic round-half-up (unlike Python banker's rounding)
    assert round_half_up(90.65, 1) == 90.7
    assert round_half_up(90.75, 1) == 90.8
    assert round_half_up(1.25, 1) == 1.3

    # 2. Exact McNemar test (20 fixed vs 7 broken -> p = 0.01916...)
    a_ok = [1] * 20 + [0] * 7 + [1] * 100
    b_ok = [0] * 20 + [1] * 7 + [1] * 100
    mc = exact_mcnemar_test(a_ok, b_ok)
    assert mc["a_only_correct"] == 20
    assert mc["b_only_correct"] == 7
    assert mc["p_value"] == pytest.approx(0.019159, abs=1e-4)

    # 3. Within-stratum z-scored AUROC catches pure domain confounding!
    # Within each stratum uncertainty is constant (zero true discrimination: 0.5),
    # yet hard stratum has higher scale and more errors -> raw pooled AUROC > 0.5!
    strata = ["hard"] * 10 + ["easy"] * 10
    unc = [1000.0] * 10 + [100.0] * 10
    is_ok = [0] * 8 + [1] * 2 + [0] * 2 + [1] * 8
    z_res = compute_stratified_zscore_auroc(strata, unc, is_ok)
    assert z_res["raw_pooled_auroc"] > 0.75
    assert z_res["within_stratum_zscore_auroc"] == pytest.approx(0.5)
    assert z_res["confounding_delta_auroc"] > 0.25

    # 4. Monte Carlo active review p-value (beats 100/100 -> 1/101)
    mc_p = monte_carlo_active_review_pvalue(0.803, [0.74] * 100)
    assert mc_p["n_beaten"] == 100
    assert mc_p["p_mc"] == pytest.approx(1.0 / 101.0, abs=1e-5)
