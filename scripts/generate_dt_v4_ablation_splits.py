#!/usr/bin/env python3
"""Generate strictly controlled, pure-synthetic Digital Twin v4 ablation splits.

Renders four iso-budget (240-frame, ~450+ instance) synthetic splits with ZERO
real-video photometry or background pasting to de-confound ADTS and isolate
individual Digital Twin v4 components:
  1. ``dt_v4_homecage_uniform``: Pure-synthetic monochrome home-cage baseline
     uniformly allocated across the 7 ADTS candidate scenarios (de-confounded
     control for pure-synthetic ADTS).
  2. ``dt_v4_adts_pure_syn``: Pure-synthetic monochrome home-cage split driven
     by the fixed live ADTS diagnosis on unlabeled MARS (reading ``frame_index``
     + full-frame ``roi``/``frame_hw`` border proximity + ``min_frames_per_scenario=12``,
     ZERO real photometry or background compositing).
  3. ``dt_v4_core_cones``: Exact mirror of ``dt_v4_core`` with ``coat_mode='cones'``
     to isolate procedural surface-bound 3D Gaussian-splat pelage vs. classic cones.
  4. ``dt_v4_core_loco``: Exact mirror of ``dt_v4_core`` replacing articulated
     grooming/rearing/turning/huddle scenarios with locomotion-only ``arena_explore``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from annolid.sim2real import (
    SimDatasetConfig,
    build_adts_dataset_plan,
    summarize_adts_plan,
)
from annolid.utils.atomic_io import atomic_write_json

from generate_digital_twin_v4_datasets import (
    DEFAULT_OUT_ROOT,
    _render_spec_batches,
    _run_live_adts_diagnosis_on_unlabeled_mars,
    build_core_batches,
)

HOMECAGE_SCENARIOS: tuple[str, ...] = (
    "curled_groom",
    "face_wash_groom",
    "social_huddle",
    "bright_bedding_groom",
    "wall_rear_explore",
    "sharp_turn_pivot",
    "arena_explore",
)


def build_homecage_uniform_batches(frames_total: int = 240) -> list[dict[str, Any]]:
    """Pure-synthetic monochrome home-cage uniform control (0 real video info)."""
    total = max(1, int(frames_total))
    per, rem = divmod(total, len(HOMECAGE_SCENARIOS))
    batches: list[dict[str, Any]] = []
    for idx, sc in enumerate(HOMECAGE_SCENARIOS):
        n_f = per + (1 if idx < rem else 0)
        if n_f <= 0:
            continue
        batches.append(
            {
                "scenario": sc,
                "frames": n_f,
                "arena": "home_cage",
                "camera_view": (
                    "top-close"
                    if sc in {"bright_bedding_groom", "face_wash_groom"}
                    else "home-cage-top"
                ),
                "lighting": "calms_gray",
                "coat_pair": "default",
                "coat_mode": "gaussian",
                "headstage": "resident",
                "subjects": 2,
                "codec_artifact_prob": 0.25,
                "seed": 61001 + idx * 131,
            }
        )
    return batches


def build_adts_pure_syn_batches(
    split_dir: Path, frames_total: int = 240
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pure-synthetic fixed-ADTS allocation (0 real photometry/background)."""
    diag_info = _run_live_adts_diagnosis_on_unlabeled_mars(split_dir)
    diag = diag_info["diagnosis"]
    base_cfg = SimDatasetConfig(
        arena="home_cage",
        camera_view="home-cage-top",
        lighting="calms_gray",
        coat_pair="default",
        coat_mode="gaussian",
        headstage="resident",
        export_level="semantic_parts",
        pose_schema="calms7",
        seed=61001,
        match_example_photometry=False,
        composite_on_real_background=False,
        codec_artifact_prob=0.25,
    )
    plan = build_adts_dataset_plan(
        diag,
        base_cfg,
        total_frames=frames_total,
        diversity_floor=0.20,
        min_frames_per_scenario=12,
    )
    plan_summary = summarize_adts_plan(plan)
    atomic_write_json(split_dir / "adts_plan_pure_syn.json", plan_summary)
    print(f"[ADTS-PURE-SYN] Iso-budget plan: {plan_summary}", flush=True)

    batches: list[dict[str, Any]] = []
    for cfg in plan:
        sc = cfg.scenarios[0]
        batches.append(
            {
                "scenario": sc,
                "frames": int(cfg.frames_per_scenario),
                "arena": cfg.arena,
                "camera_view": (
                    "top-close"
                    if sc in {"bright_bedding_groom", "face_wash_groom"}
                    else cfg.camera_view
                ),
                "lighting": cfg.lighting,
                "coat_pair": cfg.coat_pair,
                "coat_mode": cfg.coat_mode,
                "headstage": "none" if cfg.coat_pair == "balbc_pair" else cfg.headstage,
                "subjects": int(cfg.mouse_subject_count or 2),
                "codec_artifact_prob": 0.25,
                "seed": int(cfg.seed),
            }
        )
    meta = {
        "tier": "DT-v4 Pure-Synthetic Fixed ADTS (0 Real Photometry/Background)",
        "adts_diagnosis": diag.to_dict(),
        "adts_plan": plan_summary,
    }
    return batches, meta


def build_core_cones_batches(frames_total: int = 240) -> list[dict[str, Any]]:
    """Exact mirror of dt_v4_core with coat_mode='cones'."""
    batches = build_core_batches(frames_total=frames_total)
    for b in batches:
        b["coat_mode"] = "cones"
    return batches


def build_core_loco_batches(frames_total: int = 240) -> list[dict[str, Any]]:
    """Exact mirror of dt_v4_core with locomotion-only arena_explore."""
    batches = build_core_batches(frames_total=frames_total)
    for b in batches:
        b["scenario"] = "arena_explore"
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=[
            "homecage_uniform",
            "adts_pure_syn",
            "core_cones",
            "core_loco",
        ],
        choices=[
            "homecage_uniform",
            "adts_pure_syn",
            "core_cones",
            "core_loco",
        ],
    )
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_root = args.out_root.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        split_dir = out_root / f"dt_v4_{split}"
        if (split_dir / "manifest.json").is_file() and not args.force:
            print(f"[SKIP] {split_dir} already exists.")
            continue
        if split == "homecage_uniform":
            batches = build_homecage_uniform_batches(args.frames)
            extra = {
                "tier": "DT-v4 Home-Cage Uniform Pure-Synthetic Control (0 Real Video Info)"
            }
            seed_off = 1100
        elif split == "adts_pure_syn":
            batches, extra = build_adts_pure_syn_batches(split_dir, args.frames)
            seed_off = 1200
        elif split == "core_cones":
            batches = build_core_cones_batches(args.frames)
            extra = {"tier": "DT-v4 Core Ablation: Classic Cones Pelage"}
            seed_off = 1300
        else:
            batches = build_core_loco_batches(args.frames)
            extra = {"tier": "DT-v4 Core Ablation: Locomotion-Only (arena_explore)"}
            seed_off = 1400

        _render_spec_batches(
            batches,
            split_dir,
            width=args.width,
            height=args.height,
            seed_offset=seed_off,
            split_name=f"dt_v4_{split}",
            extra_metadata=extra,
        )


if __name__ == "__main__":
    main()
