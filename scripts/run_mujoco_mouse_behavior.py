#!/usr/bin/env python3
"""Run physically simulated *Mus musculus* neuroscience behavior tasks in MuJoCo.

Drives Annolid's articulated MuJoCo mouse digital twins (``agouti``, ``c57bl6``,
``balbc`` — optionally wearing Blender-exported anatomical ``.obj`` meshes) across
6 classic rodent neuroscience assays:
  - ``open_field``         (Open-Field Test: thigmotaxis, center exploration, rearing, grooming)
  - ``novel_object``       (Novel Object Recognition: familiar vs. novel sniffing & DI)
  - ``foraging``           (Multi-pellet olfactory foraging & reward consumption)
  - ``elevated_plus_maze`` (Elevated Plus Maze: closed vs. open arms & edge head-dipping)
  - ``t_maze``             (T-Maze spatial choice with VTE head-scanning & baited arm)
  - ``social_dyad``        (Two physically simulated mice: nose-to-nose, anogenital & follow)

Exports:
  - Split-view MP4 video (3D perspective + overhead tracking camera with live HUD)
  - Multi-frame contact sheet & representative keyframe PNGs
  - Annolid 14-keypoint 3D simulation NDJSON (``annolid-simulation-ndjson-v1``)
  - BORIS-compatible behavioral ethogram CSV
  - Quantitative neuroscience assay report JSON
  - Optional interactive ``mujoco.viewer`` session (``--viewer``)

Usage:
    .venv/bin/python scripts/run_mujoco_mouse_behavior.py \
        --task all --strain agouti --partner-strain c57bl6 \
        --duration 10 --render-video \
        --out-dir output/mujoco_mouse_behaviors
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import List

from annolid.simulation.mouse_mujoco import (
    SUPPORTED_MOUSE_STRAINS,
    MouseSpinalCPGController,
    compile_mouse_mj_model,
    require_mujoco,
    resolve_mouse_handles,
    step_mice_physics,
)
from annolid.simulation.mouse_mujoco_tasks import (
    MOUSE_TASK_DESCRIPTIONS,
    SUPPORTED_MOUSE_TASKS,
    MouseBehaviorTaskConfig,
    build_task_scene_spec,
    export_ethogram_boris_csv,
    export_task_annolid_ndjson,
    export_task_report_json,
    normalize_mouse_task,
    render_mouse_task_video,
    run_mouse_behavior_task,
)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run living Mus musculus neuroscience behavior tasks in MuJoCo."
    )
    parser.add_argument(
        "--task",
        default="open_field",
        help=f"Behavior task ({', '.join(SUPPORTED_MOUSE_TASKS)}, or 'all').",
    )
    parser.add_argument(
        "--strain",
        default="agouti",
        choices=list(SUPPORTED_MOUSE_STRAINS),
        help="Primary mouse strain preset.",
    )
    parser.add_argument(
        "--partner-strain",
        default="c57bl6",
        choices=list(SUPPORTED_MOUSE_STRAINS),
        help="Intruder mouse strain for social_dyad.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Simulation duration in seconds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--baited-arm",
        default="left",
        choices=("left", "right"),
        help="Rewarded goal arm for t_maze.",
    )
    parser.add_argument(
        "--mesh-dir",
        default="",
        help="Optional directory of Blender-exported mouse_*.obj meshes.",
    )
    parser.add_argument(
        "--out-dir",
        default="output/mujoco_mouse_behaviors",
        help="Output directory for videos, keyframes, NDJSON, BORIS CSV, and reports.",
    )
    parser.add_argument(
        "--render-video",
        action="store_true",
        help="Render split-screen MP4 video and keyframe PNGs via offscreen MuJoCo Renderer.",
    )
    parser.add_argument(
        "--camera",
        default="cam_iso",
        choices=("cam_iso", "cam_overhead", "cam_track", "cam_macro"),
        help="Primary 3D camera for video rendering.",
    )
    parser.add_argument(
        "--single-view",
        action="store_true",
        help="Render only the primary camera instead of side-by-side 3D + overhead split view.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Output video width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=640,
        help="Output video height in pixels.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=25,
        help="Video frames per second.",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch interactive MuJoCo passive GUI viewer for a single task.",
    )
    return parser.parse_args(argv)


def _run_interactive_viewer(cfg: MouseBehaviorTaskConfig) -> None:
    mujoco = require_mujoco()
    from mujoco import viewer as mj_viewer  # type: ignore

    from annolid.simulation.mouse_mujoco import extract_mouse_keypoints_3d
    from annolid.simulation.mouse_mujoco_tasks import (
        _ElevatedPlusMazePolicy,
        _ForagingPolicy,
        _NovelObjectPolicy,
        _OpenFieldPolicy,
        _SocialDyadPolicy,
        _TMazePolicy,
    )

    agents, xml, ctx = build_task_scene_spec(cfg)
    model = compile_mouse_mj_model(xml, agents)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    multi = len(agents) > 1
    handles = [resolve_mouse_handles(model, s, multi_agent=multi) for s in agents]
    controllers = [
        MouseSpinalCPGController(seed=cfg.seed + i * 31) for i in range(len(agents))
    ]
    task = normalize_mouse_task(cfg.task)
    policy = {
        "open_field": lambda: _OpenFieldPolicy(ctx, cfg.seed),
        "novel_object": lambda: _NovelObjectPolicy(ctx, cfg.seed),
        "foraging": lambda: _ForagingPolicy(ctx),
        "elevated_plus_maze": lambda: _ElevatedPlusMazePolicy(ctx),
        "t_maze": lambda: _TMazePolicy(ctx),
        "social_dyad": lambda: _SocialDyadPolicy(ctx),
    }[task]()

    dt = cfg.control_dt
    t_sec = 0.0
    print(f"[MouseMuJoCo] Launching interactive viewer for '{task}' ({cfg.strain})...")
    with mj_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running() and t_sec < cfg.duration_sec:
            t0 = time.perf_counter()
            poses = [c.read_pose(data, h) for c, h in zip(controllers, handles)]
            if task == "social_dyad":
                kps = [extract_mouse_keypoints_3d(data, h) for h in handles]
                cmds, _ = policy.step(poses, kps, t_sec, dt)
            elif task in ("foraging", "t_maze"):
                cmd0, _ = policy.step(poses[0], t_sec, dt, model, data)
                cmds = [cmd0]
            else:
                cmd0, _ = policy.step(poses[0], t_sec, dt)
                cmds = [cmd0]
            step_mice_physics(model, data, controllers, handles, cmds, control_dt=dt)
            viewer.sync()
            t_sec += dt
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir = (
        str(Path(args.mesh_dir).expanduser().resolve()) if args.mesh_dir else None
    )

    task_list = (
        list(SUPPORTED_MOUSE_TASKS)
        if str(args.task).strip().lower() == "all"
        else [normalize_mouse_task(args.task)]
    )

    if args.viewer:
        if len(task_list) != 1:
            raise ValueError("--viewer requires a single specific --task (not 'all').")
        cfg = MouseBehaviorTaskConfig(
            task=task_list[0],
            strain=args.strain,
            partner_strain=args.partner_strain,
            duration_sec=float(args.duration),
            seed=int(args.seed),
            mesh_dir=mesh_dir,
            partner_mesh_dir=mesh_dir,
            baited_arm=args.baited_arm,
        )
        _run_interactive_viewer(cfg)
        return 0

    summary: dict[str, dict[str, object]] = {}
    for task in task_list:
        cfg = MouseBehaviorTaskConfig(
            task=task,
            strain=args.strain,
            partner_strain=args.partner_strain,
            duration_sec=float(args.duration),
            seed=int(args.seed),
            mesh_dir=mesh_dir,
            partner_mesh_dir=mesh_dir,
            baited_arm=args.baited_arm,
        )
        print(
            f"[MouseMuJoCo] Running {task} ({args.strain}"
            f"{' + ' + args.partner_strain if task == 'social_dyad' else ''}, "
            f"{args.duration:.1f}s): {MOUSE_TASK_DESCRIPTIONS[task]}"
        )
        t0 = time.perf_counter()
        if args.render_video:
            vid_path = out_dir / "videos" / f"{task}_{args.strain}.mp4"
            kf_dir = out_dir / "keyframes"
            result, media_paths = render_mouse_task_video(
                cfg,
                out_video=vid_path,
                keyframe_dir=kf_dir,
                camera=args.camera,
                split_overhead=not args.single_view,
                width=int(args.width),
                height=int(args.height),
                fps=int(args.fps),
            )
        else:
            result = run_mouse_behavior_task(cfg)
            media_paths = []

        rep_path = export_task_report_json(
            result, out_dir / "reports" / f"{task}_{args.strain}_report.json"
        )
        csv_path = export_ethogram_boris_csv(
            result, out_dir / "ethograms" / f"{task}_{args.strain}_boris.csv"
        )
        ndjson_path = export_task_annolid_ndjson(
            result, out_dir / "tracks" / f"{task}_{args.strain}_annolid.ndjson"
        )
        xml_path = out_dir / "mjcf" / f"{task}_{args.strain}.xml"
        xml_path.parent.mkdir(parents=True, exist_ok=True)
        xml_path.write_text(result.xml, encoding="utf-8")

        elapsed = time.perf_counter() - t0
        print(
            f"  Done in {elapsed:.2f}s | dist={result.metrics['total_distance_m']:.2f}m | "
            f"bouts={result.metrics['n_ethogram_bouts']} | report={rep_path.name}"
        )
        summary[task] = {
            "metrics": result.metrics,
            "report": str(rep_path),
            "boris_csv": str(csv_path),
            "annolid_ndjson": str(ndjson_path),
            "mjcf_xml": str(xml_path),
            "media": [str(p) for p in media_paths],
        }

    summary_path = out_dir / "behavior_suite_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[MouseMuJoCo] Suite summary saved -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
