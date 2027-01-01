"""Tests for physically simulated *Mus musculus* MuJoCo digital twins & behavior tasks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from annolid.simulation import (
    MOUSE_ACTUATOR_NAMES,
    MOUSE_KEYPOINT_NAMES,
    SUPPORTED_MOUSE_STRAINS,
    SUPPORTED_MOUSE_TASKS,
    MouseAgentSpec,
    MouseBehaviorTaskConfig,
    MouseMotorCommand,
    MouseSpinalCPGController,
    SimulationRunRequest,
    build_mouse_mjcf,
    build_simulation_adapter,
    build_simulation_view_payload,
    export_ethogram_boris_csv,
    export_task_annolid_ndjson,
    export_task_report_json,
    generate_mouse_mujoco_mapping_template,
    normalize_mouse_strain,
    normalize_mouse_task,
    run_mouse_behavior_task,
    run_simulation_workflow,
    segment_ethogram_bouts,
)
from annolid.simulation.mouse_mujoco import (
    compile_mouse_mj_model,
    resolve_mouse_handles,
    step_mice_physics,
)
from annolid.simulation.types import Pose2DFrame, Pose3DFrame

mujoco = pytest.importorskip("mujoco")


def test_lean_install_import_does_not_eagerly_load_mujoco() -> None:
    """Importing annolid.simulation and mouse_mujoco modules must not eagerly import mujoco."""
    code = (
        "import sys; "
        "import annolid.simulation; "
        "import annolid.simulation.mouse_mujoco; "
        "import annolid.simulation.mouse_mujoco_tasks; "
        "import annolid.simulation.adapters.mouse_mujoco; "
        "assert 'mujoco' not in sys.modules, 'mujoco was imported eagerly!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_strain_and_task_normalization() -> None:
    assert normalize_mouse_strain("C57BL/6J") == "c57bl6"
    assert normalize_mouse_strain("albino") == "balbc"
    assert normalize_mouse_strain("wild-type") == "agouti"
    assert normalize_mouse_task("oft") == "open_field"
    assert normalize_mouse_task("NOR") == "novel_object"
    assert normalize_mouse_task("epm") == "elevated_plus_maze"
    assert normalize_mouse_task("t-maze") == "t_maze"
    assert normalize_mouse_task("two_mice") == "social_dyad"
    with pytest.raises(ValueError, match="Unsupported mouse MuJoCo task"):
        normalize_mouse_task("nonexistent_assay")


@pytest.mark.parametrize("strain", SUPPORTED_MOUSE_STRAINS)
def test_mjcf_compiles_and_steps_stably_all_strains(strain: str) -> None:
    spec = MouseAgentSpec(name="mouse", strain=strain)
    xml = build_mouse_mjcf([spec])
    model = compile_mouse_mj_model(xml, [spec])
    data = mujoco.MjData(model)
    assert model.nu == len(MOUSE_ACTUATOR_NAMES)
    assert 0.020 <= float(model.body_mass.sum()) <= 0.045

    handles = resolve_mouse_handles(model, spec, multi_agent=False)
    ctrl = MouseSpinalCPGController(seed=11)

    # Walk straight, turn, sniff, rear, and groom without NaNs or rolling over
    p0 = ctrl.read_pose(data, handles)["pos"].copy()
    for _ in range(40):
        pose = step_mice_physics(
            model,
            data,
            [ctrl],
            [handles],
            [MouseMotorCommand(mode="trot", target_speed_mps=0.18)],
            control_dt=0.02,
        )[0]
        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.qvel))
        assert abs(pose["roll"]) < 0.45

    dist = float(np.linalg.norm(pose["pos"][:2] - p0[:2]))
    assert dist > 0.04, f"Expected physical forward locomotion >4cm, got {dist:.4f}m"

    max_nose_z = 0.0
    for _ in range(35):
        pose = step_mice_physics(
            model,
            data,
            [ctrl],
            [handles],
            [MouseMotorCommand(mode="rear", rear_height=0.90)],
            control_dt=0.02,
        )[0]
        max_nose_z = max(max_nose_z, float(pose["nose_pos"][2]))
    assert max_nose_z > 0.050, (
        f"Expected upright rearing nose_z > 50mm, got {max_nose_z * 1000:.1f}mm"
    )


def test_open_field_task_behavior_and_exports(tmp_path: Path) -> None:
    cfg = MouseBehaviorTaskConfig(
        task="open_field", strain="agouti", duration_sec=8.0, seed=7
    )
    res = run_mouse_behavior_task(cfg)
    assert res.task == "open_field"
    assert len(res.frames) == 400
    assert res.metrics["total_distance_m"] > 0.35
    assert res.metrics["n_ethogram_bouts"] >= 2
    assert set(res.frames[0]["keypoints_3d"].keys()) == set(MOUSE_KEYPOINT_NAMES)

    # Verify atomic BORIS CSV, report JSON, and Annolid NDJSON exports
    boris_csv = export_ethogram_boris_csv(res, tmp_path / "open_field_boris.csv")
    report_json = export_task_report_json(res, tmp_path / "open_field_report.json")
    ndjson_path = export_task_annolid_ndjson(res, tmp_path / "open_field.ndjson")

    with boris_csv.open(encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][:4] == ["Observation id", "Subject", "Behavior", "Start (s)"]
    assert len(rows) == 1 + len(res.ethogram_bouts)

    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["metrics"]["task"] == "open_field"

    view_payload = build_simulation_view_payload(ndjson_path)
    assert view_payload["kind"] == "annolid-simulation-v1"
    assert len(view_payload["frames"]) == len(res.frames)


def test_foraging_task_collects_pellets() -> None:
    cfg = MouseBehaviorTaskConfig(
        task="foraging", strain="c57bl6", duration_sec=8.0, seed=7
    )
    res = run_mouse_behavior_task(cfg)
    assert res.metrics["total_pellets"] == 3
    assert res.metrics["pellets_collected"] >= 2
    assert res.metrics["first_pellet_latency_sec"] is not None


def test_novel_object_recognition_discriminates_novel() -> None:
    cfg = MouseBehaviorTaskConfig(
        task="novel_object", strain="balbc", duration_sec=9.0, seed=7
    )
    res = run_mouse_behavior_task(cfg)
    assert res.metrics["novel_investigation_sec"] > 0.5
    assert res.metrics["min_dist_novel_m"] < 0.06
    assert res.metrics["discrimination_index"] > 0.0


def test_elevated_plus_maze_stays_on_arms_and_head_dips() -> None:
    cfg = MouseBehaviorTaskConfig(
        task="elevated_plus_maze", strain="agouti", duration_sec=8.0, seed=7
    )
    res = run_mouse_behavior_task(cfg)
    assert res.metrics["stayed_on_maze"] is True
    assert res.metrics["open_arm_entries"] >= 1
    assert res.metrics["head_dip_bouts"] >= 1


@pytest.mark.parametrize("baited_arm", ["left", "right"])
def test_t_maze_vte_scan_and_correct_choice(baited_arm: str) -> None:
    cfg = MouseBehaviorTaskConfig(
        task="t_maze",
        strain="agouti",
        duration_sec=8.0,
        seed=7,
        baited_arm=baited_arm,
    )
    res = run_mouse_behavior_task(cfg)
    assert res.metrics["baited_arm"] == baited_arm
    assert res.metrics["vte_duration_sec"] >= 1.2
    assert res.metrics["chosen_arm"] == baited_arm
    assert res.metrics["correct_choice"] is True
    assert res.metrics["reward_collected"] is True


def test_social_dyad_simulates_two_interacting_mice() -> None:
    cfg = MouseBehaviorTaskConfig(
        task="social_dyad",
        strain="agouti",
        partner_strain="balbc",
        duration_sec=8.0,
        seed=7,
    )
    res = run_mouse_behavior_task(cfg)
    assert res.agents == ["resident", "intruder"]
    assert res.partner_strain == "balbc"
    assert res.metrics["nose_to_nose_sec"] > 0.5
    assert res.metrics["social_proximity_pct"] > 15.0
    assert "agents" in res.frames[0]
    assert set(res.frames[0]["agents"].keys()) == {"resident", "intruder"}


def test_mouse_mujoco_adapter_workflow_and_templates(tmp_path: Path) -> None:
    tpl = generate_mouse_mujoco_mapping_template(keypoints=MOUSE_KEYPOINT_NAMES)
    assert tpl.backend == "mouse_mujoco"
    assert tpl.keypoint_to_site["nose"] == "kp_nose"

    adapter = build_simulation_adapter("mouse_mujoco")
    adapter.configure({"strain": "c57bl6", "task": "foraging"})
    adapter.initialize()

    obs2d = [
        Pose2DFrame(
            frame_index=0,
            image_height=480,
            image_width=640,
            video_name="demo.mp4",
            timestamp_sec=0.0,
            points={
                "nose": (0.04, 0.0),
                "spine_mid": (0.0, 0.0),
                "tail_base": (-0.03, 0.0),
            },
        )
    ]
    fit2d = adapter.fit_2d(obs2d)
    assert len(fit2d.frames) == 1
    assert "kp_nose" in fit2d.frames[0].state["site_targets"]

    obs3d = [
        Pose3DFrame(
            frame_index=0,
            video_name="demo.mp4",
            timestamp_sec=0.0,
            points={
                "nose": (0.04, 0.0, 0.02),
                "spine_mid": (0.0, 0.0, 0.022),
                "tail_base": (-0.03, 0.0, 0.015),
            },
        )
    ]
    fit3d = adapter.fit_3d(obs3d)
    assert fit3d.frames[0].diagnostics["mode"] == "fit_3d"

    out_ndjson = tmp_path / "mouse_rollout.ndjson"
    written = run_simulation_workflow(
        SimulationRunRequest(
            backend="mouse_mujoco",
            out_ndjson=str(out_ndjson),
            rollout_steps=30,
            behavior="foraging",
            coat="agouti",
            seed=7,
        )
    )
    assert written.exists()
    payload = build_simulation_view_payload(written)
    assert len(payload["frames"]) == 30


def test_ethogram_bout_segmentation() -> None:
    bouts = segment_ethogram_bouts(
        ["walk", "walk", "sniff", "rear", "rear", "rear"], dt=0.1
    )
    assert len(bouts) == 3
    assert bouts[0]["behavior"] == "walk" and bouts[0]["duration_sec"] == pytest.approx(
        0.2
    )
    assert bouts[2]["behavior"] == "rear" and bouts[2]["duration_sec"] == pytest.approx(
        0.3
    )


def test_deformable_skin_compiles_with_synthetic_npz(tmp_path: Path) -> None:
    """Verify MjSpec deformable skin compilation works cleanly with any exported skin npz."""
    verts = np.array(
        [[0.0, 0.0, 0.01], [0.02, 0.0, 0.01], [0.01, 0.01, 0.01]], dtype=np.float32
    )
    texcoords = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    body_names = np.array(["pelvis", "thorax"])
    bind_pos = np.array([[0.0, 0.0, 0.0], [0.025, 0.0, 0.001]], dtype=np.float32)
    weights = np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]], dtype=np.float32)
    np.savez_compressed(
        str(tmp_path / "mouse_body_skin.npz"),
        verts=verts,
        texcoords=texcoords,
        faces=faces,
        body_names=body_names,
        bind_pos=bind_pos,
        weights=weights,
    )
    spec = MouseAgentSpec(name="mouse", strain="agouti", mesh_dir=str(tmp_path))
    xml = build_mouse_mjcf([spec])
    model = compile_mouse_mj_model(xml, [spec])
    assert model.nskin == 1
    assert model.nskinvert == 3
    assert len(SUPPORTED_MOUSE_TASKS) == 8


def test_whole_brain_controller_modes_in_behavior_tasks(tmp_path: Path) -> None:
    """Verify Allen whole-brain rate_ei, spiking_lif & dead-brain modes run cleanly."""
    res_rate = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="novel_object",
            strain="agouti",
            duration_sec=1.2,
            control_dt=0.04,
            seed=7,
            controller_mode="whole_brain_rate_ei",
        )
    )
    assert res_rate.metadata["controller_mode"] == "whole_brain_rate_ei"
    assert res_rate.metrics["dale_violations"] == 0
    assert res_rate.metrics["total_distance_m"] > 0.01
    assert "brain" in res_rate.frames[0]
    assert "SNr" in res_rate.frames[0]["brain"]["rates_top12"]

    res_lif = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="open_field",
            strain="agouti",
            duration_sec=0.8,
            control_dt=0.04,
            seed=7,
            controller_mode="whole_brain_spiking_lif",
        )
    )
    assert res_lif.metrics["dale_violations"] == 0
    assert res_lif.metrics["total_spikes"] > 1000

    res_dead = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="open_field",
            strain="agouti",
            duration_sec=0.8,
            control_dt=0.04,
            seed=7,
            controller_mode="whole_brain_dead_brain",
        )
    )
    assert res_dead.metrics["total_distance_m"] < 0.005

    ndjson_p = export_task_annolid_ndjson(res_rate, tmp_path / "wb_nor.ndjson")
    assert ndjson_p.is_file()
    first_row = ndjson_p.read_text(encoding="utf-8").splitlines()[0]
    assert "whole_brain_rate_ei" in first_row


@pytest.mark.parametrize("start_yaw", [0.0, 1.5707963, 3.1415926, -1.5707963])
def test_rear_to_turn_and_walk_transitions_stay_upright_all_headings(
    start_yaw: float,
) -> None:
    """Rapid rear -> turn/walk/groom transitions must stay upright at EVERY heading (including yaw=pi)."""
    spec = MouseAgentSpec(
        name="mouse",
        strain="agouti",
        start_pos=(0.0, 0.0, 0.0242),
        start_yaw=start_yaw,
    )
    xml = build_mouse_mjcf([spec], floor_size=(0.64, 0.64))
    model = compile_mouse_mj_model(xml, [spec])
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    handles = resolve_mouse_handles(model, spec, multi_agent=False)
    ctrl = MouseSpinalCPGController(seed=134)

    sequence = [
        (MouseMotorCommand(mode="rear", rear_height=0.88), 20),
        (
            MouseMotorCommand(mode="walk", target_speed_mps=0.06, turn_rate_rad_s=1.5),
            20,
        ),
        (MouseMotorCommand(mode="rear", rear_height=0.88), 20),
        (
            MouseMotorCommand(mode="trot", target_speed_mps=0.16, turn_rate_rad_s=-1.8),
            20,
        ),
        (MouseMotorCommand(mode="groom"), 15),
        (
            MouseMotorCommand(mode="walk", target_speed_mps=0.08, turn_rate_rad_s=1.4),
            15,
        ),
    ]
    max_abs_roll = 0.0
    for cmd, steps in sequence:
        for _ in range(steps):
            pose = step_mice_physics(
                model, data, [ctrl], [handles], [cmd], control_dt=0.02
            )[0]
            assert np.all(np.isfinite(data.qpos))
            assert np.all(np.isfinite(data.qvel))
            max_abs_roll = max(max_abs_roll, abs(float(pose["roll"])))
    assert max_abs_roll < 0.45, (
        f"Roll instability at start_yaw={start_yaw:.2f}: max_abs_roll={max_abs_roll:.3f} rad"
    )


def test_epm_rear_lifts_above_elevated_deck_and_tmaze_groom_label() -> None:
    """Rearing on an elevated deck must reference deck z, and T-Maze groom emits 'groom'."""
    from annolid.simulation.mouse_mujoco_tasks import _TMazePolicy

    policy = _TMazePolicy({"baited_arm": "left", "reward_xy": (-0.15, 0.14)})
    policy.phase = "reward"
    policy.choice_time = 2.0
    pose_dummy = {
        "pos": np.array([-0.15, 0.14, 0.024], dtype=np.float64),
        "nose_pos": np.array([-0.15, 0.19, 0.024], dtype=np.float64),
        "yaw": 1.57,
        "ranges": {"center": 0.16, "left": 0.16, "right": 0.16},
    }
    cmd, label = policy.step(pose_dummy, 5.0, 0.02, None, None)
    assert cmd.mode == "groom"
    assert label == "groom"

    # Elevated deck rearing test (deck_z = 0.14m, matching Elevated Plus Maze)
    deck_z = 0.14
    spec = MouseAgentSpec(
        name="mouse", strain="agouti", start_pos=(0.0, 0.0, deck_z + 0.0242)
    )
    arena_xml = (
        f'<geom name="elev_deck" type="box" pos="0 0 {deck_z - 0.008:.4f}" '
        'size="0.25 0.25 0.008" friction="1.0 0.005 0.0001"/>'
    )
    xml = build_mouse_mjcf([spec], floor_size=(0.60, 0.60), world_body_xml=arena_xml)
    model = compile_mouse_mj_model(xml, [spec])
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    handles = resolve_mouse_handles(model, spec, multi_agent=False)
    ctrl = MouseSpinalCPGController(seed=7)
    for _ in range(10):
        step_mice_physics(
            model,
            data,
            [ctrl],
            [handles],
            [MouseMotorCommand(mode="pause")],
            control_dt=0.02,
        )
    max_nose_above_deck = 0.0
    for _ in range(30):
        pose = step_mice_physics(
            model,
            data,
            [ctrl],
            [handles],
            [MouseMotorCommand(mode="rear", rear_height=0.88)],
            control_dt=0.02,
        )[0]
        max_nose_above_deck = max(
            max_nose_above_deck, float(pose["nose_pos"][2]) - deck_z
        )
        assert abs(float(pose["roll"])) < 0.45
    assert max_nose_above_deck > 0.048


def test_fpct_competition_and_tube_test_dominance_assays(tmp_path: Path) -> None:
    """Verify FPCT (1-DOF sliding block) & Tube Test MuJoCo dominance tasks (heuristic + whole-brain)."""
    from annolid.services.simulation_studio import summarize_key_assay_readout

    assert normalize_mouse_task("fpct") == "fpct_competition"
    assert normalize_mouse_task("food_competition") == "fpct_competition"
    assert normalize_mouse_task("tube") == "tube_test"
    assert normalize_mouse_task("dominance_tube") == "tube_test"

    # 1. FPCT Competition (heuristic, symmetric seeds 7 -> left, 8 -> right)
    fpct_left = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="fpct_competition",
            strain="agouti",
            partner_strain="c57bl6",
            duration_sec=2.4,
            control_dt=0.02,
            seed=7,
            controller_mode="heuristic",
        )
    )
    assert fpct_left.agents == ["contender_left", "contender_right"]
    assert fpct_left.partner_strain == "c57bl6"
    assert fpct_left.metrics["winner"] == "contender_left"
    assert fpct_left.metrics["block_displacement_x_m"] > 0.015
    assert fpct_left.metrics["pellet_harvested"] is True
    assert fpct_left.metrics["pellet_harvest_latency_sec"] is not None
    assert "movable_block_x_m" in fpct_left.frames[-1]
    assert max(abs(f["root_euler"][0]) for f in fpct_left.frames) < 0.45
    assert "Block" in summarize_key_assay_readout(fpct_left.metrics)

    fpct_right = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="fpct_competition",
            strain="agouti",
            partner_strain="balbc",
            duration_sec=2.4,
            control_dt=0.02,
            seed=8,
            controller_mode="heuristic",
        )
    )
    assert fpct_right.metrics["winner"] == "contender_right"
    assert fpct_right.metrics["block_displacement_x_m"] < -0.015
    assert fpct_right.metrics["pellet_harvested"] is True

    # 2. Tube Test (heuristic, symmetric seeds 7 -> left, 8 -> right)
    tube_left = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="tube_test",
            strain="agouti",
            partner_strain="c57bl6",
            duration_sec=2.2,
            control_dt=0.02,
            seed=7,
            controller_mode="heuristic",
        )
    )
    assert tube_left.agents == ["contender_left", "contender_right"]
    assert tube_left.metrics["winner"] == "contender_left"
    assert tube_left.metrics["first_contact_latency_sec"] is not None
    assert tube_left.metrics["push_bouts"] >= 1
    assert tube_left.metrics["retreat_bouts"] >= 1
    assert max(abs(f["root_euler"][0]) for f in tube_left.frames) < 0.45
    assert "Push bouts" in summarize_key_assay_readout(tube_left.metrics)

    tube_right = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="tube_test",
            strain="agouti",
            partner_strain="c57bl6",
            duration_sec=2.2,
            control_dt=0.02,
            seed=8,
            controller_mode="heuristic",
        )
    )
    assert tube_right.metrics["winner"] == "contender_right"

    # 3. Allen whole-brain rate_ei controller on both new tasks + NDJSON export
    for task_name in ("fpct_competition", "tube_test"):
        wb = run_mouse_behavior_task(
            MouseBehaviorTaskConfig(
                task=task_name,
                strain="agouti",
                partner_strain="c57bl6",
                duration_sec=1.0,
                control_dt=0.04,
                seed=7,
                controller_mode="whole_brain_rate_ei",
            )
        )
        assert wb.metrics["dale_violations"] == 0
        assert "brain" in wb.frames[0]
        ndjson_p = export_task_annolid_ndjson(wb, tmp_path / f"{task_name}_wb.ndjson")
        assert ndjson_p.is_file()
        assert task_name in ndjson_p.read_text(encoding="utf-8").splitlines()[0]


def test_mouse_mujoco_input_validation_adapter_dt_and_atlas_safety(
    tmp_path: Path,
) -> None:
    from annolid.simulation.adapters.identity import IdentitySimulationAdapter
    from annolid.simulation.adapters.mouse_mujoco import MouseMuJoCoAdapter
    from annolid.simulation.mouse_mujoco import MouseAgentSpec, build_mouse_mjcf
    from annolid.simulation.mouse_mujoco_atlas import _load_obj_mesh
    from annolid.simulation.mouse_mujoco_tasks import (
        MouseBehaviorTaskConfig,
        run_mouse_behavior_task,
    )
    from annolid.simulation.types import Pose2DFrame, Pose3DFrame

    # Invalid & duplicate agent names rejected before MJCF XML emission
    with pytest.raises(ValueError, match="Invalid mouse agent name"):
        build_mouse_mjcf([MouseAgentSpec(name='bad"name', strain="agouti")])
    with pytest.raises(ValueError, match="Duplicate mouse agent name"):
        build_mouse_mjcf(
            [
                MouseAgentSpec(name="mouse_a", strain="agouti"),
                MouseAgentSpec(name="mouse_a", strain="balbc"),
            ]
        )

    # Non-positive / non-finite task timings rejected clearly
    with pytest.raises(ValueError, match="duration_sec"):
        run_mouse_behavior_task(
            MouseBehaviorTaskConfig(task="open_field", duration_sec=0.0)
        )
    with pytest.raises(ValueError, match="control_dt"):
        run_mouse_behavior_task(
            MouseBehaviorTaskConfig(task="open_field", control_dt=-0.01)
        )

    # IdentitySimulationAdapter supports fit_3d cleanly
    id_adapter = IdentitySimulationAdapter()
    id_adapter.configure({"keypoint_to_site": {"nose": "kp_nose"}})
    id_res = id_adapter.fit_3d(
        [
            Pose3DFrame(
                frame_index=0,
                video_name="demo.mp4",
                timestamp_sec=0.0,
                points={"nose": (1.0, 2.0, 3.0)},
                scores={"nose": 1.0},
            )
        ]
    )
    assert id_res.frames[0].state["site_targets"]["kp_nose"] == [1.0, 2.0, 3.0]
    id_adapter.close()

    # MouseMuJoCoAdapter handles duplicate timestamps without 10,000x speed spike
    mj_adapter = MouseMuJoCoAdapter()
    mj_adapter.configure(
        {
            "keypoint_to_site": {"nose": "kp_nose", "spine_mid": "kp_spine_mid"},
            "dry_run": True,
        }
    )
    mj_res = mj_adapter.fit_2d(
        [
            Pose2DFrame(
                frame_index=0,
                image_height=480,
                image_width=640,
                video_name="demo.mp4",
                timestamp_sec=0.5,
                points={"nose": (0.05, 0.0), "spine_mid": (0.0, 0.0)},
                scores={"nose": 1.0, "spine_mid": 1.0},
            ),
            Pose2DFrame(
                frame_index=1,
                image_height=480,
                image_width=640,
                video_name="demo.mp4",
                timestamp_sec=0.5,
                points={"nose": (0.06, 0.0), "spine_mid": (0.01, 0.0)},
                scores={"nose": 1.0, "spine_mid": 1.0},
            ),
        ]
    )
    assert len(mj_res.frames) == 2
    assert mj_res.frames[1].diagnostics["estimated_speed_mps"] < 5.0

    # Relative negative OBJ face indices resolve cleanly
    obj_path = tmp_path / "tri.obj"
    obj_path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n", encoding="utf-8")
    verts, faces = _load_obj_mesh(obj_path)
    assert verts.shape == (3, 3)
    assert faces.tolist() == [[0, 1, 2]]
