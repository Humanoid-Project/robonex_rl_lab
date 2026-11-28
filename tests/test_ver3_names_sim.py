import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import robonex_can
import safety
from robonex_common.models import robot_model
from robonex_common.policy import PolicyContract
from test_policy_to_real_timing import POLICY_TO_REAL, load_module, make_contract

ROOT = Path(__file__).resolve().parents[1]
VER3_POLICY = ROOT / "policies" / "2026-11-28_WA4s44E_v3full_w197_2k_c270_iter1999"
VER2_POLICY_IDS = [1, 7, 2, 8, 3, 9, 4, 10, 6, 5, 12, 11]
VER2_ROLL_PAIRS = [(5, 6, 1.0), (11, 12, -1.0)]


def ver3_contract():
    path = VER3_POLICY / "policy_manifest.json"
    if not path.is_file():
        pytest.skip(f"ver3 candidate manifest not present: {path}")
    return PolicyContract.from_dict(json.loads(path.read_text()))


@pytest.fixture(scope="module")
def ptr():
    return load_module("policy_to_real_ver3_names", POLICY_TO_REAL)


def test_ver2_policy_ids_match_the_frozen_baseline(ptr):
    contract = make_contract()
    assert [mid for _, mid in ptr.joint_row_order(contract)] == VER2_POLICY_IDS
    assert ptr.joint_row_order(contract)[0] == ("l_hip_yaw_joint", 1)


def test_ver3_contract_gives_the_same_ids_and_leg_gains(ptr):
    contract = ver3_contract()
    rows = ptr.joint_row_order(contract)
    assert [mid for _, mid in rows] == VER2_POLICY_IDS
    assert rows[0] == ("left_hip_yaw_joint", 1)
    kp, kd = ptr.resolve_gains(1.0)
    v3 = robot_model("ver3").names_by_id
    from robonex_common.actuators import control_gains
    gains = control_gains("ver3")
    assert all((kp[mid], kd[mid]) == gains[v3[mid]] for mid in VER2_POLICY_IDS)


def test_roll_pairs_follow_each_model():
    for name in ("ver2_edu", "ver2", "ver3"):
        assert safety.roll_pairs_for(robot_model(name), list(range(1, 13))) == VER2_ROLL_PAIRS


def test_name_maps_per_model():
    assert robonex_can.joint_names_by_id("ver3")[20] == "left_wrist_roll_joint"
    assert robonex_can.joint_names_by_id("ver2_edu")[20] == "l_wrist_yaw_joint"
    assert robonex_can.motor_ids_by_name("ver3")["neck_pitch_joint"] == 27
    assert robonex_can.actuator_names_by_id("ver3")[1] == "left_hip_yaw"
    assert robonex_can.actuator_names_by_id("ver2_edu")[1] == robonex_can.MOTOR_ACTUATORS[1]


def test_held_lines_use_the_run_model_names(ptr):
    contract = ver3_contract()
    motors = {20: SimpleNamespace(last_position=math.radians(2.0), last_velocity=0.0, last_torque=0.1, last_temp=30.0)}
    lines = ptr.format_held_lines(contract, motors, {20: 0.0})
    assert len(lines) == 1 and "left_wrist_roll_joint" in lines[0] and "l_wrist" not in lines[0]


def _load_sim():
    spec = importlib.util.spec_from_file_location("isaac_to_mujoco_ver3", ROOT / "scripts/sim_to_sim/isaac_to_mujoco.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _description_root():
    root = Path(os.environ.get("ROBONEX_DESCRIPTION_ROOT", ROOT.parent / "robonex-description"))
    if not (root / "ver3/mujoco/robot/full/scene.xml").is_file():
        pytest.skip(f"robonex-description ver3 full scene not found under {root}")
    return root


def test_ver3_full_scene_adapter_drives_12_and_holds_12_at_zero():
    import mujoco

    contract = ver3_contract()
    root = _description_root()
    sim = _load_sim()
    model = mujoco.MjModel.from_xml_path(str(root / contract.description_model))
    adapter = sim.PolicyAdapter(model, VER3_POLICY / "policy.onnx", contract)
    assert model.nu == 24
    assert len(adapter.actuator_ids) == 12 and len(adapter.hold_actuator_ids) == 12
    assert set(adapter.actuator_ids.tolist()) | set(adapter.hold_actuator_ids.tolist()) == set(range(24))
    assert np.all(adapter.hold_targets == 0.0)
    assert "neck_pitch_joint" in adapter.hold_names and "left_elbow_joint" in adapter.hold_names
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, adapter.home_keyframe_id)
    data.ctrl[adapter.hold_actuator_ids] = 0.5
    adapter.apply(data, contract.runner_action_clip)
    assert np.all(data.ctrl[adapter.hold_actuator_ids] == 0.0)
    applied = sim.apply_joint_friction(model, adapter, {"rs02": 0.14, "rs03": 0.47})
    assert applied["left_hip_yaw_joint"] == 0.14 and applied["left_knee_pitch_joint"] == 0.47


def test_ver3_adapter_refuses_held_gains_that_differ_from_common():
    import mujoco

    contract = ver3_contract()
    root = _description_root()
    sim = _load_sim()
    model = mujoco.MjModel.from_xml_path(str(root / contract.description_model))
    elbow = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_elbow")
    model.actuator_gainprm[elbow, 0] = 80.0
    with pytest.raises(RuntimeError, match="left_elbow_joint"):
        sim.PolicyAdapter(model, VER3_POLICY / "policy.onnx", contract)


def test_scenario_metrics_read_ver3_columns(tmp_path):
    spec = importlib.util.spec_from_file_location("scenario_metrics_ver3", ROOT / "scripts/analysis/scenario_metrics.py")
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    n = 200
    t = np.arange(n) * 0.02
    columns = {"t_s": t, "cmd_vx": np.zeros(n), "cmd_vy": np.zeros(n), "cmd_wz": np.zeros(n),
               "gyro_x": np.zeros(n), "gyro_y": np.zeros(n), "gyro_z": np.zeros(n),
               "gravity_x": np.zeros(n), "gravity_y": np.zeros(n), "gravity_z": -np.ones(n)}
    for joint in metrics.JOINTS:
        name = metrics.joint_column({}, joint)
        long = {"l_": "left_", "r_": "right_"}[joint[:2]] + joint[2:]
        columns[f"{long}.pos"] = np.zeros(n)
        columns[f"{long}.target"] = np.full(n, math.radians(1.0))
        columns[f"{long}.torque"] = np.ones(n)
        assert name == joint
    for joint in metrics.JOINTS:
        assert metrics.joint_column(columns, joint).startswith(("left_", "right_"))
    out = metrics.segment_metrics(columns, "sim", np.arange(n))
    assert len(out["tracking_rms_deg"]) == 12 and len(out["torque"]) == 12
    assert out["tracking_rms_deg"]["left_hip_yaw"] == pytest.approx(1.0)
