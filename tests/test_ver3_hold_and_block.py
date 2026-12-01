import builtins
import sys
from dataclasses import replace

import can
import numpy as np
import pytest

import bench
import mujoco_to_real
import real_to_mujoco
import robonex_can
import safety
from robonex_common.models import robot_model
from robonex_common.policy import PolicyContract, action_normalization
from robonex_common.protocol import COMM_STOP, parse_arbitration_id
from test_policy_to_real_recording import run_full_deploy
from test_policy_to_real_timing import make_contract, modules

AUX_IDS = list(range(16, 28))


def make_ver3_contract():
    base = make_contract()
    model = robot_model("ver3")
    order = list(model.policy_joint_order)
    offsets, scales, clips = action_normalization(model="ver3")
    roll = model.foot_roll
    data = {name: getattr(base, name) for name in (
        "schema_version", "policy_file", "policy_sha256", "description_sha256", "common_sha256", "training_sha256",
        "observation_terms", "runner_action_clip", "observation_size", "action_size", "policy_hz",
        "description_commit", "common_commit", "training_commit")}
    data.update({
        "task": "RoboNex-Walking-V3-v0",
        "description_model": "ver3/mujoco/robot/full/scene.xml",
        "joint_order": order,
        "action_offsets": [offsets[name] for name in order],
        "action_scales": [scales[name] for name in order],
        "target_clips": [list(clips[name]) for name in order],
        "robot_model": "ver3",
        "foot_roll_limit": roll.limit,
        "foot_roll_coeffs": list(roll.coeffs),
        "foot_roll_pairs": [list(pair) for pair in roll.pairs],
    })
    data["observation_terms"] = list(data["observation_terms"])
    return PolicyContract.from_dict(data)


def test_held_sets_per_model(modules):
    _, ptr = modules
    assert ptr.held_motor_ids("ver3") == AUX_IDS
    assert ptr.held_motor_ids("ver2_edu") == [27]
    assert ptr.always_holds("ver3") and not ptr.always_holds("ver2_edu")


def test_ver3_run_is_refused_before_can_while_17_and_22_are_blocked(modules, monkeypatch, tmp_path):
    _, ptr = modules
    run = run_full_deploy(ptr, monkeypatch, tmp_path, contract=make_ver3_contract())
    assert run.error is not None
    text = str(run.error)
    assert "17 left shoulder roll (RS10P)" in text and "22 right shoulder roll (RS10P)" in text
    assert "kp/kd decode range is unresolved" in text and "only stop and parameter-read frames" in text
    assert run.opened == [] and run.control_log == []


def test_ver3_with_zero_head_is_refused(modules, monkeypatch, tmp_path):
    _, ptr = modules
    monkeypatch.setattr(ptr, "SETTINGS", replace(ptr.SETTINGS, hold_head=True))
    run = run_full_deploy(ptr, monkeypatch, tmp_path, contract=make_ver3_contract())
    assert run.error is not None and "run without --zero-head" in str(run.error)
    assert run.opened == []


def test_ver3_with_the_block_lifted_holds_all_twelve_at_zero_after_the_legs(modules, monkeypatch, tmp_path):
    _, ptr = modules
    monkeypatch.setattr(robonex_can, "BLOCKED_MOTOR_IDS", {})
    contract = make_ver3_contract()
    run = run_full_deploy(ptr, monkeypatch, tmp_path, contract=contract)
    assert run.error is None
    legs = [mid for _, mid in ptr.joint_row_order(contract)]
    assert run.opened[0] == legs + AUX_IDS
    kp, kd = ptr.resolve_gains(1.0)
    assert (kp[16], kd[16]) == (40.0, 2.0) and (kp[20], kd[20]) == (10.0, 0.5) and (kp[27], kd[27]) == (20.0, 1.0)
    for mid in AUX_IDS:
        held = [frame for frame in run.control_log if frame[0] == mid and frame[3] > 0.0]
        assert held and held[-1][1] == 0.0
        assert (held[-1][3], held[-1][4]) == (kp[mid], kd[mid])
        assert run.motors[mid].stopped
    first_tick = [frame[0] for frame in run.control_log[:len(legs) + len(AUX_IDS)]]
    assert first_tick == legs + AUX_IDS
    assert run.limits["preflight"][16] == robonex_can.JOINT_LIMITS_RAD[16]
    import csv
    with open(run.path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and "left_elbow.pos" in rows[0] and "neck_pitch.commanded" in rows[0]
    assert all(f"{name}.torque" in rows[0] for name in ("left_shoulder_pitch", "right_wrist_roll", "neck_yaw"))
    assert any(row["left_elbow.pos"] not in ("", None) for row in rows)
    assert float(rows[-1]["left_elbow.commanded"]) == 0.0
    assert list(rows[0])[-1] == "stop_reason"


def test_ver3_without_placeholder_consent_is_refused(modules, monkeypatch, tmp_path):
    _, ptr = modules
    monkeypatch.setattr(robonex_can, "BLOCKED_MOTOR_IDS", {})
    run = run_full_deploy(ptr, monkeypatch, tmp_path, contract=make_ver3_contract(), allow_placeholder_limits=False)
    assert run.error is not None and "placeholder limits" in str(run.error) and run.opened == []


def test_stop_idle_motors_sends_stop_frames_to_17_and_22_too():
    sender = can.Bus(channel="block_idle_virtual", interface="virtual")
    listener = can.Bus(channel="block_idle_virtual", interface="virtual")
    try:
        channel = robonex_can.MOTOR_BY_ID[17].channel
        stopped = robonex_can.stop_idle_motors({channel: sender, robonex_can.MOTOR_BY_ID[22].channel: sender}, [])
        seen = set()
        while True:
            message = listener.recv(timeout=0.05)
            if message is None:
                break
            comm, _, motor_id = parse_arbitration_id(message.arbitration_id)
            assert comm == COMM_STOP
            seen.add(motor_id)
    finally:
        sender.shutdown()
        listener.shutdown()
    assert {17, 22} <= set(stopped) and {17, 22} <= seen


def test_real_to_mujoco_may_read_and_stop_the_rs10p_motors():
    _, problems = real_to_mujoco.validate_args(type("A", (), {"motor_ids": [1, 17, 22]})())
    assert not problems


@pytest.mark.parametrize("consent", [False, True])
def test_mujoco_to_real_refuses_a_blocked_motor_before_can(consent, tmp_path, monkeypatch, capsys):
    identity = tmp_path / "robot_model"
    identity.write_text("ver2\n")
    monkeypatch.setenv(bench.ROBOT_IDENTITY_ENV, str(identity))
    args = mujoco_to_real.parse_args(["--motor-id", "1", "17"] + (["--allow-placeholder-limits"] if consent else []))
    monkeypatch.setattr(mujoco_to_real, "parse_args", lambda argv=None: args)

    def never(*_a, **_k):
        raise AssertionError("CAN must not be touched")

    monkeypatch.setattr(mujoco_to_real, "check_foreign_traffic", never)
    monkeypatch.setattr(mujoco_to_real, "open_checked", never)
    monkeypatch.setattr(mujoco_to_real, "LocalViewer", never)
    assert mujoco_to_real.main([]) == 1
    assert "17 left shoulder roll (RS10P)" in capsys.readouterr().out


def test_identity_accepts_ver3_and_refuses_crossed_models(tmp_path):
    path = tmp_path / "robot_model"
    path.write_text("ver3\n")
    safety.require_robot_model("ver3", path)
    with pytest.raises(RuntimeError, match="this run is for ver2_edu"):
        safety.require_robot_model("ver2_edu", path)
    path.write_text("ver2\n")
    with pytest.raises(RuntimeError, match="this run is for ver3"):
        safety.require_robot_model("ver3", path)


def test_mujoco_to_real_dry_run_names_the_block_and_the_missing_consent(tmp_path, monkeypatch, capsys):
    identity = tmp_path / "robot_model"
    identity.write_text("ver2\n")
    monkeypatch.setenv(bench.ROBOT_IDENTITY_ENV, str(identity))
    assert mujoco_to_real.main(["--motor-id", "1", "16", "17", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "A real run would stop before enabling" in out
    assert "17 left shoulder roll (RS10P)" in out and "pass --allow-placeholder-limits" in out


def test_ver3_identity_bench_dry_run_on_the_ver3_fixed_scene(tmp_path, monkeypatch, capsys):
    identity = tmp_path / "robot_model"
    identity.write_text("ver3\n")
    monkeypatch.setenv(bench.ROBOT_IDENTITY_ENV, str(identity))
    assert bench.resolve_variant()[0] == "ver3"
    assert set(bench.VARIANT_IDS["ver3"]) == set(range(1, 13)) | set(AUX_IDS)
    assert bench.resolve_motor_ids(["left_elbow", "right_wrist_roll"], "ver3") == [19, 25]
    assert mujoco_to_real.main(["--motor-id", "legs", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "Robot       : ver3" in out and "Leg limits  : ver3 profile" in out
    assert "scene_full.xml" in out or "scene_fixed.xml" in out
    assert "Would enable ID 1–12" in out


def test_ver3_fixed_scene_maps_every_motor_to_its_ver3_actuator():
    path = safety.fixed_model_path("ver3")
    _, model, actuators = safety.load_fixed_model(path, bench.VARIANT_IDS["ver3"], "ver3")
    assert sorted(actuators) == sorted(bench.VARIANT_IDS["ver3"])
    import mujoco
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuators[20]) == "left_wrist_roll"
    assert safety.verify_model_limits(model, actuators, list(range(1, 13)), "ver3").name == "ver3"
    arms = [mid for mid in bench.VARIANT_IDS["ver3"] if mid > 12]
    ranges = {mid: tuple(float(v) for v in model.actuator_ctrlrange[actuators[mid]]) for mid in arms}
    if all(np.allclose(ranges[mid], robonex_can.JOINT_LIMITS_RAD[mid], atol=5e-6) for mid in arms):
        assert safety.verify_model_limits(model, actuators, bench.VARIANT_IDS["ver3"], "ver3").name == "ver3"
    else:
        with pytest.raises(RuntimeError, match="Use matching source and generated models"):
            safety.verify_model_limits(model, actuators, bench.VARIANT_IDS["ver3"], "ver3")


@pytest.mark.parametrize("variant", ["ver2", "ver3"])
def test_bench_scene_sliders_are_joint_angles_even_on_a_torque_motor_scene(variant):
    import mujoco
    import mujoco_bridge

    path = safety.fixed_model_path(variant)
    raw = mujoco.MjModel.from_xml_path(str(path))
    kinds = {mujoco_bridge.actuator_kind(raw, aid) for aid in range(raw.nu)}
    assert kinds <= {mujoco_bridge.MOTOR, mujoco_bridge.POSITION}
    _, model, actuators = safety.load_fixed_model(path, bench.VARIANT_IDS[variant], variant)
    for aid in range(model.nu):
        assert mujoco_bridge.actuator_kind(model, aid) == mujoco_bridge.POSITION
        assert tuple(model.actuator_ctrlrange[aid]) == pytest.approx(mujoco_bridge.joint_range(model, aid))
        assert np.max(np.abs(model.actuator_ctrlrange[aid])) <= np.pi
    kp, kd = mujoco_bridge.servo_gains(model, actuators[4])
    assert (kp, kd) == (150.0, 4.0)
