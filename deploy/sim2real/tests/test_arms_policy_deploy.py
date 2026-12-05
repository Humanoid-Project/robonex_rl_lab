import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from robonex_sdk_py.robot.joints import MOTOR_BY_ID

from test_policy_to_real_recording import run_full_deploy
from test_policy_to_real_timing import FakeSession, FakeSessionOptions, modules, read_csv

DATA = Path(__file__).resolve().parent / "data"
HANG_POSE = {
    "left_shoulder_pitch_joint": 0.087266,
    "left_shoulder_roll_joint": -0.174533,
    "left_elbow_joint": -1.396263,
    "right_shoulder_pitch_joint": -0.087266,
    "right_shoulder_roll_joint": 0.174533,
    "right_elbow_joint": 1.396263,
}
ARM_IDS = list(range(16, 26))
NECK_IDS = [26, 27]


def arms_manifest():
    data = json.loads((DATA / "policy_manifest_v5.json").read_text())
    arm = next(term for term in data["action_terms"] if term["name"] == "arm_pos")
    arm["offsets"] = [HANG_POSE.get(name, 0.0) for name in arm["joint_order"]]
    return data


def arms_contract():
    from robot_defs.contract import contract_from_dict

    return contract_from_dict(arms_manifest())


class ArmsSession(FakeSession):
    def __init__(self, path, sess_options=None, providers=None):
        super().__init__(path, sess_options, providers)
        self.weights = np.random.default_rng(7).normal(0.0, 0.05, size=(22, 385)).astype(np.float32)

    def get_inputs(self):
        return [SimpleNamespace(name="obs", shape=[1, 385])]

    def get_outputs(self):
        return [SimpleNamespace(name="actions", shape=[1, 22])]


@pytest.fixture
def arms_module(modules, monkeypatch):
    _, module = modules
    monkeypatch.setattr(module, "ort", SimpleNamespace(InferenceSession=ArmsSession, SessionOptions=FakeSessionOptions))
    return module


def test_arms_manifest_is_resolved_before_any_can_io(arms_module, tmp_path):
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"arms policy")
    data = arms_manifest()
    data["policy_sha256"] = hashlib.sha256(policy.read_bytes()).hexdigest()
    (tmp_path / "policy_manifest.json").write_text(json.dumps(data))
    contract = arms_module.resolve_contract(policy)
    assert [motor_id for _, motor_id in arms_module.joint_row_order(contract)][12:] == ARM_IDS
    assert arms_module.held_motor_ids(contract.robot_model, contract.motor_ids) == NECK_IDS


def test_held_motors_are_the_aux_motors_the_policy_does_not_drive(arms_module):
    assert arms_module.held_motor_ids("ver3") == ARM_IDS + NECK_IDS
    assert arms_module.held_motor_ids("ver3", list(range(1, 13)) + ARM_IDS) == NECK_IDS


def test_arms_policy_runs_on_fake_hardware(arms_module, monkeypatch, tmp_path, capsys):
    contract = arms_contract()
    run = run_full_deploy(arms_module, monkeypatch, tmp_path, contract=contract)
    out = capsys.readouterr().out
    assert run.error is None
    assert sorted(run.opened[0]) == list(range(1, 13)) + ARM_IDS + NECK_IDS
    assert f"held        : {NECK_IDS}" in out
    for motor_id in ARM_IDS:
        spec = MOTOR_BY_ID[motor_id]
        for phase in ("preflight", "enable", "approach", "policy_loop"):
            assert run.limits[phase][motor_id] == (spec.lower, spec.upper)
        assert run.limits["approach_command"][motor_id] == (spec.lower, spec.upper)
    arrays = np.load(run.path.with_name(run.path.stem + "_arrays.npz"))
    assert arrays["obs"].shape[1] == 385
    for key in ("raw_action", "policy_action", "targets", "commanded", "pos", "vel", "torque"):
        assert arrays[key].shape[1] == 22
    assert all(motor.stopped for motor in run.motors.values())


def test_arm_observation_is_relative_to_the_default_pose_not_the_offset(arms_module, monkeypatch, tmp_path, capsys):
    contract = arms_contract()
    run = run_full_deploy(arms_module, monkeypatch, tmp_path, contract=contract)
    capsys.readouterr()
    assert run.error is None
    first = run.observations[0]
    arm_pos_start = (12 + 12 + 3 + 3 + 3 + 2 + 22) * 5
    arm_rel = first[arm_pos_start:arm_pos_start + 10]
    arm_names = contract.term("arm_pos").joint_order
    hang = np.array([HANG_POSE.get(name, 0.0) for name in arm_names])
    assert arm_rel[arm_names.index("left_elbow_joint")] < -1.0
    assert np.allclose(arm_rel, hang, atol=0.1)


def test_arms_approach_to_the_hang_pose_before_policy_control(arms_module, monkeypatch, tmp_path, capsys):
    contract = arms_contract()
    run = run_full_deploy(arms_module, monkeypatch, tmp_path, contract=contract)
    capsys.readouterr()
    assert run.error is None
    phases = read_csv(run.path.with_name(run.path.stem + "_phases.csv"))
    last_default = [row for row in phases if row["phase"] == "default"][-1]
    names = dict(zip(contract.motor_ids, contract.joint_order))
    for motor_id in ARM_IDS:
        short = names[motor_id].replace("_joint", "")
        assert float(last_default[f"{short}.commanded"]) == pytest.approx(HANG_POSE.get(names[motor_id], 0.0), abs=1e-4)


@pytest.mark.parametrize("terms", [
    ["joint_pos_rel:12x5", "joint_vel_rel:12x5", "imu_ang_vel:4x5", "projected_gravity:2x5",
     "velocity_commands:3x5", "gait_phase:2x5", "last_action:12x5"],
    ["joint_pos_rel:12x5", "joint_vel_rel:12x5", "imu_ang_vel:3x5", "projected_gravity:3x5",
     "velocity_commands:3x5", "gait_phase:3x5", "last_action:11x5"],
    ["joint_pos_rel:12x5", "joint_vel_rel:12x5", "imu_ang_vel:3x5", "imu_ang_vel:3x5",
     "velocity_commands:3x5", "gait_phase:2x5", "last_action:12x5"],
])
def test_schema_4_observation_term_sizes_are_pinned(terms):
    from robot_defs.runtime import ObservationHistory
    from test_policy_to_real_timing import make_contract

    contract = make_contract()
    bad = SimpleNamespace(observation_terms=terms, observation_size=235, term_slices=contract.term_slices)
    with pytest.raises(ValueError):
        ObservationHistory.from_contract(bad)


def test_arm_approach_tolerance_is_wider_than_the_legs(arms_module):
    settings = arms_module.SETTINGS
    assert settings.arm_approach_tolerance_deg > settings.approach_tolerance_deg
    motors = {1: SimpleNamespace(last_position=0.0 + math.radians(1.5)),
              17: SimpleNamespace(last_position=-0.174533 + math.radians(1.5))}
    commander = arms_module.TargetCommander.__new__(arms_module.TargetCommander)
    commander.motors = motors
    commander.commands = {1: 0.0, 17: -0.174533}
    commander.velocities = {1: 0.0, 17: 0.0}
    tolerance = {1: math.radians(settings.approach_tolerance_deg), 17: math.radians(settings.arm_approach_tolerance_deg)}
    assert not commander.at_rest({1: 0.0, 17: -0.174533}, tolerance)
    assert commander.at_rest({17: -0.174533}, tolerance)


def test_approach_tolerance_option_never_narrows_the_arms(arms_module, monkeypatch, tmp_path):
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"")
    monkeypatch.setattr(arms_module, "run_logged", lambda args, command_source=None: 0)
    original = arms_module.SETTINGS
    try:
        for value, legs, arms in ((5.0, 5.0, 5.0), (1.5, 1.5, 2.0)):
            arms_module.SETTINGS = original
            arms_module.main(["--policy", str(policy), "--approach-tolerance-deg", str(value)])
            assert arms_module.SETTINGS.approach_tolerance_deg == legs
            assert arms_module.SETTINGS.arm_approach_tolerance_deg == arms
    finally:
        arms_module.SETTINGS = original


def test_read_only_preview_reads_every_policy_motor(arms_module):
    ids = tuple(range(1, 13)) + tuple(range(16, 26))
    source = arms_module.ReadOnlyJointSource(arms_module.SETTINGS, [], ids)
    read = sorted(motor_id for reader in source.readers for motor_id in reader.motor_ids)
    assert read == sorted(ids)
    legs = arms_module.ReadOnlyJointSource(arms_module.SETTINGS, [])
    assert sorted(motor_id for reader in legs.readers for motor_id in reader.motor_ids) == list(range(1, 13))


def test_24_sequential_enables_do_not_trip_the_first_motor_feedback_age(arms_module, monkeypatch, tmp_path, capsys):
    run = run_full_deploy(arms_module, monkeypatch, tmp_path, contract=arms_contract(), enable_latency=0.0056)
    capsys.readouterr()
    assert run.error is None
    assert "enable" in run.events


def test_without_the_refresh_the_first_motor_feedback_ages_out(arms_module, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(arms_module, "refresh_feedback", lambda *args, **kwargs: None)
    run = run_full_deploy(arms_module, monkeypatch, tmp_path, contract=arms_contract(), enable_latency=0.0056)
    capsys.readouterr()
    assert run.error is not None and "ID 1 feedback timeout" in str(run.error)
