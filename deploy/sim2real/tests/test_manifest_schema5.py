import copy
import json
from pathlib import Path

import pytest
import robonex_sdk_py
from robonex_sdk_py.robot.joints import ALL_MOTORS
from robonex_sdk_py.safety.limits import DEFAULT_LIMIT_MARGIN_RAD, joint_limit_for

from manifest_v4 import fixture as fixture_v4
from robot_defs import contract as contract_module
from robot_defs.contract import (
    ACTION_TERM_FIELDS,
    HELD_JOINT_FIELDS,
    SCHEMA5_REQUIRED,
    PolicyContract,
    PolicyContractV5,
    contract_from_dict,
    load_contract,
)

DATA = Path(__file__).resolve().parent / "data"
SPEC = Path(__file__).resolve().parents[1] / "robot_defs" / "manifest_schema5.json"
SDK_HAS_WRIST_ROLL = any(motor.hardware_name == "left_wrist_roll" for motor in ALL_MOTORS)


@pytest.fixture(autouse=True)
def sdk_wrist_name(monkeypatch):
    if SDK_HAS_WRIST_ROLL:
        return
    original = contract_module.sdk_motor_ids

    def renamed(joint_order):
        return original([name.replace("wrist_roll", "wrist_yaw") for name in joint_order])

    monkeypatch.setattr(contract_module, "sdk_motor_ids", renamed)


def fixture():
    return json.loads((DATA / "policy_manifest_v5.json").read_text())


def spec():
    return json.loads(SPEC.read_text())


def term(data, name):
    return next(entry for entry in data["action_terms"] if entry["name"] == name)


def refused(data, match):
    with pytest.raises(ValueError, match=match):
        PolicyContractV5.from_dict(data)


def test_fixture_loads_and_round_trips():
    data = fixture()
    contract = PolicyContractV5.from_dict(data)
    assert contract.schema_version == 5
    assert contract.action_size == 22
    assert [entry.name for entry in contract.action_terms] == ["joint_pos", "arm_pos"]
    assert contract.held_joints.motor_ids == (26, 27)
    assert contract.to_dict() == data
    assert list(contract.to_dict()) == list(data)
    assert list(contract.to_dict()["action_terms"][1]) == list(data["action_terms"][1])


def test_spec_matches_the_reader():
    schema = spec()
    assert schema["properties"]["schema_version"] == {"const": 5}
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(SCHEMA5_REQUIRED) == set(schema["properties"])
    assert set(fixture()) == set(SCHEMA5_REQUIRED)
    action_term = schema["$defs"]["action_term"]
    assert set(action_term["required"]) == set(ACTION_TERM_FIELDS) == set(action_term["properties"])
    held = schema["properties"]["held_joints"]
    assert set(held["required"]) == set(HELD_JOINT_FIELDS) == set(held["properties"])


def test_load_contract_dispatches_on_schema(tmp_path):
    path_v5 = tmp_path / "v5.json"
    path_v5.write_text(json.dumps(fixture()))
    assert isinstance(load_contract(path_v5), PolicyContractV5)
    assert isinstance(contract_from_dict(fixture_v4()), PolicyContract)


@pytest.mark.parametrize("version", [0, 2, 3, 6])
def test_other_schemas_are_refused(version):
    data = fixture()
    data["schema_version"] = version
    with pytest.raises(ValueError, match=f"unsupported policy manifest schema: {version}|schema 3 is no longer"):
        contract_from_dict(data)


def test_schema_4_reader_refuses_a_schema_5_manifest():
    with pytest.raises(ValueError, match="unsupported policy manifest schema: 5"):
        PolicyContract.from_dict(fixture())


@pytest.mark.parametrize("name", sorted(set(SCHEMA5_REQUIRED) - {"schema_version"}))
def test_every_missing_field_is_refused(name):
    data = fixture()
    del data[name]
    refused(data, f"policy manifest is missing field: {name}")


def test_unknown_field_is_refused():
    data = fixture()
    data["joint_order"] = []
    refused(data, "fields schema 5 does not define: joint_order")


@pytest.mark.parametrize("name", ACTION_TERM_FIELDS)
def test_every_missing_term_field_is_refused(name):
    data = fixture()
    del term(data, "arm_pos")[name]
    refused(data, rf"action_terms\[1\] is missing field: {name}")


def test_unknown_term_field_is_refused():
    data = fixture()
    term(data, "arm_pos")["mirror_signs"] = [1.0] * 10
    refused(data, "fields schema 5 does not define: mirror_signs")


def test_empty_action_terms_are_refused():
    data = fixture()
    data["action_terms"] = []
    refused(data, "action_terms must be a non-empty list")


def test_neck_left_out_is_refused():
    data = fixture()
    data["held_joints"] = {key: [] for key in HELD_JOINT_FIELDS}
    refused(data, r"cover the robot's 24 motors exactly: missing \[26, 27\]")


def test_motor_in_a_term_and_held_is_refused():
    data = fixture()
    arm = term(data, "arm_pos")
    held = data["held_joints"]
    held["joint_order"].append(arm["joint_order"][0])
    held["motor_ids"].append(arm["motor_ids"][0])
    held["targets"].append(0.0)
    held["kp"].append(arm["kp"][0])
    held["kd"].append(arm["kd"][0])
    refused(data, "motor 16 is in both arm_pos and held_joints")


def test_arm_motor_ids_swap_is_refused():
    data = fixture()
    ids = term(data, "arm_pos")["motor_ids"]
    ids[0], ids[1] = ids[1], ids[0]
    refused(data, "action term arm_pos: motor_ids mismatch")


def test_arm_clip_outside_the_sdk_limit_is_refused():
    data = fixture()
    term(data, "arm_pos")["clips"][1][1] += 0.1
    refused(data, "leaves the robonex-sdk-python joint limit")


@pytest.mark.parametrize("bound", [0, 1])
def test_arm_clip_inside_the_sdk_limit_but_within_its_margin_is_refused(bound):
    data = fixture()
    arm = term(data, "arm_pos")
    motor_id = arm["motor_ids"][3]
    arm["clips"][3][bound] = joint_limit_for(motor_id, margin=DEFAULT_LIMIT_MARGIN_RAD / 2)[bound]
    refused(data, "leaves the robonex-sdk-python joint limit less 0.05 rad")


def test_arm_clip_at_the_sdk_limit_less_its_margin_passes():
    data = fixture()
    arm = term(data, "arm_pos")
    arm["clips"][3] = list(joint_limit_for(arm["motor_ids"][3], margin=DEFAULT_LIMIT_MARGIN_RAD))
    PolicyContractV5.from_dict(data)


def test_schema_5_message_from_the_schema_4_reader_names_only_schema_4():
    with pytest.raises(ValueError, match=r"schema: 5 \(this reader reads schema 4\)"):
        PolicyContract.from_dict(fixture())


@pytest.mark.parametrize("field", ["default_joint_pos", "offsets"])
def test_arm_reference_outside_its_clip_is_refused(field):
    data = fixture()
    arm = term(data, "arm_pos")
    arm[field][2] = arm["clips"][2][1] + 0.01
    refused(data, "is outside its target clip")


def test_arm_default_must_equal_the_robot_defs_default():
    data = fixture()
    arm = term(data, "arm_pos")
    arm["default_joint_pos"][0] = arm["offsets"][0] = 0.3
    refused(data, "action contract mismatch for left_shoulder_pitch_joint")


def test_arm_offset_may_be_a_pose_inside_the_clip():
    data = fixture()
    arm = term(data, "arm_pos")
    arm["offsets"][3] = -1.396263
    contract = PolicyContractV5.from_dict(data)
    assert contract.term("arm_pos").offsets[3] == -1.396263
    assert contract.term("arm_pos").default_joint_pos[3] == 0.0


@pytest.mark.parametrize("scale", [100.0, 1.0e-9, 0.3])
def test_arm_scale_other_than_robot_defs_is_refused(scale):
    data = fixture()
    term(data, "arm_pos")["scales"][2] = scale
    refused(data, "action contract mismatch for left_shoulder_yaw_joint")


def test_neck_as_a_policy_action_is_refused():
    data = fixture()
    arm = term(data, "arm_pos")
    held = data["held_joints"]
    for key in ("joint_order", "motor_ids", "kp", "kd"):
        arm[key].append(held[key].pop(0))
    held["targets"].pop(0)
    arm["default_joint_pos"].append(0.0)
    arm["offsets"].append(0.0)
    arm["scales"].append(0.25)
    arm["clips"].append([-1.5, 1.5])
    data["action_size"] += 1
    refused(data, "are not arm joints")


def test_held_target_other_than_the_hold_pose_is_refused():
    data = fixture()
    data["held_joints"]["targets"][0] = 0.1
    refused(data, "differs from the robot_defs hold pose")


@pytest.mark.parametrize("field", ["observation_size", "action_size"])
def test_fractional_size_is_refused(field):
    data = fixture()
    data[field] = data[field] + 0.9
    refused(data, f"{field} must be an integer")


def test_fractional_motor_id_is_refused():
    data = fixture()
    data["held_joints"]["motor_ids"][0] = 26.7
    refused(data, "held_joints.motor_ids must be an integer")


def test_held_target_outside_the_sdk_limit_is_refused():
    data = fixture()
    data["held_joints"]["targets"][1] = 0.68
    refused(data, "held_joints: target of neck_pitch_joint")


def test_held_gain_mismatch_is_refused():
    data = fixture()
    data["held_joints"]["kp"][0] = 25.0
    refused(data, "gain mismatch for neck_yaw_joint")


def test_arm_gain_mismatch_is_refused():
    data = fixture()
    term(data, "arm_pos")["kd"][4] = 1.0
    refused(data, "gain mismatch for left_wrist_roll_joint")


@pytest.mark.parametrize("key,value", [("max_speed", 5.0), ("max_accel", 100.0), ("enabled", False)])
def test_slew_mismatch_is_refused(key, value):
    data = fixture()
    term(data, "arm_pos")["slew"][key] = value
    refused(data, "deploy limits every policy target")


def test_leg_order_permutation_is_refused():
    data = fixture()
    legs = term(data, "joint_pos")
    for key in ("joint_order", "motor_ids", "default_joint_pos", "offsets", "scales", "clips", "kp", "kd"):
        legs[key][0], legs[key][1] = legs[key][1], legs[key][0]
    refused(data, "POLICY_JOINT_ORDER|motor_ids mismatch")


def test_leg_scale_mismatch_is_refused():
    data = fixture()
    term(data, "joint_pos")["scales"][3] += 1e-6
    refused(data, "action contract mismatch for")


def test_leg_default_must_equal_the_offset():
    data = fixture()
    term(data, "joint_pos")["default_joint_pos"][3] += 1e-3
    refused(data, "leg offsets must equal default_joint_pos")


def test_foot_roll_on_two_terms_is_refused():
    data = fixture()
    term(data, "arm_pos")["foot_roll"] = True
    refused(data, "POLICY_JOINT_ORDER|exactly one action term must carry foot_roll")


def test_foot_roll_on_no_term_is_refused():
    data = fixture()
    term(data, "joint_pos")["foot_roll"] = False
    refused(data, "must be action_terms")


def test_repeated_term_names_are_refused():
    data = fixture()
    term(data, "arm_pos")["name"] = "joint_pos"
    refused(data, "action term names repeat")


def test_action_size_mismatch_is_refused():
    data = fixture()
    data["action_size"] = 12
    refused(data, "action_size 12 differs from the action terms' total 22")


def test_unknown_observation_term_is_refused():
    data = fixture()
    data["observation_terms"][0] = "joint_torque:12x5"
    refused(data, "observation term joint_torque is not known to deploy")


def test_last_action_must_cover_all_terms():
    data = fixture()
    data["observation_terms"] = [t.replace("last_action:22", "last_action:12") for t in data["observation_terms"]]
    data["observation_size"] -= 50
    refused(data, "observation term last_action has size 12, deploy expects 22")


def test_arm_observation_without_an_arm_term_is_refused():
    data = fixture()
    term(data, "arm_pos")["name"] = "arm_targets"
    refused(data, "observation term arm_joint_pos_rel reads action term arm_pos")


def test_observation_size_mismatch_is_refused():
    data = fixture()
    data["observation_size"] = 384
    refused(data, "observation_terms sum to 385")


@pytest.mark.parametrize("name", ["description_commit", "training_commit"])
def test_commits_must_be_full_ids(name):
    data = fixture()
    data[name] = data[name][:7]
    refused(data, f"{name} must be a 40-character git commit id")


def test_sdk_minor_mismatch_is_refused():
    data = fixture()
    major, minor = robonex_sdk_py.__version__.split(".")[:2]
    data["sdk_version"] = f"{major}.{int(minor) + 1}.0"
    refused(data, "re-export the policy on this SDK")


def test_non_finite_arm_scale_is_refused():
    data = fixture()
    term(data, "arm_pos")["scales"][0] = float("nan")
    refused(data, "non-finite")


def test_fixture_is_not_mutated_by_the_reader():
    data = fixture()
    before = copy.deepcopy(data)
    PolicyContractV5.from_dict(data)
    assert data == before


def test_arm_term_before_the_leg_term_is_refused():
    data = fixture()
    data["action_terms"].reverse()
    refused(data, "must be action_terms\\[0\\]")


def test_arm_joint_order_permutation_is_refused():
    data = fixture()
    arm = term(data, "arm_pos")
    order = list(range(5, 10)) + list(range(5))
    for key in ("joint_order", "motor_ids", "default_joint_pos", "offsets", "scales", "clips", "kp", "kd"):
        arm[key] = [arm[key][index] for index in order]
    refused(data, "joint_order must be the arm motor order")
