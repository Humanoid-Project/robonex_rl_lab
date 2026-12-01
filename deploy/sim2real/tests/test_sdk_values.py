import json
from pathlib import Path

import pytest

import bench
import robonex_can
from robonex_sdk_py.robot.joints import ALL_MOTORS, MOTOR_BY_ID, MOTOR_LIMITS_BY_ID
from robonex_sdk_py.robot.robots import get_robot
from robonex_sdk_py.robstride.specs import MOTOR_SPECS, RATED_TORQUE
from robonex_sdk_py.sensors import imu
from robot_defs import contract as defs_contract
from robot_defs import robot as defs

common = pytest.importorskip("robonex_common")
from robonex_common import actuators as common_actuators  # noqa: E402
from robonex_common import imu as common_imu  # noqa: E402
from robonex_common import joints as common_joints  # noqa: E402
from robonex_common import limits as common_limits  # noqa: E402
from robonex_common import models as common_models  # noqa: E402
from robonex_common import motors as common_motors  # noqa: E402
from robonex_common import policy as common_policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
POSES = ("home", "lean25")


def test_common_is_2_8_0():
    assert common.__version__ == "2.8.0"


@pytest.mark.parametrize("name", ["ver3", "ver2_edu"])
def test_robot_model_values_equal_common(name):
    ours, theirs = defs.robot_model(name), common_models.robot_model(name)
    assert ours.names_by_id == theirs.names_by_id
    assert ours.policy_joint_order == theirs.policy_joint_order
    assert ours.passive_joints == theirs.passive_joints
    assert ours.motor_ids == theirs.motor_ids
    assert ours.joint_limits == theirs.joint_limits
    assert ours.joint_limits_by_id() == theirs.joint_limits_by_id()
    assert ours.stop_limits == theirs.stop_limits
    assert ours.stop_limits_by_id() == theirs.stop_limits_by_id()
    assert ours.default_joint_pos == theirs.default_joint_pos
    assert ours.hold_joint_pos == theirs.hold_joint_pos
    assert ours.hold_joint_pos_by_id() == theirs.hold_joint_pos_by_id()
    assert (ours.foot_roll.limit, ours.foot_roll.coeffs, ours.foot_roll.pairs) == (
        theirs.foot_roll.limit, theirs.foot_roll.coeffs, theirs.foot_roll.pairs)
    for pose in POSES:
        assert defs.action_pose(name, pose) == common_models.action_pose(name, pose)
        assert defs.action_normalization(model=name, pose=pose) == common_limits.action_normalization(
            model=name, pose=pose)
    assert defs.control_gains(name) == common_actuators.control_gains(name)


def test_ver3_hardware_values_equal_common():
    theirs = common_models.robot_model("ver3")
    robot = get_robot("ver3")
    assert robot.motor_ids == theirs.motor_ids == bench.VARIANT_IDS["ver3"]
    assert robot.stop_limits == theirs.stop_limits_by_id()
    assert (robot.foot_roll.limit, robot.foot_roll.coeffs) == (theirs.foot_roll.limit, theirs.foot_roll.coeffs)
    assert robot.foot_roll.pairs == tuple(
        (theirs.motor_id_for(upper), theirs.motor_id_for(lower), sign) for upper, lower, sign in theirs.foot_roll.pairs)
    assert MOTOR_LIMITS_BY_ID == common_joints.MOTOR_LIMITS_BY_ID
    for joint in ALL_MOTORS:
        old = common_joints.MOTOR_BY_ID[joint.motor_id]
        assert (joint.hardware_name, joint.motor_model, joint.group, joint.lower, joint.upper, joint.channel) == (
            old.hardware_name, old.motor_model, old.group, old.lower, old.upper, old.channel)
        assert defs.CONTROL_GAINS_BY_ID[joint.motor_id] == common_actuators.CONTROL_GAINS_BY_JOINT[old.model_name]
    assert set(MOTOR_BY_ID) == set(common_joints.MOTOR_BY_ID)
    assert {name: tuple(vars(spec).values()) for name, spec in MOTOR_SPECS.items()} == {
        name: tuple(vars(spec).values()) for name, spec in common_motors.MOTOR_SPECS.items()}
    assert RATED_TORQUE == common_motors.RATED_TORQUE
    assert (imu.DEFAULT_IMU_PORT, imu.DEFAULT_IMU_BAUDRATE, imu.MOUNT_ROLL_DEG) == (
        common_imu.DEFAULT_IMU_PORT, common_imu.DEFAULT_IMU_BAUDRATE, common_imu.MOUNT_ROLL_DEG)


def test_deploy_ver2_actuator_names_equal_common():
    assert robonex_can.MOTOR_ACTUATORS == {
        joint.motor_id: joint.model_name.removesuffix("_joint") for joint in common_joints.ALL_MOTORS}


def test_deploy_safety_guards_equal_common():
    assert tuple(robonex_can.BLOCKED_MOTOR_IDS) == common_limits.BLOCKED_MOTOR_IDS == (17, 22)
    assert robonex_can.BLOCKED_MOTOR_MODELS == common_motors.BLOCKED_MOTOR_MODELS
    assert robonex_can.BLOCKED_MOTOR_IDS == {17: "left shoulder roll (RS10P)", 22: "right shoulder roll (RS10P)"}
    assert bench.PLACEHOLDER_LIMIT_MOTOR_IDS == common_limits.PLACEHOLDER_LIMIT_MOTOR_IDS
    assert bench.CAD_LIMIT_MOTOR_IDS == common_limits.CAD_LIMIT_MOTOR_IDS
    assert bench.PLACEHOLDER_CONSENT_FLAG == common_limits.PLACEHOLDER_CONSENT_FLAG
    for motor_id in MOTOR_BY_ID:
        assert bench.limit_status(motor_id) == common_limits.limit_status(motor_id)
    for ids in ([1, 2], [1, 16, 27], list(MOTOR_BY_ID)):
        assert bench.placeholder_motor_ids(ids) == common_limits.placeholder_motor_ids(ids)
        assert bench.require_placeholder_consent(ids, True) == common_limits.require_placeholder_consent(ids, True)
        try:
            common_limits.require_placeholder_consent(ids, False)
            expected = None
        except common_limits.PlaceholderLimitError as error:
            expected = str(error)
        if expected is None:
            assert bench.require_placeholder_consent(ids, False) == ()
        else:
            with pytest.raises(bench.PlaceholderLimitError) as info:
                bench.require_placeholder_consent(ids, False)
            assert str(info.value) == expected
    for motor_id in (99,):
        with pytest.raises(ValueError):
            bench.limit_status(motor_id)


def _manifests():
    policies = ROOT / "policies"
    if not policies.is_dir():
        return []
    return sorted(policies.glob("*/policy_manifest.json"))


def _load(cls, path):
    try:
        return cls.load(path).to_dict(), None
    except (ValueError, KeyError, TypeError) as error:
        return None, type(error).__name__


def test_every_manifest_loads_exactly_as_with_common():
    manifests = _manifests()
    if not manifests:
        pytest.skip("no policies/ folder with manifests")
    accepted = 0
    for path in manifests:
        ours, theirs = _load(defs_contract.PolicyContract, path), _load(common_policy.PolicyContract, path)
        assert ours == theirs, path.parent.name
        accepted += ours[0] is not None
    assert accepted > 0


def test_common_source_hash_equals_the_common_helper(tmp_path):
    source = tmp_path / "src" / "robonex_common"
    source.mkdir(parents=True)
    (source / "a.py").write_text("x = 1\n")
    (source / "sub").mkdir()
    (source / "sub" / "b.py").write_text("y = 2\n")
    (source / "c.txt").write_text("ignored\n")
    assert defs_contract.common_source_sha256(tmp_path) == common_policy.python_source_sha256(
        tmp_path, ("src/robonex_common",))
    with pytest.raises(FileNotFoundError, match="not a robonex-common checkout"):
        defs_contract.common_source_sha256(tmp_path / "src")


def test_c280_manifests_record_the_common_checkout_source():
    manifests = [path for path in _manifests() if "_c280_" in path.parent.name]
    if not manifests:
        pytest.skip("no c280 manifests")
    hashes = {json.loads(path.read_text())["common_sha256"] for path in manifests}
    assert len(hashes) == 1
