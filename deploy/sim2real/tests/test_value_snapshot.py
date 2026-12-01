import json
from pathlib import Path

import value_snapshot
from robonex_sdk_py.robot.joints import ALL_MOTORS, MOTOR_LIMITS_BY_ID
from robonex_sdk_py.robstride.specs import MOTOR_SPECS, RATED_TORQUE
from robonex_sdk_py.sensors import imu
from robot_defs import robot as defs

SNAPSHOT = Path(__file__).resolve().parent / "data" / "common_2_8_0_values.json"


def deploy_snapshot():
    return value_snapshot.build(
        defs.robot_model, defs.action_normalization, defs.control_gains, defs.action_pose, MOTOR_LIMITS_BY_ID,
        {joint.motor_id: joint.motor_model for joint in ALL_MOTORS}, RATED_TORQUE, MOTOR_SPECS,
        {name: getattr(imu, name) for name in ("DEFAULT_IMU_PORT", "DEFAULT_IMU_BAUDRATE", "MOUNT_ROLL_DEG",
                                               "EXPECTED_UPRIGHT_GRAVITY")},
    )


def test_deploy_values_equal_the_frozen_common_2_8_0_snapshot():
    frozen = json.loads(SNAPSHOT.read_text())
    ours = deploy_snapshot()
    assert ours.keys() == frozen.keys()
    for key in frozen:
        assert ours[key] == frozen[key], key


def test_the_snapshot_is_not_empty():
    frozen = json.loads(SNAPSHOT.read_text())
    assert len(frozen["models"]["ver3"]["names_by_id"]) == 24
    assert frozen["models"]["ver3"]["hold_joint_pos"] and not frozen["models"]["ver2_edu"]["hold_joint_pos"]
    assert len(frozen["motor_limits_by_id"]) == 24 and frozen["imu"]["DEFAULT_IMU_BAUDRATE"] == 921600
