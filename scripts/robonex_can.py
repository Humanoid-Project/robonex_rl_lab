from functools import lru_cache

import robonex_common
from robonex_common.can import FeedbackHub, Motor
from robonex_common.joints import ALL_MOTORS, JOINT_BY_ID, MOTOR_BY_ID, MOTOR_LIMITS_BY_ID
from robonex_common.joints import channel_for_motor_id as channel_for_id
from robonex_common.limits import DEFAULT_LIMIT_MARGIN_RAD, exceeds_joint_limit, joint_limit_for
from robonex_common.models import robot_model
from robonex_common.motors import MOTOR_CONTROL_KD, MOTOR_CONTROL_KP, MOTOR_SPECS
from robonex_common.protocol import (
    DEFAULT_INTERFACE,
    HOST_ID,
    MECHANICAL_POSITION_INDEX,
    RUN_MODE_INDEX,
    RUN_MODE_OPERATION,
    build_arbitration_id,
    clamp,
    float_to_uint,
    parse_arbitration_id,
)

COMMON_PIN = "v2.7.0"
COMMON_MIN = (2, 7, 0)
COMMON_BELOW = (2, 8, 0)


def common_version_problem(version):
    try:
        parts = tuple(int(part) for part in str(version).split(".")[:3])
    except ValueError:
        parts = None
    if parts is not None and len(parts) == 3 and COMMON_MIN <= parts < COMMON_BELOW:
        return None
    return (
        f"robonex-deploy needs robonex-common >= 2.7.0 and < 2.8.0 (pinned {COMMON_PIN} in requirements.txt; "
        f"a newer common changes limits and must be re-pinned and re-tested first), "
        f"but robonex-common {version} is installed ({robonex_common.__file__}); check out {COMMON_PIN} there first"
    )


_COMMON_PROBLEM = common_version_problem(robonex_common.__version__)
if _COMMON_PROBLEM:
    raise RuntimeError(_COMMON_PROBLEM)

OPERATION_RUN_MODE = RUN_MODE_OPERATION
MECH_POS_INDEX = MECHANICAL_POSITION_INDEX
SPECS = MOTOR_SPECS
JOINT_LIMITS_RAD = MOTOR_LIMITS_BY_ID
JOINT_MAP = {joint.motor_id: joint.hardware_name for joint in ALL_MOTORS}
MOTOR_MODELS = {joint.motor_id: joint.motor_model for joint in ALL_MOTORS}
MOTOR_ACTUATORS = {joint.motor_id: joint.model_name.removesuffix("_joint") for joint in ALL_MOTORS}
POLICY_MOTOR_IDS = frozenset(JOINT_BY_ID)
BLOCKED_MOTOR_IDS = {17: "left shoulder roll (RS10P)", 22: "right shoulder roll (RS10P)"}
BLOCK_REASON = "blocked until their kp/kd range is settled (user, 2026-11-29); no frame is sent to them"


def blocked_motor_problem(motor_ids):
    found = sorted(set(motor_ids) & set(BLOCKED_MOTOR_IDS))
    if not found:
        return None
    names = ", ".join(f"{motor_id} {BLOCKED_MOTOR_IDS[motor_id]}" for motor_id in found)
    return f"motor IDs {names} are {BLOCK_REASON}. Motors will not be enabled."


def refuse_blocked_motors(motor_ids):
    problem = blocked_motor_problem(motor_ids)
    if problem:
        raise RuntimeError(problem)


@lru_cache(maxsize=None)
def _model_names(model_name):
    return tuple(sorted(robot_model(model_name).names_by_id.items()))


def joint_names_by_id(model_name):
    return dict(_model_names(model_name))


def motor_ids_by_name(model_name):
    return {name: motor_id for motor_id, name in _model_names(model_name)}


def actuator_names_by_id(model_name):
    return {motor_id: name.removesuffix("_joint") for motor_id, name in _model_names(model_name)}


def stop_idle_motors(buses, active_ids, host_id=HOST_ID, motor_ids=None):
    """Send one stop frame to every registered motor that shares an open bus but is not being controlled."""
    stopped = []
    for joint in ALL_MOTORS:
        if motor_ids is not None and joint.motor_id not in motor_ids:
            continue
        if joint.motor_id in active_ids or joint.channel not in buses or joint.motor_id in BLOCKED_MOTOR_IDS:
            continue
        Motor(buses[joint.channel], joint.motor_id, SPECS[joint.motor_model], host_id=host_id).stop()
        stopped.append(joint.motor_id)
    return stopped
build_arb = build_arbitration_id
parse_arb = parse_arbitration_id
