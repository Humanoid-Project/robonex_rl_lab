from functools import lru_cache

from robonex_sdk_py.robot.joints import ALL_MOTORS, JOINT_BY_ID, MOTOR_BY_ID, MOTOR_LIMITS_BY_ID
from robonex_sdk_py.robot.joints import channel_for_motor_id as channel_for_id
from robonex_sdk_py.robstride.motor import FeedbackHub
from robonex_sdk_py.robstride.motor import Motor as SdkMotor
from robonex_sdk_py.robstride.protocol import (
    COMM_DEVICE_ID,
    COMM_PARAMETER_READ,
    COMM_STOP,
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
from robonex_sdk_py.robstride.specs import MOTOR_SPECS
from robonex_sdk_py.safety.limits import DEFAULT_LIMIT_MARGIN_RAD, exceeds_joint_limit, joint_limit_for

from robot_defs.robot import SDK_PIN, robot_model, sdk_version_problem

OPERATION_RUN_MODE = RUN_MODE_OPERATION
MECH_POS_INDEX = MECHANICAL_POSITION_INDEX
SPECS = MOTOR_SPECS
JOINT_LIMITS_RAD = MOTOR_LIMITS_BY_ID
JOINT_MAP = {joint.motor_id: joint.hardware_name for joint in ALL_MOTORS}
MOTOR_MODELS = {joint.motor_id: joint.motor_model for joint in ALL_MOTORS}
POLICY_MOTOR_IDS = frozenset(JOINT_BY_ID)
BLOCKED_MOTOR_MODELS = {
    "rs10p": "RS10P MIT kp/kd decode range is unresolved (English manual 0-500 / 0-5, newer Chinese manuals 0-5000 / 0-100)",
}


def _blocked_label(motor_id):
    joint = MOTOR_BY_ID[motor_id]
    return f"{joint.hardware_name.replace('_', ' ')} ({joint.motor_model.upper()})"


BLOCKED_MOTOR_IDS = {
    joint.motor_id: _blocked_label(joint.motor_id) for joint in ALL_MOTORS if joint.motor_model in BLOCKED_MOTOR_MODELS
}
BLOCK_NOTE = "deploy sends them only stop and parameter-read frames, never enable, MIT, gains or parameter writes (user, 2026-11-30)"


def blocked_motor_problem(motor_ids):
    found = sorted(set(motor_ids) & set(BLOCKED_MOTOR_IDS))
    if not found:
        return None
    names = ", ".join(f"{motor_id} {BLOCKED_MOTOR_IDS[motor_id]}" for motor_id in found)
    reason = "; ".join(sorted({BLOCKED_MOTOR_MODELS[MOTOR_BY_ID[motor_id].motor_model] for motor_id in found}))
    return f"motor IDs {names} are blocked: {reason}; {BLOCK_NOTE}. Motors will not be enabled."


BLOCKED_ALLOWED_FRAMES = (COMM_STOP, COMM_PARAMETER_READ, COMM_DEVICE_ID)


class MotorBlockedError(RuntimeError):
    pass


class Motor(SdkMotor):
    def _send(self, comm_type, data16, data):
        if self.motor_id in BLOCKED_MOTOR_IDS and comm_type not in BLOCKED_ALLOWED_FRAMES:
            raise MotorBlockedError(
                f"motor ID {self.motor_id} {BLOCKED_MOTOR_IDS[self.motor_id]}: frame type {comm_type} refused; "
                f"{BLOCK_NOTE}"
            )
        super()._send(comm_type, data16, data)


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


MOTOR_ACTUATORS = actuator_names_by_id("ver2_edu")


def stop_idle_motors(buses, active_ids, host_id=HOST_ID, motor_ids=None):
    """Send one stop frame to every registered motor that shares an open bus but is not being controlled."""
    stopped = []
    for joint in ALL_MOTORS:
        if motor_ids is not None and joint.motor_id not in motor_ids:
            continue
        if joint.motor_id in active_ids or joint.channel not in buses:
            continue
        Motor(buses[joint.channel], joint.motor_id, SPECS[joint.motor_model], host_id=host_id).stop()
        stopped.append(joint.motor_id)
    return stopped
build_arb = build_arbitration_id
parse_arb = parse_arbitration_id
