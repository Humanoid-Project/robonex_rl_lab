import math
from dataclasses import dataclass, field, replace

import robonex_sdk_py

SDK_PIN = "v3.5.0"
SDK_MIN = (3, 5, 0)
SDK_BELOW = (3, 6, 0)


def sdk_version_problem(version):
    try:
        parts = tuple(int(part) for part in str(version).split(".")[:3])
    except ValueError:
        parts = None
    if parts is not None and len(parts) == 3 and SDK_MIN <= parts < SDK_BELOW:
        return None
    return (
        f"deploy needs robonex-sdk-python >= 3.5.0 and < 3.6.0 (pinned {SDK_PIN} in requirements.txt; "
        f"a newer SDK changes limits and must be re-pinned and re-tested first), "
        f"but robonex-sdk-python {version} is installed ({robonex_sdk_py.__file__}); install {SDK_PIN} first"
    )


_SDK_PROBLEM = sdk_version_problem(robonex_sdk_py.__version__)
if _SDK_PROBLEM:
    raise RuntimeError(_SDK_PROBLEM)

from robonex_sdk_py.robot.joints import (
    ACTUATED_JOINTS,
    ALL_MOTORS,
    AUXILIARY_JOINTS,
    JOINT_BY_ID,
    MOTOR_BY_ID,
    MOTOR_LIMITS_BY_ID,
)
from robonex_sdk_py.robstride.specs import ARMATURE, PEAK_TORQUE, RATED_TORQUE, VELOCITY_LIMIT
from robonex_sdk_py.safety.foot_roll import FOOT_ROLL_ITERATIONS, clip_foot_roll, foot_roll
from robonex_sdk_py.safety.limits import DEFAULT_LIMIT_MARGIN_RAD, joint_limit_for
from robonex_sdk_py.ver3.robot import FOOT_ROLL_COEFFS, FOOT_ROLL_LIMIT_DEG, FOOT_ROLL_PAIR_IDS, STOP_LIMITS_DEG
from robonex_sdk_py.ver3.robot import MOTOR_IDS

from . import ver3

DEFAULT_ACTION_MARGIN_RAD = 0.01
RUNNER_ACTION_CLIP = 14.0
MAX_ACTION_SCALE_RAD = 0.25
POLICY_SLEW_MAX_SPEED = 6.0
POLICY_SLEW_MAX_ACCEL = 120.0
ARM_ACTION_SCALE_RAD = 0.25
ARM_ACTION_MARGIN_RAD = DEFAULT_LIMIT_MARGIN_RAD
ARM_MOTOR_IDS = tuple(joint.motor_id for joint in AUXILIARY_JOINTS if not joint.hardware_name.startswith("neck_"))
ACTION_REACH_SIGMA = 3.0

JOINT_CONTROL_GAINS = {
    "hip_yaw": (100.0, 2.0),
    "hip_pitch": (100.0, 2.0),
    "hip_roll": (100.0, 2.0),
    "knee_pitch": (150.0, 4.0),
    "ankle_upper": (40.0, 2.0),
    "ankle_lower": (40.0, 2.0),
    "neck_pitch": (20.0, 1.0),
    "neck_yaw": (20.0, 1.0),
    "shoulder_pitch": (40.0, 2.0),
    "shoulder_roll": (40.0, 2.0),
    "shoulder_yaw": (40.0, 2.0),
    "elbow": (40.0, 2.0),
    "wrist_roll": (10.0, 0.5),
}
MOTOR_PHYSICS = {
    "rs02": {
        "frictionloss": 0.0,
        "static_friction": 0.0,
        "viscous_friction": 0.0,
    },
    "rs03": {
        "frictionloss": 0.0,
        "static_friction": 0.0,
        "viscous_friction": 0.0,
    },
    "rs00": {
        "frictionloss": 0.0,
        "static_friction": 0.0,
        "viscous_friction": 0.0,
    },
    "rs05": {
        "frictionloss": 0.0,
        "static_friction": 0.0,
        "viscous_friction": 0.0,
    },
    "rs10p": {
        "frictionloss": 0.0,
        "static_friction": 0.0,
        "viscous_friction": 0.0,
    },
}

JOINT_LIMITS_BY_ID = {joint.motor_id: (joint.lower, joint.upper) for joint in ACTUATED_JOINTS}
STOP_LIMITS_BY_ID = {
    motor_id: (math.radians(lower), math.radians(upper)) for motor_id, (lower, upper) in STOP_LIMITS_DEG.items()
}
FOOT_ROLL_LIMIT_RAD = math.radians(FOOT_ROLL_LIMIT_DEG)
POLICY_MOTOR_ORDER = (1, 7, 2, 8, 3, 9, 4, 10, 6, 5, 12, 11)


@dataclass(frozen=True)
class FootRollClip:
    limit: float
    coeffs: tuple[float, ...]
    pairs: tuple[tuple[str, str, float], ...]


@dataclass(frozen=True)
class RobotModel:
    name: str
    joint_limits: dict
    default_joint_pos: dict
    foot_roll: FootRollClip | None = None
    motor_ids: tuple[int, ...] = ()
    stop_limits: dict = field(default_factory=dict)
    names_by_id: dict = field(default_factory=lambda: dict(ver3.NAME_BY_ID))
    policy_joint_order: tuple[str, ...] = ver3.POLICY_JOINT_ORDER
    passive_joints: tuple[str, ...] = ver3.PASSIVE_CLOSED_LOOP_JOINTS
    hold_joint_pos: dict = field(default_factory=dict)

    def motor_id_for(self, name):
        for motor_id, model_name in self.names_by_id.items():
            if model_name == name:
                return motor_id
        raise KeyError(f"robot model {self.name} has no joint {name!r}")

    def joint_limits_by_id(self):
        return {self.motor_id_for(name): bounds for name, bounds in self.joint_limits.items()}

    def stop_limits_by_id(self):
        return {
            self.motor_id_for(name): self.stop_limits.get(name, bounds)
            for name, bounds in self.joint_limits.items()
        }

    def hold_joint_pos_by_id(self):
        return {self.motor_id_for(name): target for name, target in self.hold_joint_pos.items()}


def _model(name, names, hold=False):
    by_name = {motor_id: names.NAME_BY_ID[motor_id] for motor_id in names.NAME_BY_ID}
    return RobotModel(
        name,
        {by_name[motor_id]: bounds for motor_id, bounds in JOINT_LIMITS_BY_ID.items()},
        dict(names.DEFAULT_JOINT_POS),
        FootRollClip(
            limit=FOOT_ROLL_LIMIT_RAD,
            coeffs=tuple(FOOT_ROLL_COEFFS),
            pairs=tuple((by_name[upper], by_name[lower], sign) for upper, lower, sign in FOOT_ROLL_PAIR_IDS),
        ),
        tuple(MOTOR_IDS),
        {by_name[motor_id]: bounds for motor_id, bounds in STOP_LIMITS_BY_ID.items()},
        dict(names.NAME_BY_ID),
        names.POLICY_JOINT_ORDER,
        names.PASSIVE_CLOSED_LOOP_JOINTS,
        {by_name[joint.motor_id]: 0.0 for joint in AUXILIARY_JOINTS} if hold else {},
    )


VER3 = _model("ver3", ver3, hold=True)
ROBOT_MODELS = {model.name: model for model in (VER3,)}
VER3_MODELS = ROBOT_MODELS
ACTION_POSES = {"lean25": dict(ver3.DEFAULT_JOINT_POS_LEAN25)}
_ACTION_POSES_BY_MODEL = {"ver3": ACTION_POSES}


def robot_model(name):
    model = ROBOT_MODELS.get(name)
    if model is None:
        known = ", ".join(sorted(ROBOT_MODELS))
        raise ValueError(f"unknown robot model {name!r}; known: {known} (deploy is Ver.3 only)")
    return model


def action_pose(model, pose="home"):
    profile = robot_model(model)
    if pose == "home":
        return dict(profile.default_joint_pos)
    if pose not in ACTION_POSES:
        raise ValueError(f"unknown action pose {pose!r}; known: home, {', '.join(sorted(ACTION_POSES))}")
    return dict(_ACTION_POSES_BY_MODEL[profile.name][pose])


def _action_scale(name, margin=DEFAULT_ACTION_MARGIN_RAD, model="ver3"):
    """Scale so the fence sits at least ``ACTION_REACH_SIGMA`` sigma away.

    The bent default pose leaves the ankles only ~0.36 rad of upward travel, so
    a uniform 0.25 rad scale puts their fence at 1.4 sigma and clips a quarter of
    all steps. Shrinking the global exploration instead would also halve it on
    hip_pitch and knee, which never clip and are the joints a step needs.
    The lower bound keeps every fence reachable inside RUNNER_ACTION_CLIP.
    """
    profile = robot_model(model)
    lower, upper = profile.joint_limits[name]
    default = profile.default_joint_pos[name]
    near = min(default - (lower + margin), (upper - margin) - default)
    far = max(default - (lower + margin), (upper - margin) - default)
    scale = max(near / ACTION_REACH_SIGMA, far / RUNNER_ACTION_CLIP)
    # round up: rounding down can leave the far fence a hair out of reach
    return min(MAX_ACTION_SCALE_RAD, math.ceil(scale * 1e6) / 1e6)


ACTION_SCALE_RAD = {name: _action_scale(name) for name in VER3.joint_limits}


def action_normalization(margin=DEFAULT_ACTION_MARGIN_RAD, model="ver3", pose="home"):
    profile = robot_model(model)
    defaults = action_pose(model, pose)
    offsets = {}
    scales = {}
    clips = {}
    for name, (lower, upper) in profile.joint_limits.items():
        clip_lower = lower + margin
        clip_upper = upper - margin
        if margin < 0.0 or clip_lower >= clip_upper:
            raise ValueError(f"invalid action margin for {name}: {margin}")
        default = defaults[name]
        if not clip_lower <= default <= clip_upper:
            raise ValueError(f"default pose for {name} is outside its clipped range: {default}")
        scale = _action_scale(name, margin=DEFAULT_ACTION_MARGIN_RAD, model=model)
        if scale <= 0.0:
            raise ValueError(f"invalid action scale for {name}: {scale}")
        farthest_clip = max(default - clip_lower, clip_upper - default)
        if scale * RUNNER_ACTION_CLIP < farthest_clip:
            raise ValueError(f"action scale for {name} cannot reach its target clip: {scale}")
        offsets[name] = default
        scales[name] = scale
        clips[name] = (clip_lower, clip_upper)
    return offsets, scales, clips


def action_limit_reach(margin=DEFAULT_ACTION_MARGIN_RAD, model="ver3"):
    offsets, scales, clips = action_normalization(margin, model)
    return {
        name: ((clips[name][0] - offsets[name]) / scales[name],
               (clips[name][1] - offsets[name]) / scales[name])
        for name in clips
    }


def arm_action_normalization(model="ver3"):
    profile = robot_model(model)
    defaults = {}
    scales = {}
    clips = {}
    for motor_id in ARM_MOTOR_IDS:
        name = profile.names_by_id[motor_id]
        lower, upper = joint_limit_for(motor_id, margin=ARM_ACTION_MARGIN_RAD, robot=profile.name)
        default = profile.hold_joint_pos[name]
        if not lower <= default <= upper:
            raise ValueError(f"arm default pose for {name} is outside its clipped range: {default}")
        defaults[name] = default
        scales[name] = ARM_ACTION_SCALE_RAD
        clips[name] = (lower, upper)
    return defaults, scales, clips


def _joint_role(hardware_name):
    return hardware_name.removeprefix("left_").removeprefix("right_")


CONTROL_GAINS_BY_ID = {joint.motor_id: JOINT_CONTROL_GAINS[_joint_role(joint.hardware_name)] for joint in ALL_MOTORS}


def control_gains(model="ver3"):
    profile = robot_model(model)
    return {
        profile.names_by_id[joint.motor_id]: CONTROL_GAINS_BY_ID[joint.motor_id]
        for joint in ALL_MOTORS
        if joint.motor_id in profile.motor_ids
    }


def actuator_parameters(model="ver3"):
    names = robot_model(model).names_by_id
    return {
        motor: {
            "stiffness": {
                names[joint.motor_id]: CONTROL_GAINS_BY_ID[joint.motor_id][0]
                for joint in ACTUATED_JOINTS
                if joint.motor_model == motor
            },
            "damping": {
                names[joint.motor_id]: CONTROL_GAINS_BY_ID[joint.motor_id][1]
                for joint in ACTUATED_JOINTS
                if joint.motor_model == motor
            },
            "armature": ARMATURE[motor],
            "friction": values["static_friction"],
            "dynamic_friction": values["frictionloss"],
            "viscous_friction": values["viscous_friction"],
            "effort_limit_sim": PEAK_TORQUE[motor],
            "velocity_limit_sim": VELOCITY_LIMIT[motor],
        }
        for motor, values in MOTOR_PHYSICS.items()
        if any(joint.motor_model == motor for joint in ACTUATED_JOINTS)
    }


CONTROL_GAINS_BY_JOINT = control_gains("ver3")
ACTUATOR_PARAMETERS = actuator_parameters("ver3")


@dataclass(frozen=True)
class NamedJoint:
    motor_id: int
    model_name: str
    motor_model: str


def named_joints(model="ver3", joints=ACTUATED_JOINTS):
    names = robot_model(model).names_by_id
    return tuple(NamedJoint(joint.motor_id, names[joint.motor_id], joint.motor_model) for joint in joints)


def _check(model):
    if set(model.names_by_id) != set(MOTOR_BY_ID) or len(set(model.names_by_id.values())) != len(model.names_by_id):
        raise ValueError(f"robot model {model.name} does not name every motor exactly once")
    names = {model.names_by_id[joint.motor_id] for joint in ACTUATED_JOINTS}
    if set(model.joint_limits) != names or set(model.default_joint_pos) != names:
        raise ValueError(f"robot model {model.name} does not cover every actuated joint")
    if len(model.policy_joint_order) != len(names) or set(model.policy_joint_order) != names:
        raise ValueError(f"robot model {model.name}: policy joint order does not list every actuated joint once")
    if tuple(model.motor_id_for(name) for name in model.policy_joint_order) != POLICY_MOTOR_ORDER:
        raise ValueError(f"robot model {model.name}: policy joint order differs from the motor order {POLICY_MOTOR_ORDER}")
    if not set(model.passive_joints).isdisjoint(model.names_by_id.values()):
        raise ValueError(f"robot model {model.name}: a passive joint carries a motor name")
    if len(set(model.passive_joints)) != len(model.passive_joints) or len(model.passive_joints) != 8:
        raise ValueError(f"robot model {model.name}: passive joints are missing or repeated")
    if model.foot_roll is not None and tuple(
        (model.motor_id_for(upper), model.motor_id_for(lower), sign) for upper, lower, sign in model.foot_roll.pairs
    ) != tuple(FOOT_ROLL_PAIR_IDS):
        raise ValueError(f"robot model {model.name}: foot-roll pairs are not the ankle motors {FOOT_ROLL_PAIR_IDS}")
    auxiliary = {model.names_by_id[joint.motor_id] for joint in AUXILIARY_JOINTS}
    if model.hold_joint_pos and set(model.hold_joint_pos) != auxiliary:
        raise ValueError(f"robot model {model.name}: hold targets must cover every auxiliary motor or none")
    for name, target in model.hold_joint_pos.items():
        lower, upper = MOTOR_LIMITS_BY_ID[model.motor_id_for(name)]
        if not lower < target < upper:
            raise ValueError(f"robot model {model.name}: hold target of {name} is outside its limits")
    for name, (lower, upper) in model.joint_limits.items():
        if not lower < model.default_joint_pos[name] < upper:
            raise ValueError(f"robot model {model.name}: default pose of {name} is outside its limits")
    if set(model.stop_limits) != names:
        raise ValueError(f"robot model {model.name}: stop limits do not cover every actuated joint")
    for name, (lower, upper) in model.stop_limits.items():
        if not lower < model.default_joint_pos[name] < upper:
            raise ValueError(f"robot model {model.name}: default pose of {name} is outside its stop limit")
        command_lower, command_upper = model.joint_limits[name]
        if not lower <= command_lower < command_upper <= upper:
            raise ValueError(f"robot model {model.name}: command limit of {name} is not inside its stop limit")


for _model_entry in (VER3,):
    _check(_model_entry)
    for _pose in ACTION_POSES:
        _check(replace(_model_entry, name=f"{_model_entry.name}:{_pose}",
                       default_joint_pos=action_pose(_model_entry.name, _pose)))
if set(JOINT_BY_ID) != set(VER3.joint_limits_by_id()):
    raise ValueError("robot models do not cover the SDK's leg motors")

__all__ = [
    "ARMATURE",
    "ARM_ACTION_MARGIN_RAD",
    "ARM_ACTION_SCALE_RAD",
    "ARM_MOTOR_IDS",
    "ACTION_POSES",
    "ACTION_REACH_SIGMA",
    "ACTION_SCALE_RAD",
    "ACTUATOR_PARAMETERS",
    "CONTROL_GAINS_BY_ID",
    "CONTROL_GAINS_BY_JOINT",
    "DEFAULT_ACTION_MARGIN_RAD",
    "FOOT_ROLL_ITERATIONS",
    "FOOT_ROLL_LIMIT_RAD",
    "FootRollClip",
    "JOINT_CONTROL_GAINS",
    "MAX_ACTION_SCALE_RAD",
    "MOTOR_PHYSICS",
    "NamedJoint",
    "PEAK_TORQUE",
    "RATED_TORQUE",
    "ROBOT_MODELS",
    "SDK_BELOW",
    "SDK_MIN",
    "SDK_PIN",
    "RUNNER_ACTION_CLIP",
    "RobotModel",
    "VELOCITY_LIMIT",
    "VER3",
    "VER3_MODELS",
    "action_limit_reach",
    "action_normalization",
    "action_pose",
    "arm_action_normalization",
    "actuator_parameters",
    "clip_foot_roll",
    "control_gains",
    "foot_roll",
    "named_joints",
    "robot_model",
    "sdk_version_problem",
]
