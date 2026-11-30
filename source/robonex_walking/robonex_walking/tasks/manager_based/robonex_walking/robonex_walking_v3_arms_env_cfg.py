# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND PolyForm-Noncommercial-1.0.0

import copy

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp
from . import robot_contract_v3 as v3
from .robonex_walking_v3_env_cfg import ARM_TARGET_MARGIN_RAD, RoboNexWalkingV3EnvCfg
from .robonex_walking_v3_rough_env_cfg import RoboNexWalkingV3RoughEnvCfg

ARM_ACTION_SCALE = 0.25
ARM_CLIP_MARGIN_RAD = ARM_TARGET_MARGIN_RAD
ARM_ACTION_OFFSETS = {name: 0.0 for name in v3.ARM_JOINTS}
ARM_ACTION_SCALES = {name: ARM_ACTION_SCALE for name in v3.ARM_JOINTS}
ARM_ACTION_CLIPS = {
    name: (round(low + ARM_CLIP_MARGIN_RAD, 6), round(high - ARM_CLIP_MARGIN_RAD, 6))
    for name, (low, high) in v3.ARM_LIMITS.items()
}
ARM_MIRROR_SIGNS = v3.urdf_mirror_signs(v3.ARM_JOINTS)

ARM_DEVIATION_WEIGHT = -0.1
ARM_DEVIATION_SCALE = 1.0
YAW_MOMENTUM_WEIGHT = 0.0
YAW_MOMENTUM_SCALE = 0.04

ARM_OBSERVATIONS = (("joint_pos_rel", "arm_joint_pos_rel"), ("joint_vel_rel", "arm_joint_vel_rel"))
ARM_TWIN_TERMS = (
    ("action_rate", "term_name"),
    ("action_smoothness", "term_name"),
    ("target_clip_excess", "term_name"),
    ("joint_pos_limits", "asset_cfg"),
    ("joint_vel", "asset_cfg"),
    ("joint_acc", "asset_cfg"),
    ("energy", "asset_cfg"),
)


def _arm_joints():
    return SceneEntityCfg("robot", joint_names=list(v3.ARM_JOINTS), preserve_order=True)


def _arm_twin(term, key):
    twin = copy.deepcopy(term)
    twin.params = dict(twin.params)
    twin.params[key] = "arm_pos" if key == "term_name" else _arm_joints()
    return twin


def add_arm_actions(cfg) -> None:
    if cfg.model_variant != "full":
        raise ValueError(f"the arms task needs the full ver3 model, got variant {cfg.model_variant!r}")
    legs = cfg.actions.joint_pos
    cfg.actions.arm_pos = mdp.ArmJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(v3.ARM_JOINTS),
        preserve_order=True,
        offset=dict(ARM_ACTION_OFFSETS),
        scale=dict(ARM_ACTION_SCALES),
        clip=dict(ARM_ACTION_CLIPS),
        use_default_offset=False,
        max_speed=legs.max_speed,
        max_accel=legs.max_accel,
        slew_enabled=legs.slew_enabled,
        actuation_delay_substeps=legs.actuation_delay_substeps,
        mirror_signs=dict(ARM_MIRROR_SIGNS),
    )
    cfg.events.arm_target = None

    policy = cfg.observations.policy
    for leg_name, arm_name in ARM_OBSERVATIONS:
        term = copy.deepcopy(getattr(policy, leg_name))
        term.params = dict(term.params)
        term.params["asset_cfg"] = _arm_joints()
        setattr(policy, arm_name, term)

    r = cfg.rewards
    r.joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1_bounded,
        weight=ARM_DEVIATION_WEIGHT,
        params={"asset_cfg": _arm_joints(), "scale": ARM_DEVIATION_SCALE},
    )
    for name, key in ARM_TWIN_TERMS:
        setattr(r, name + "_arms", _arm_twin(getattr(r, name), key))
    r.torque_overrun_arms = _arm_twin(r.torque_overrun, "asset_cfg")
    r.torque_overrun_arms.params["rated_standstill"] = dict(v3.ARM_RATED_TORQUE)
    r.torque_overrun_arms.params["rated_spinning"] = dict(v3.ARM_RATED_TORQUE)
    r.yaw_angular_momentum = RewTerm(
        func=mdp.yaw_angular_momentum_l2,
        weight=YAW_MOMENTUM_WEIGHT,
        params={"scale": YAW_MOMENTUM_SCALE},
    )


@configclass
class RoboNexWalkingV3ArmsEnvCfg(RoboNexWalkingV3EnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_arm_actions(self)


@configclass
class RoboNexWalkingV3ArmsRoughEnvCfg(RoboNexWalkingV3RoughEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_arm_actions(self)
