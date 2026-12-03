# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

import math

from isaaclab.utils import configclass

from ... import robot_contract_v3 as v3
from .ver3_locomotion_v2_env_cfg import RoboNexVer3LocomotionV2EnvCfg

HANG_POSE_DEG = {
    "left_shoulder_pitch_joint": 5.0,
    "left_shoulder_roll_joint": -10.0,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": -80.0,
    "left_wrist_roll_joint": 0.0,
    "right_shoulder_pitch_joint": -5.0,
    "right_shoulder_roll_joint": 10.0,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 80.0,
    "right_wrist_roll_joint": 0.0,
}
HANG_POSE = {name: round(math.radians(deg), 6) for name, deg in HANG_POSE_DEG.items()}
HANG_SWING_AMPLITUDE = 0.25


def add_hang_pose(cfg, pose=None, amplitude=None) -> None:
    pose = HANG_POSE if pose is None else pose
    amplitude = HANG_SWING_AMPLITUDE if amplitude is None else amplitude
    if set(pose) != set(v3.ARM_JOINTS):
        raise ValueError(f"hang pose joints {sorted(pose)} differ from the arm joints {sorted(v3.ARM_JOINTS)}")
    for name, value in pose.items():
        low, high = cfg.actions.arm_pos.clip[name]
        if not low <= value <= high:
            raise ValueError(f"hang pose {name} = {value} is outside the arm action clip ({low}, {high})")
    cfg.actions.arm_pos.offset = dict(pose)
    params = cfg.rewards.joint_deviation_arms.params
    params["pose"] = dict(pose)
    params["amplitude"] = amplitude


@configclass
class RoboNexVer3LocomotionV3EnvCfg(RoboNexVer3LocomotionV2EnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_hang_pose(self)
