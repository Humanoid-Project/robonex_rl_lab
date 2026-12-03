# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

import math

from isaaclab.utils import configclass

from .ver3_locomotion_v2_env_cfg import RoboNexVer3LocomotionV2EnvCfg
from .ver3_locomotion_v3_env_cfg import HANG_POSE_DEG, add_hang_pose

TUCK_POSE_DEG = {**HANG_POSE_DEG, "left_shoulder_roll_joint": -7.0, "right_shoulder_roll_joint": 7.0}
TUCK_POSE = {name: round(math.radians(deg), 6) for name, deg in TUCK_POSE_DEG.items()}
TUCK_SWING_AMPLITUDE = 0.15


@configclass
class RoboNexVer3LocomotionV4EnvCfg(RoboNexVer3LocomotionV2EnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_hang_pose(self, TUCK_POSE, TUCK_SWING_AMPLITUDE)
