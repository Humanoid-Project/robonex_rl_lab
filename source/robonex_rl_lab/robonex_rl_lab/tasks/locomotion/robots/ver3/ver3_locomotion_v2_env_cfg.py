# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND PolyForm-Noncommercial-1.0.0

import isaaclab.sim as sim_utils
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from ... import mdp
from .ver3_locomotion_v1_env_cfg import RoboNexVer3LocomotionV1EnvCfg

MAX_DEPENETRATION_VELOCITY = 1.0
BAD_ORIENTATION_RAD = 0.8
UNDESIRED_CONTACT_BODIES = "(?!.*_ankle_(pitch|roll)_link$).*"
UNDESIRED_CONTACT_THRESHOLD_N = 1.0
UNDESIRED_CONTACT_WEIGHT = -1.0
HAND_LEG_FILTER_LINKS = ("hip_yaw_link", "hip_pitch_link", "hip_roll_link", "knee_pitch_link", "knee_coupler_link",
                         "knee_link")


def add_self_collision_terms(cfg) -> None:
    spawn = cfg.scene.robot.spawn
    spawn.articulation_props.enabled_self_collisions = True
    spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=MAX_DEPENETRATION_VELOCITY)
    cfg.terminations.illegal_contact = None
    cfg.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": BAD_ORIENTATION_RAD})
    setattr(cfg.scene, mdp.BODY_CONTACT_SENSOR, ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=cfg.decimation,
        track_air_time=False,
        debug_vis=False,
    ))
    cfg.rewards.undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=UNDESIRED_CONTACT_WEIGHT,
        params={
            "threshold": UNDESIRED_CONTACT_THRESHOLD_N,
            "sensor_cfg": SceneEntityCfg(mdp.BODY_CONTACT_SENSOR, body_names=[UNDESIRED_CONTACT_BODIES]),
        },
    )
    for side in ("left", "right"):
        setattr(cfg.scene, mdp.HAND_LEG_SENSORS[side], ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/%s_wrist_roll_link" % side,
            history_length=cfg.decimation,
            track_air_time=False,
            debug_vis=False,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/%s_%s" % (side, link) for link in HAND_LEG_FILTER_LINKS],
        ))


@configclass
class RoboNexVer3LocomotionV2EnvCfg(RoboNexVer3LocomotionV1EnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_self_collision_terms(self)
