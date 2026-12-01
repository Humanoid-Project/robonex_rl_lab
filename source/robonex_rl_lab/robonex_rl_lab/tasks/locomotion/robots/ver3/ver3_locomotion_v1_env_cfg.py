# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND PolyForm-Noncommercial-1.0.0

import copy

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import (
    HfInvertedPyramidSlopedTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPlaneTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    TerrainGeneratorCfg,
    TerrainImporterCfg,
)
from isaaclab.utils import configclass

from ... import mdp
from ... import robot_contract_v3 as v3
from ...mdp import terrain as terrain_mdp
from ..ver2.ver2_locomotion_v0_env_cfg import CurriculumCfg, RewardsCfg, RoboNexWalkingSceneCfg, TerminationsCfg
from .ver3_locomotion_v0_env_cfg import ARM_TARGET_MARGIN_RAD, RoboNexVer3LocomotionV0EnvCfg

TILE_M = 8.0
NUM_ROWS = 10
NUM_COLS = 20
BORDER_M = 20.0
HORIZONTAL_SCALE = 0.1
VERTICAL_SCALE = 0.001
SLOPE_THRESHOLD = 0.75
NOISE_MAX_M = 0.03
SLOPE_MAX = 0.27
SLOPE_PLATFORM_M = 1.5
STEP_HEIGHT_MAX_M = 0.03
STEP_WIDTH_M = 0.35
STAIRS_PLATFORM_M = 2.0
STAIRS_BORDER_M = 1.0
PROPORTIONS = {"flat": 0.15, "rough": 0.25, "slope_up": 0.15, "slope_down": 0.15, "stairs_up": 0.15,
               "stairs_down": 0.15}
PROMOTE_DISTANCE = 3.0
DEMOTE_FRACTION = 0.5
MAX_INIT_TERRAIN_LEVEL = 2
GPU_MAX_RIGID_PATCH_COUNT = 10 * 2**15

ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(TILE_M, TILE_M),
    border_width=BORDER_M,
    num_rows=NUM_ROWS,
    num_cols=NUM_COLS,
    horizontal_scale=HORIZONTAL_SCALE,
    vertical_scale=VERTICAL_SCALE,
    slope_threshold=SLOPE_THRESHOLD,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum=True,
    seed=0,
    sub_terrains={
        "flat": MeshPlaneTerrainCfg(proportion=PROPORTIONS["flat"]),
        "rough": terrain_mdp.HfRandomUniformScaledTerrainCfg(
            proportion=PROPORTIONS["rough"], amplitude_range=(0.0, NOISE_MAX_M),
            noise_range=(-NOISE_MAX_M, NOISE_MAX_M), noise_step=VERTICAL_SCALE, border_width=0.25,
        ),
        "slope_up": HfInvertedPyramidSlopedTerrainCfg(
            proportion=PROPORTIONS["slope_up"], slope_range=(0.0, SLOPE_MAX), platform_width=SLOPE_PLATFORM_M,
            border_width=0.25,
        ),
        "slope_down": HfPyramidSlopedTerrainCfg(
            proportion=PROPORTIONS["slope_down"], slope_range=(0.0, SLOPE_MAX), platform_width=SLOPE_PLATFORM_M,
            border_width=0.25,
        ),
        "stairs_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=PROPORTIONS["stairs_up"], step_height_range=(0.0, STEP_HEIGHT_MAX_M), step_width=STEP_WIDTH_M,
            platform_width=STAIRS_PLATFORM_M, border_width=STAIRS_BORDER_M, holes=False,
        ),
        "stairs_down": MeshPyramidStairsTerrainCfg(
            proportion=PROPORTIONS["stairs_down"], step_height_range=(0.0, STEP_HEIGHT_MAX_M),
            step_width=STEP_WIDTH_M, platform_width=STAIRS_PLATFORM_M, border_width=STAIRS_BORDER_M, holes=False,
        ),
    },
)


ARM_ACTION_SCALE = 0.25
ARM_CLIP_MARGIN_RAD = ARM_TARGET_MARGIN_RAD
ARM_ACTION_OFFSETS = {name: 0.0 for name in v3.ARM_JOINTS}
ARM_ACTION_SCALES = {name: ARM_ACTION_SCALE for name in v3.ARM_JOINTS}
ARM_ACTION_CLIPS = {
    name: (round(low + ARM_CLIP_MARGIN_RAD, 6), round(high - ARM_CLIP_MARGIN_RAD, 6))
    for name, (low, high) in v3.ARM_LIMITS.items()
}
ARM_MIRROR_SIGNS = v3.urdf_mirror_signs(v3.ARM_JOINTS)

ARM_DEVIATION_WEIGHT = -0.5
ARM_DEVIATION_JOINT_WEIGHTS = {
    ".*_shoulder_pitch_joint": 4.0,
    ".*_shoulder_roll_joint": 1.0,
    ".*_shoulder_yaw_joint": 1.0,
    ".*_elbow_joint": 1.0,
    ".*_wrist_roll_joint": 1.0,
}
ARM_SWING_AMPLITUDE = 0.0
ARM_SWING_SPEED_REF = 0.5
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
        func=mdp.arm_pose_tracking_l2,
        weight=ARM_DEVIATION_WEIGHT,
        params={
            "asset_cfg": _arm_joints(),
            "period": policy.gait_phase.params["period"],
            "joint_weights": dict(ARM_DEVIATION_JOINT_WEIGHTS),
            "amplitude": ARM_SWING_AMPLITUDE,
            "speed_ref": ARM_SWING_SPEED_REF,
            "command_name": "base_velocity",
        },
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
class RoboNexWalkingRoughSceneCfg(RoboNexWalkingSceneCfg):
    ground = None

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,
        max_init_terrain_level=MAX_INIT_TERRAIN_LEVEL,
        collision_group=-1,
        physics_material=RoboNexWalkingSceneCfg().ground.spawn.physics_material,
        visual_material=None,
        debug_vis=False,
    )

    ground_probe = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        mesh_prim_paths=["/World/ground"],
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.0, 0.0)),
        debug_vis=False,
    )


@configclass
class RoughRewardsCfg(RewardsCfg):
    flat_orientation = RewardsCfg().flat_orientation.replace(func=terrain_mdp.flat_orientation_l2_bounded)
    base_height = RewardsCfg().base_height.replace(func=terrain_mdp.base_height_l2_bounded)
    lin_vel_z = RewardsCfg().lin_vel_z.replace(func=terrain_mdp.lin_vel_z_l2_bounded)
    feet_clearance = RewardsCfg().feet_clearance.replace(func=terrain_mdp.feet_clearance_clock_l2)


@configclass
class RoughTerminationsCfg(TerminationsCfg):
    fall_down = TerminationsCfg().fall_down.replace(func=terrain_mdp.root_height_below_minimum)


@configclass
class RoughCurriculumCfg(CurriculumCfg):
    terrain_levels = CurrTerm(
        func=terrain_mdp.terrain_levels_walk,
        params={"promote_distance": PROMOTE_DISTANCE, "demote_fraction": DEMOTE_FRACTION},
    )


@configclass
class _RoughTerrainEnvCfg(RoboNexVer3LocomotionV0EnvCfg):
    scene: RoboNexWalkingRoughSceneCfg = RoboNexWalkingRoughSceneCfg(num_envs=512, env_spacing=4.0)
    rewards: RoughRewardsCfg = RoughRewardsCfg()
    terminations: RoughTerminationsCfg = RoughTerminationsCfg()
    curriculum: RoughCurriculumCfg = RoughCurriculumCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.physx.gpu_max_rigid_patch_count = GPU_MAX_RIGID_PATCH_COUNT


@configclass
class RoboNexVer3LocomotionV1EnvCfg(_RoughTerrainEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_arm_actions(self)
