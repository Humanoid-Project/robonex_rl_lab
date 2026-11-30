# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND PolyForm-Noncommercial-1.0.0

from isaaclab.managers import CurriculumTermCfg as CurrTerm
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

from .mdp import terrain as terrain_mdp
from .robonex_walking_v2_env_cfg import CurriculumCfg, RewardsCfg, RoboNexWalkingSceneCfg, TerminationsCfg
from .robonex_walking_v3_env_cfg import RoboNexWalkingV3EnvCfg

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
class RoboNexWalkingV3RoughEnvCfg(RoboNexWalkingV3EnvCfg):
    scene: RoboNexWalkingRoughSceneCfg = RoboNexWalkingRoughSceneCfg(num_envs=512, env_spacing=4.0)
    rewards: RoughRewardsCfg = RoughRewardsCfg()
    terminations: RoughTerminationsCfg = RoughTerminationsCfg()
    curriculum: RoughCurriculumCfg = RoughCurriculumCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.physx.gpu_max_rigid_patch_count = GPU_MAX_RIGID_PATCH_COUNT
