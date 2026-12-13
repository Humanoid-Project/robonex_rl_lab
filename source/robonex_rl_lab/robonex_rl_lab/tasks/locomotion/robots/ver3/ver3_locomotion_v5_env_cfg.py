# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from ... import mdp
from .ver3_locomotion_v4_env_cfg import RoboNexVer3LocomotionV4EnvCfg

HEIGHT_SCANNER = "height_scanner"
CRITIC_TERRAIN_GROUP = "critic_terrain"
HEIGHT_SCAN_RESOLUTION_M = 0.1
HEIGHT_SCAN_SIZE_M = (1.6, 1.0)
HEIGHT_SCAN_START_Z_M = 20.0
HEIGHT_SCAN_OFFSET_M = 0.5
HEIGHT_SCAN_CLIP_M = (-1.0, 1.0)
HEIGHT_SCAN_UPDATE_PERIOD_S = 0.0
CRITIC_TERRAIN_HISTORY_LENGTH = 1


@configclass
class CriticTerrainCfg(ObsGroup):
    height_scan = ObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg(HEIGHT_SCANNER), "offset": HEIGHT_SCAN_OFFSET_M},
        clip=HEIGHT_SCAN_CLIP_M,
    )

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True
        self.history_length = CRITIC_TERRAIN_HISTORY_LENGTH


def add_critic_height_scan(cfg) -> None:
    setattr(cfg.scene, HEIGHT_SCANNER, RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, HEIGHT_SCAN_START_Z_M)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=HEIGHT_SCAN_RESOLUTION_M, size=HEIGHT_SCAN_SIZE_M),
        mesh_prim_paths=["/World/ground"],
        update_period=HEIGHT_SCAN_UPDATE_PERIOD_S,
        debug_vis=False,
    ))
    setattr(cfg.observations, CRITIC_TERRAIN_GROUP, CriticTerrainCfg())


@configclass
class RoboNexVer3LocomotionV5EnvCfg(RoboNexVer3LocomotionV4EnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        add_critic_height_scan(self)
