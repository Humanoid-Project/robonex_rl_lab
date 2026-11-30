# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND PolyForm-Noncommercial-1.0.0

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster
from isaaclab.terrains import HfRandomUniformTerrainCfg
from isaaclab.terrains.height_field import hf_terrains
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.warp import raycast_mesh

from .observations import gait_clock_phase
from .rewards import _bounded_square, _quat_apply, _saturate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GROUND_PROBE = "ground_probe"
RAY_START_Z = 50.0
STENCIL_M = 0.15
STENCIL_XY = ((0.0, 0.0), (STENCIL_M, 0.0), (-STENCIL_M, 0.0), (0.0, STENCIL_M), (0.0, -STENCIL_M))


def has_ground_probe(env) -> bool:
    sensors = getattr(getattr(env, "scene", None), "sensors", None) or {}
    return GROUND_PROBE in sensors


def ground_z(env: ManagerBasedRLEnv, xy: torch.Tensor) -> torch.Tensor:
    probe = env.scene[GROUND_PROBE]
    mesh = RayCaster.meshes[probe.cfg.mesh_prim_paths[0]]
    flat = xy.reshape(-1, 2)
    starts = torch.cat([flat, torch.full_like(flat[:, :1], RAY_START_Z)], dim=1)
    directions = torch.zeros_like(starts)
    directions[:, 2] = -1.0
    hits = raycast_mesh(starts, directions, mesh=mesh)[0][:, 2].to(xy.device).reshape(xy.shape[:-1])
    origin_z = env.scene.env_origins[:, 2].reshape(-1, *([1] * (xy.dim() - 2))).expand_as(hits)
    return torch.where(torch.isfinite(hits), hits, origin_z)


def _base_ground(env: ManagerBasedRLEnv, asset: Articulation) -> tuple[torch.Tensor, torch.Tensor]:
    cache = getattr(env, "_terrain_base_ground", None)
    if cache is None or cache[0] != env.common_step_counter:
        root_xy = asset.data.root_pos_w[:, :2]
        stencil = torch.tensor(STENCIL_XY, device=root_xy.device, dtype=root_xy.dtype)
        z = ground_z(env, root_xy.unsqueeze(1) + stencil)
        grad = torch.stack([z[:, 1] - z[:, 2], z[:, 3] - z[:, 4]], dim=1) / (2.0 * STENCIL_M)
        cache = env._terrain_base_ground = (env.common_step_counter, z.mean(dim=1), grad)
    return cache[1], cache[2]


def root_height_below_minimum(
    env: ManagerBasedRLEnv, minimum_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ground, _ = _base_ground(env, asset)
    return asset.data.root_pos_w[:, 2] - ground < minimum_height


def base_height_l2_bounded(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale: float = 0.0025,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ground, _ = _base_ground(env, asset)
    return _saturate(_bounded_square(asset.data.root_pos_w[:, 2] - ground - target_height, 2.0), scale)


def lin_vel_z_l2_bounded(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale: float = 0.04,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    _, grad = _base_ground(env, asset)
    vel = asset.data.root_lin_vel_w.clone()
    vel[:, 2] = vel[:, 2] - torch.sum(vel[:, :2] * grad, dim=1)
    vel_b = quat_apply_inverse(asset.data.root_quat_w, vel)
    return _saturate(_bounded_square(vel_b[:, 2], 2.0), scale)


def flat_orientation_l2_bounded(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale: float = 0.04,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    _, grad = _base_ground(env, asset)
    quat = asset.data.root_quat_w
    forward = _quat_apply(quat, torch.tensor([1.0, 0.0, 0.0], device=quat.device, dtype=quat.dtype).expand_as(quat[:, 1:]))
    heading = forward[:, :2] / torch.clamp(torch.linalg.norm(forward[:, :2], dim=1, keepdim=True), min=1e-6)
    grade = torch.sum(grad * heading, dim=1)
    band = grade / torch.sqrt(1.0 + torch.square(grade))
    gravity = asset.data.projected_gravity_b
    inside = torch.minimum(torch.maximum(gravity[:, 0], torch.clamp(band, max=0.0)), torch.clamp(band, min=0.0))
    error = _bounded_square(gravity[:, 0] - inside, 1.0) + _bounded_square(gravity[:, 1], 1.0)
    return _saturate(error, scale)


def sole_clearance(env: ManagerBasedRLEnv, body_pos: torch.Tensor, body_quat: torch.Tensor, sole_corners) -> torch.Tensor:
    quat = body_quat.unsqueeze(2)
    corners = torch.as_tensor(sole_corners, dtype=body_pos.dtype, device=body_pos.device)
    corners = corners.view(1, 1, -1, 3).expand(quat.shape[0], quat.shape[1], -1, -1)
    corner_w = body_pos.unsqueeze(2) + _quat_apply(quat.expand(-1, -1, corners.shape[2], -1), corners)
    return (corner_w[..., 2] - ground_z(env, corner_w[..., :2])).amin(dim=-1)


def feet_clearance_clock_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg,
    period: float,
    offset: list[float],
    sole_corners,
    stance_fraction: float = 0.55,
    scale: float = 0.0018,
    command_name: str | None = None,
    command_deadband: float = 0.05,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    body_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    foot_height = sole_clearance(env, body_pos, body_quat, sole_corners)
    global_phase = gait_clock_phase(env, period).unsqueeze(1)
    leg_phase = torch.cat([(global_phase + value) % 1.0 for value in offset], dim=-1)
    swing = torch.clamp(leg_phase - stance_fraction, min=0.0) / (1.0 - stance_fraction)
    window = torch.square(torch.sin(math.pi * swing))
    error = _bounded_square(foot_height - target_height, 1.0)
    penalty = _saturate(torch.sum(error * window, dim=1), scale)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        penalty = penalty * (torch.linalg.norm(command, dim=1) > command_deadband)
    return penalty


def scaled_noise_range(difficulty: float, amplitude_range, vertical_scale: float) -> tuple[float, float]:
    low, high = amplitude_range
    levels = int(round((low + difficulty * (high - low)) / vertical_scale, 9))
    return (-levels * vertical_scale, levels * vertical_scale)


@height_field_to_mesh
def random_uniform_scaled_terrain(difficulty: float, cfg) -> object:
    inner = cfg.replace(
        noise_range=scaled_noise_range(difficulty, cfg.amplitude_range, cfg.vertical_scale),
        noise_step=cfg.vertical_scale,
    )
    return hf_terrains.random_uniform_terrain.__wrapped__(difficulty, inner)


@configclass
class HfRandomUniformScaledTerrainCfg(HfRandomUniformTerrainCfg):
    function = random_uniform_scaled_terrain
    amplitude_range: tuple[float, float] = (0.0, 0.03)
    noise_range: tuple[float, float] = (-0.03, 0.03)
    noise_step: float = 0.001


def column_sub_terrains(generator) -> list[str]:
    names = list(generator.sub_terrains)
    total = sum(sub.proportion for sub in generator.sub_terrains.values())
    bounds, running = [], 0.0
    for sub in generator.sub_terrains.values():
        running += sub.proportion / total
        bounds.append(running)
    return [names[min(i for i, bound in enumerate(bounds) if col / generator.num_cols + 0.001 < bound)]
            for col in range(generator.num_cols)]


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.sum(value * mask) / torch.clamp(torch.sum(mask), min=1.0)


def terrain_levels_walk(
    env: ManagerBasedRLEnv,
    env_ids,
    promote_distance: float = 3.0,
    demote_fraction: float = 0.5,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
    asset: Articulation = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    command = env.command_manager.get_command(command_name)
    distance = torch.linalg.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    commanded = torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s
    move_up = distance > promote_distance
    move_down = (distance < commanded * demote_fraction) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    names = list(dict.fromkeys(column_sub_terrains(terrain.cfg.terrain_generator)))
    kinds = getattr(env, "_terrain_env_kinds", None)
    if kinds is None:
        index = {name: i for i, name in enumerate(names)}
        columns = column_sub_terrains(terrain.cfg.terrain_generator)
        table = torch.tensor([index[name] for name in columns], device=terrain.terrain_types.device)
        kinds = env._terrain_env_kinds = table[terrain.terrain_types]
    levels = terrain.terrain_levels.float()
    out = {"mean": levels.mean()}
    for i, name in enumerate(names):
        out[name] = _masked_mean(levels, (kinds == i).float())
    return out
