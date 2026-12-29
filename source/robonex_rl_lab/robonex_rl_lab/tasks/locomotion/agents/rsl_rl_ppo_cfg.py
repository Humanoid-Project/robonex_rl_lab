# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# Modifications Copyright 2026 RoboNex.
#
# SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

import dataclasses

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)
from robonex_rl_lab.assets.robots.robonex import RUNNER_ACTION_CLIP
from robonex_rl_lab.algorithms import SmoothPPO, TerrainBeliefActorCritic, TerrainBeliefPPO

from ..mdp import symmetry


@configclass
class SmoothPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = SmoothPPO.__name__
    hf_gyro_coef: float = 0.0
    lcp_coef: float = 0.0
    action_scales: dict[str, float] | None = None
    hf_freqs: tuple[float, ...] = (12.5, 18.75, 25.0)
    step_dt: float = 0.02
    hf_eps: float = 0.05
    hf_samples: int = 2048
    hf_closed_loop: bool = False
    hf_damping: float = 0.05


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 6000
    save_interval = 100
    experiment_name = "robonex_rl_lab"
    clip_actions = RUNNER_ACTION_CLIP
    obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}

    policy = RslRlPpoActorCriticCfg(
        init_noise_std = 1.0,
        noise_std_type = "log",
        actor_obs_normalization = True,
        critic_obs_normalization = True,
        actor_hidden_dims = [256, 128, 128],
        critic_hidden_dims = [256, 128, 128],
        activation = "elu",
    )

    algorithm = SmoothPpoAlgorithmCfg(
        hf_gyro_coef = 0.0375,
        hf_closed_loop = True,
        lcp_coef = 0.0,
        value_loss_coef = 1.0,
        use_clipped_value_loss = True,
        clip_param = 0.2,
        entropy_coef = 0.008,
        num_learning_epochs = 5,
        num_mini_batches = 4,
        learning_rate = 1.0e-3,
        schedule = "adaptive",
        gamma = 0.99,
        lam = 0.95,
        desired_kl = 0.01,
        max_grad_norm = 1.0,
        symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation = True,
            use_mirror_loss = False,
            data_augmentation_func = symmetry.compute_symmetric_states,
        ),
    )


@configclass
class V2EduPPORunnerCfg(PPORunnerCfg):

    experiment_name = "robonex_walking_v2_edu"


@configclass
class V3PPORunnerCfg(V2EduPPORunnerCfg):
    experiment_name = "robonex_walking_v3"


@configclass
class SmoothArmsPpoAlgorithmCfg(SmoothPpoAlgorithmCfg):
    action_term: tuple = ("joint_pos", "arm_pos")


@configclass
class V3ArmsPPORunnerCfg(V3PPORunnerCfg):
    def __post_init__(self):
        values = {field.name: getattr(self.algorithm, field.name) for field in dataclasses.fields(self.algorithm)}
        self.algorithm = SmoothArmsPpoAlgorithmCfg(**values)


@configclass
class V3ArmsTerrainCriticPPORunnerCfg(V3ArmsPPORunnerCfg):
    obs_groups = {"policy": ["policy"], "critic": ["policy", "critic", "critic_terrain"]}


@configclass
class TerrainBeliefActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = TerrainBeliefActorCritic.__name__
    belief_encoder_dims: list[int] = [256]
    belief_feature_dim: int = 128
    belief_gru_dims: list[int] = [64, 32]
    belief_decoder_dim: int = 128
    belief_refine_limit: float = 0.25
    belief_map_scale: float = 0.1
    belief_map_center: float = 0.44
    belief_velocity_scale: float = 0.5
    belief_confidence_sigma: float = 0.05


@configclass
class TerrainBeliefPpoAlgorithmCfg(SmoothArmsPpoAlgorithmCfg):
    class_name: str = TerrainBeliefPPO.__name__
    belief_learning_rate: float = 1.0e-3
    belief_epochs: int = 2
    belief_mini_batches: int = 4
    belief_max_grad_norm: float = 1.0
    belief_grid_shape: tuple[int, int] = (11, 17)


@configclass
class V3ArmsTerrainBeliefPPORunnerCfg(V3ArmsTerrainCriticPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        policy = {field.name: getattr(self.policy, field.name) for field in dataclasses.fields(self.policy)}
        policy.pop("class_name")
        self.policy = TerrainBeliefActorCriticCfg(**policy)
        values = {field.name: getattr(self.algorithm, field.name) for field in dataclasses.fields(self.algorithm)}
        values.pop("class_name")
        values["symmetry_cfg"] = self.algorithm.symmetry_cfg.replace(
            data_augmentation_func=symmetry.compute_symmetric_states_with_belief)
        self.algorithm = TerrainBeliefPpoAlgorithmCfg(**values)
