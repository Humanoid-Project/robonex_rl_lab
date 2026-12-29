import gymnasium as gym

gym.register(
    id="RoboNex-Ver3-Locomotion-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ver3_locomotion_v0_env_cfg:RoboNexVer3LocomotionV0EnvCfg",
        "rsl_rl_cfg_entry_point": "robonex_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:V3PPORunnerCfg",
    },
)

gym.register(
    id="RoboNex-Ver3-Locomotion-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ver3_locomotion_v1_env_cfg:RoboNexVer3LocomotionV1EnvCfg",
        "rsl_rl_cfg_entry_point": "robonex_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:V3ArmsPPORunnerCfg",
    },
)

gym.register(
    id="RoboNex-Ver3-Locomotion-v2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ver3_locomotion_v2_env_cfg:RoboNexVer3LocomotionV2EnvCfg",
        "rsl_rl_cfg_entry_point": "robonex_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:V3ArmsPPORunnerCfg",
    },
)

gym.register(
    id="RoboNex-Ver3-Locomotion-v3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ver3_locomotion_v3_env_cfg:RoboNexVer3LocomotionV3EnvCfg",
        "rsl_rl_cfg_entry_point": "robonex_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:V3ArmsPPORunnerCfg",
    },
)

gym.register(
    id="RoboNex-Ver3-Locomotion-v4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ver3_locomotion_v4_env_cfg:RoboNexVer3LocomotionV4EnvCfg",
        "rsl_rl_cfg_entry_point": "robonex_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:V3ArmsPPORunnerCfg",
    },
)

gym.register(
    id="RoboNex-Ver3-Locomotion-v5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ver3_locomotion_v5_env_cfg:RoboNexVer3LocomotionV5EnvCfg",
        "rsl_rl_cfg_entry_point": "robonex_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:V3ArmsTerrainCriticPPORunnerCfg",
    },
)

gym.register(
    id="RoboNex-Ver3-Locomotion-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ver3_locomotion_v5_env_cfg:RoboNexVer3LocomotionV5EnvCfg",
        "rsl_rl_cfg_entry_point": "robonex_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:V3ArmsTerrainBeliefPPORunnerCfg",
    },
)
