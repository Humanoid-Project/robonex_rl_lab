import gymnasium as gym

gym.register(
    id="RoboNex-Ver2-Locomotion-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ver2_locomotion_v0_env_cfg:RoboNexVer2LocomotionV0EnvCfg",
        "rsl_rl_cfg_entry_point": "robonex_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:V2EduPPORunnerCfg",
    },
)
