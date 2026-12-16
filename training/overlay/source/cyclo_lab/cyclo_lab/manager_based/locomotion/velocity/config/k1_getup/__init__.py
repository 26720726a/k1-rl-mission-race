"""K1 기상(get-up) 태스크 등록."""

import gymnasium as gym

from . import agents

gym.register(
    id="Cyclo-Getup-K1-Rev1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.getup_env_cfg:K1GetupEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1GetupPPORunnerCfg",
    },
)

gym.register(
    id="Cyclo-Getup-K1-Rev1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.getup_env_cfg:K1GetupEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1GetupPPORunnerCfg",
    },
)
