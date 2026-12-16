"""K1 Mission Race 단계별 태스크 등록."""

import gymnasium as gym

from . import agents

gym.register(
    id="Cyclo-Mission-Rough-K1-Rev1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:K1MissionRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1MissionRoughPPORunnerCfg",
    },
)

gym.register(
    id="Cyclo-Mission-Stairs-K1-Rev1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:K1MissionStairsEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1MissionStairsPPORunnerCfg",
    },
)

gym.register(
    id="Cyclo-Mission-Ball-K1-Rev1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ball_env_cfg:K1MissionBallEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1MissionBallPPORunnerCfg",
    },
)

gym.register(
    id="Cyclo-Mission-Hurdle-K1-Rev1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hurdle_env_cfg:K1MissionHurdleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1MissionHurdlePPORunnerCfg",
    },
)
