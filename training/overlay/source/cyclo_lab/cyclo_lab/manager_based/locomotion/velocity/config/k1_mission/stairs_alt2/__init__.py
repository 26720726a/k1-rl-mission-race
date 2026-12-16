"""Stairs-Alt2 태스크 등록 (기존 MIS/__init__.py, stairs_alt/ 수정 없음)."""

import gymnasium as gym

gym.register(
    id="Cyclo-Mission-Stairs-Alt2-K1-Rev1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_alt2_env_cfg:K1MissionStairsAlt2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:K1MissionStairsAlt2PPORunnerCfg",
    },
)
