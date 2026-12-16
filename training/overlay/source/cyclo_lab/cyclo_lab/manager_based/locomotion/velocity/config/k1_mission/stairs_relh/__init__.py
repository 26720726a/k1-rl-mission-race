"""Stairs-RelH 태스크 등록 (기존 MIS/__init__.py 수정 없이 import_packages 자동 import 로 등록)."""

import gymnasium as gym

gym.register(
    id="Cyclo-Mission-Stairs-RelH-K1-Rev1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_relh_env_cfg:K1MissionStairsRelHEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:K1MissionStairsRelHPPORunnerCfg",
    },
)
