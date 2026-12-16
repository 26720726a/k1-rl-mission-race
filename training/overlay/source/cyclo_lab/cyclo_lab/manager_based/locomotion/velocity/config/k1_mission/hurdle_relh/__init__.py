"""Hurdle-RelH 태스크 등록 (기존 파일 수정 없이 import_packages 자동 import 로 등록)."""

import gymnasium as gym

gym.register(
    id="Cyclo-Mission-Hurdle-RelH-K1-Rev1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hurdle_relh_env_cfg:K1MissionHurdleRelHEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:K1MissionHurdleRelHPPORunnerCfg",
    },
)

gym.register(
    id="Cyclo-Mission-Hurdle-RelH-K1-Rev1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hurdle_relh_env_cfg:K1MissionHurdleRelHEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:K1MissionHurdleRelHPPORunnerCfg",
    },
)
