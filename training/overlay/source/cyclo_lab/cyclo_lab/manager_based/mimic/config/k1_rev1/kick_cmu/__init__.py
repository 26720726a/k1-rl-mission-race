"""KickCMU task registration (imported automatically by import_packages; no existing file changed).

Stage 1 (reference tracking) of the CMU 74_06 kick, clip cmu_kick_right_74_06_e154_k34.
Agent settings are the existing mimic PPO config, as for KickRight.  With an empty
experiment_name the log folder becomes logs/rsl_rl/cyclo_mimic_k1_rev1_kickcmu.
"""

import gymnasium as gym

import cyclo_lab.manager_based.mimic.config.k1_rev1.agents as agents

gym.register(
    id="Cyclo-Mimic-K1-Rev1-KickCMU",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_cmu_env_cfg:K1Rev1KickCMUEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1Rev1MimicPPORunnerCfg",
    },
)

gym.register(
    id="Cyclo-Mimic-K1-Rev1-KickCMU-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_cmu_env_cfg:K1Rev1KickCMUPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1Rev1MimicPPORunnerCfg",
    },
)
