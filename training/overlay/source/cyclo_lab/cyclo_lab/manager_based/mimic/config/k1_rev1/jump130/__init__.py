"""Jump130 task registration (imported automatically by import_packages; no existing file changed).

Agent settings are the existing mimic PPO config, as for the Jump task.  With an
empty experiment_name the log folder becomes logs/rsl_rl/cyclo_mimic_k1_rev1_jump130.
"""

import gymnasium as gym

import cyclo_lab.manager_based.mimic.config.k1_rev1.agents as agents

gym.register(
    id="Cyclo-Mimic-K1-Rev1-Jump130-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump130_env_cfg:K1Rev1Jump130EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1Rev1MimicPPORunnerCfg",
    },
)

gym.register(
    id="Cyclo-Mimic-K1-Rev1-Jump130-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.jump130_env_cfg:K1Rev1Jump130PlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:K1Rev1MimicPPORunnerCfg",
    },
)
