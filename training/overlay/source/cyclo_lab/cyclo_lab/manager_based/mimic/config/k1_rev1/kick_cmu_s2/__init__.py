"""KickCMU stage-2 task registration (imported automatically by import_packages; no existing file changed).

Stage 2 aims the stage-1 kick: ball / goal rewards, standing-pose starts, alignment errors, delay
randomization. Resume from a stage-1 checkpoint (same observation sizes and networks).

The task ids must be string literals: train.py / play.py look for them in the source
(scripts/reinforcement_learning/rsl_rl/cli_args.py validate_task_exists) before Isaac Sim starts.
"""

import gymnasium as gym

gym.register(
    id="Cyclo-Mimic-K1-Rev1-KickCMU-S2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_cmu_s2_env_cfg:K1Rev1KickCMUS2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:K1Rev1KickCMUS2PPORunnerCfg",
    },
)

gym.register(
    id="Cyclo-Mimic-K1-Rev1-KickCMU-S2-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.kick_cmu_s2_env_cfg:K1Rev1KickCMUS2PlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:K1Rev1KickCMUS2PPORunnerCfg",
    },
)
