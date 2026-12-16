"""PPO settings of KickCMU S3: the mimic PPO config, logged next to stage 1 so --resume finds it."""

from isaaclab.utils import configclass

from cyclo_lab.manager_based.mimic.config.k1_rev1.agents.rsl_rl_ppo_cfg import K1Rev1MimicPPORunnerCfg


@configclass
class K1Rev1KickCMUS3PPORunnerCfg(K1Rev1MimicPPORunnerCfg):
    # logs/rsl_rl/cyclo_mimic_k1_rev1_kickcmu/<time>_s3 (stage-1 and stage-2 runs are in the same folder)
    experiment_name = "cyclo_mimic_k1_rev1_kickcmu"
    run_name = "s3"
