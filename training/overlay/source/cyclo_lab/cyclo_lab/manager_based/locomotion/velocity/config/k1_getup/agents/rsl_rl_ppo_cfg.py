"""K1 기상 PPO 설정: 보행 정책과 같은 네트워크(관측·행동 동일), 로그만 분리."""

from isaaclab.utils import configclass

from cyclo_lab.manager_based.locomotion.velocity.config.k1_rev1.agents.rsl_rl_ppo_cfg import K1Rev1FlatPPORunnerCfg


@configclass
class K1GetupPPORunnerCfg(K1Rev1FlatPPORunnerCfg):
    experiment_name = "k1_getup"
    max_iterations = 5000
    save_interval = 500
