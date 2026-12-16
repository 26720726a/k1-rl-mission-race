"""단계별 PPO 설정. 기존 평지 K1 설정을 상속하고 로그 폴더 이름만 분리."""

from isaaclab.utils import configclass

from cyclo_lab.manager_based.locomotion.velocity.config.k1_rev1.agents.rsl_rl_ppo_cfg import (
    K1Rev1FlatPPORunnerCfg,
)


@configclass
class K1MissionRoughPPORunnerCfg(K1Rev1FlatPPORunnerCfg):
    experiment_name = "k1_mission_rough"
    max_iterations = 3000


@configclass
class K1MissionStairsPPORunnerCfg(K1Rev1FlatPPORunnerCfg):
    experiment_name = "k1_mission_stairs"
    max_iterations = 4000


@configclass
class K1MissionBallPPORunnerCfg(K1Rev1FlatPPORunnerCfg):
    experiment_name = "k1_mission_ball"
    max_iterations = 3000


@configclass
class K1MissionHurdlePPORunnerCfg(K1Rev1FlatPPORunnerCfg):
    experiment_name = "k1_mission_hurdle"
    max_iterations = 4000
