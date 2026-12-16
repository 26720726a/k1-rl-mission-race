"""Stairs-RelH PPO 설정: 기존 mission PPO cfg 상속, experiment_name 만 변경."""

from isaaclab.utils import configclass

from ..agents.rsl_rl_ppo_cfg import K1MissionStairsPPORunnerCfg


@configclass
class K1MissionStairsRelHPPORunnerCfg(K1MissionStairsPPORunnerCfg):
    experiment_name = "k1_mission_stairs_relh"
