"""Stairs-Alt PPO 설정: Stairs-RelH PPO cfg 상속, experiment_name 만 변경."""

from isaaclab.utils import configclass

from ..stairs_relh.agents import K1MissionStairsRelHPPORunnerCfg


@configclass
class K1MissionStairsAltPPORunnerCfg(K1MissionStairsRelHPPORunnerCfg):
    experiment_name = "k1_mission_stairs_alt"
