"""Stairs-Alt2 PPO 설정: Stairs-Alt PPO cfg 상속, experiment_name 만 변경."""

from isaaclab.utils import configclass

from ..stairs_alt.agents import K1MissionStairsAltPPORunnerCfg


@configclass
class K1MissionStairsAlt2PPORunnerCfg(K1MissionStairsAltPPORunnerCfg):
    experiment_name = "k1_mission_stairs_alt2"
