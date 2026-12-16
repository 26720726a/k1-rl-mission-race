"""Stairs-Alt: Stairs-RelH 상속 + 명령 분포 상향 + 보폭 보상 #28.

목표: 한 칸에 두 발을 모두 올리지 않고 왼발 n -> 오른발 n+1 -> 왼발 n+2 로 번갈아 오른다.

바뀌는 것 (이외 전부 K1MissionStairsRelHEnvCfg 그대로: #1-#27, 지형, 커리큘럼, 종료, 관측, 행동):
  * 명령 lin_vel_x (0.3, 0.5) -> (0.5, 0.7).  resampling_time_range (20,20), rel_standing_envs 0.1 은 부모 값 유지.
  * step_length (신규 #28) 가중치 +0.5, 목표 d = 0.30 m (= 계단 tread), 폭 var = 0.01,
    직전 공중시간 >= min_air_time(0.2 s) 인 첫 접지에만 보상.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..stairs_relh.stairs_relh_env_cfg import K1MissionStairsRelHEnvCfg
from . import mdp as alt_mdp


@configclass
class K1MissionStairsAltEnvCfg(K1MissionStairsRelHEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 0.7)
        self.rewards.step_length = RewTerm(
            func=alt_mdp.step_length,
            weight=0.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
                "command_name": "base_velocity",
                "stand_threshold": 0.1,
                "target": 0.30,
                "var": 0.01,
                "min_air_time": 0.2,
            },
        )
