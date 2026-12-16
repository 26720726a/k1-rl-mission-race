"""Stairs-RelH: 기존 Stairs env 상속 + 계단용 보상 2개 변경.

바뀌는 것 (이외 전부 K1MissionStairsEnvCfg 그대로):
  * undesired_contacts 가중치 -1.0 -> -2.0 (수식·파라미터 유지)
  * feet_stumble (신규) 가중치 -1.0, 발 = ``.*_ankle_roll_link``
base_height / feet_clearance 는 기존 Stairs(RayCaster 지형 상대 버전) 그대로.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..stairs_env_cfg import K1MissionStairsEnvCfg
from . import mdp as relh_mdp


@configclass
class K1MissionStairsRelHEnvCfg(K1MissionStairsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 계단 지형 커리큘럼용 명령 분포: 전진 0.3~0.5, 에피소드당 1회 샘플, 정지 10%
        self.commands.base_velocity.ranges.lin_vel_x = (0.3, 0.5)
        self.commands.base_velocity.resampling_time_range = (20.0, 20.0)
        self.commands.base_velocity.rel_standing_envs = 0.1
        self.rewards.undesired_contacts.weight = -2.0
        self.rewards.feet_stumble = RewTerm(
            func=relh_mdp.feet_stumble,
            weight=-1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
                "threshold": 1.0,
            },
        )
