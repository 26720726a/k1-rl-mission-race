"""Stairs-Alt2: Stairs-Alt 상속 + 단 높이 차 기반 step_length + same_step_penalty.

Stairs-Alt(38999) 에서도 한 칸에 두 발을 올려서, 보폭 d 만 보던 #28 을 '단이 바뀌는 착지'에만 주도록 바꾼다.
바뀌는 것 (이외 전부 K1MissionStairsAltEnvCfg 그대로: 명령 0.5~0.7, min_air_time 0.2 등):
  * step_length: 함수 step_length_stairs (단 높이 차 >= 0.015 m 조건 추가), 가중치 0.5 -> 2.0
  * same_step_penalty (신규, #29): 계단 위 같은 단 착지 페널티, 가중치 -1.0
  * feet_air_time.target_air_time 0.4 -> 0.5  (정의: k1_rev1/flat_env_cfg.py:146-155, 함수 mdp.feet_airtime_touchdown)
관측(390/405)·행동·네트워크는 그대로.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..stairs_alt.stairs_alt_env_cfg import K1MissionStairsAltEnvCfg
from . import mdp as alt2_mdp

_FEET = ".*_ankle_roll_link"


@configclass
class K1MissionStairsAlt2EnvCfg(K1MissionStairsAltEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.step_length = RewTerm(
            func=alt2_mdp.step_length_stairs,
            weight=2.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET),
                "asset_cfg": SceneEntityCfg("robot", body_names=_FEET),
                "command_name": "base_velocity",
                "stand_threshold": 0.1,
                "target": 0.30,
                "var": 0.01,
                "min_air_time": 0.2,
                "min_height_diff": 0.015,
            },
        )
        self.rewards.same_step_penalty = RewTerm(
            func=alt2_mdp.same_step_penalty,
            weight=-1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET),
                "asset_cfg": SceneEntityCfg("robot", body_names=_FEET),
                "command_name": "base_velocity",
                "stand_threshold": 0.1,
                "min_height_diff": 0.015,
                "scanner_name": "height_scanner",
                "x_window": 0.35,
                "range_thr": 0.015,
            },
        )
        # 부모 term 을 건드리지 않도록 새 RewTerm 으로 교체 (params 는 복사)
        old = self.rewards.feet_air_time
        params = dict(old.params)
        params["target_air_time"] = 0.5
        self.rewards.feet_air_time = RewTerm(func=old.func, weight=old.weight, params=params)
