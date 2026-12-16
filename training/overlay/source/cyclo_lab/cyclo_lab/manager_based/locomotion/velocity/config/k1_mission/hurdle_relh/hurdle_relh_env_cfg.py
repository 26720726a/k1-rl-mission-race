"""Hurdle-RelH: Stairs-RelH env 상속 + 허들 지형 + 보상 2개 변경·1개 추가.

상속해서 그대로 두는 것 (K1MissionStairsRelHEnvCfg):
  * 명령: lin_vel_x 0.3~0.5, 재샘플 20 s, 정지 10 %, lin_vel_y ±0.1, ang_vel_z ±0.5, heading 명령
  * #8  undesired_contacts 가중치 -2.0
        (기준선 측정: 낮은 허들 첫 접촉 중 무릎·정강이 5/917 = 0.55 % < 50 % 이므로 -4.0 미적용)
  * 관측(390/405)·행동·PD·종료·이벤트·PPO, base_height 등 나머지 보상
  * terrain_levels 커리큘럼, max_init_terrain_level
바꾸는 것:
  * 지형: HURDLE_RELH_TERRAIN_CFG (``terrains.py``)
  * #17 feet_clearance: target_height 0.1 -> 0.24, 가중치 0.3 -> 0.6 (지면 상대 함수 그대로)
        0.24 = 허들 0.143 + 여유 0.03 + 발목 roll 원점~발바닥 0.065 = 0.238
  * #27 feet_stumble: 접촉 history 버전 함수, 가중치 -1.0 -> -2.0
추가하는 것:
  * #28 hurdle_top_contact: 지면 z > 0.01 m 위에서 접촉(history, 1.0 N)한 발 1개당 1, 가중치 -2.0
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..stairs_relh.stairs_relh_env_cfg import K1MissionStairsRelHEnvCfg
from . import mdp as hurdle_mdp
from .terrains import HURDLE_RELH_TERRAIN_CFG


@configclass
class K1MissionHurdleRelHEnvCfg(K1MissionStairsRelHEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 커리큘럼·스캐너·max_init_terrain_level 은 부모 설정 그대로, 생성기만 교체
        self.scene.terrain.terrain_generator = HURDLE_RELH_TERRAIN_CFG.copy()
        # #17
        self.rewards.feet_clearance.weight = 0.6
        self.rewards.feet_clearance.params["target_height"] = 0.24
        # #27
        self.rewards.feet_stumble = RewTerm(
            func=hurdle_mdp.feet_stumble_history,
            weight=-2.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
                "threshold": 1.0,
            },
        )
        # #28 (발 레이는 #17 이 쓰는 ``<발 링크>_scanner`` 를 함수 안에서 재사용)
        self.rewards.hurdle_top_contact = RewTerm(
            func=hurdle_mdp.hurdle_top_contact,
            weight=-2.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
                "threshold": 1.0,
                "min_ground_height": 0.01,
            },
        )


@configclass
class K1MissionHurdleRelHEnvCfg_PLAY(K1MissionHurdleRelHEnvCfg):
    """재생용: 기존 ``K1Rev1FlatEnvCfg_PLAY`` 와 같은 방식으로 랜덤화·관측 노이즈 끔."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
