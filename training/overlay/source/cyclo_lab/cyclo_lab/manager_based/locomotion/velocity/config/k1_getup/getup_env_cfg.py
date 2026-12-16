"""K1 기상(get-up) 태스크 (보상 v2: 머리 높이 + 두 발 지지).

- 관측·행동: 평지 보행 정책(K1Rev1FlatEnvCfg)과 동일 (MuJoCo 런타임 재사용). 속도 명령은 항상 0.
- 리셋: 무작위 넘어짐 + 기상 클립 프레임(front / side / back_rev) 혼합.
- 종료: 시간 초과만 (몸통 접촉 종료 없음).
- 보상: 머리 높이, 직립, 두 발 지지, 높이 든 뒤 손 접촉 벌점, (일어선 뒤) 기본 자세·정지, 공통 페널티.
"""

import os

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import cyclo_lab.manager_based.locomotion.velocity.mdp as mdp
from cyclo_lab.manager_based.locomotion.velocity.config.k1_rev1.flat_env_cfg import (
    K1Rev1CommandsCfg,
    K1Rev1EventCfg,
    K1Rev1FlatEnvCfg,
)

from . import getup_terms

RESET_TABLE = os.path.join(os.path.dirname(__file__), "data", "getup_reset_table.npz")
STAND_HEIGHT = 0.78  # 서 있을 때 골반 높이 [m] (K1 URDF, 기본 자세 기준)
STAND_HEAD_HEIGHT = 1.14  # 서 있을 때 head_link z [m] (기본 자세 PD 정착 후 1.141~1.142, 초기 상태 1.161)
HIGH_PELVIS = 0.5  # "골반을 들었다"의 기준 높이 [m]
FEET_ONLY_UPRIGHT = 0.8
CONTACT_THRESHOLD = 1.0  # 접촉 기준 [N]
FEET = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")
NON_FEET = SceneEntityCfg("contact_forces", body_names="(?!.*ankle_roll).*")  # 발 외 모든 body (pelvis 는 collider 없음)
HANDS = SceneEntityCfg("contact_forces", body_names=".*_wrist_roll_rubber_hand")
LEG_JOINTS = [".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"]
GATE = {"stand_height": STAND_HEIGHT, "height_ratio": 0.85, "min_upright": 0.9}


@configclass
class K1GetupCommandsCfg(K1Rev1CommandsCfg):
    # 관측 구조 유지를 위해 명령 항은 남기고 값은 항상 0
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=1.0,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=(0.0, 0.0)
        ),
    )


@configclass
class K1GetupEventCfg(K1Rev1EventCfg):
    reset_getup = EventTerm(
        func=getup_terms.reset_getup_state,
        mode="reset",
        params={
            "table_path": RESET_TABLE,
            "clip_ratio": 0.3,                # 30%는 클립 프레임, 70%는 무작위 넘어짐
            "fall_height_range": (0.8, 1.0),  # 무작위 넘어짐 시작 골반 높이 [m]
            "joint_noise_scale": 1.0,       # 보간 비율 ~ U(0, scale): 기본 자세(0) ~ 한계 안 무작위 값(1) 사이
        },
    )


@configclass
class K1GetupRewards:
    # 주 동기
    head_height = RewTerm(func=getup_terms.head_height_ratio, weight=3.0,
                          params={"stand_head_height": STAND_HEAD_HEIGHT,
                                  "asset_cfg": SceneEntityCfg("robot", body_names="head_link")})
    upright = RewTerm(func=getup_terms.upright, weight=2.0)
    feet_only_support = RewTerm(func=getup_terms.feet_only_support, weight=1.0,
                                params={"feet_cfg": FEET, "other_cfg": NON_FEET, "min_upright": FEET_ONLY_UPRIGHT,
                                        "min_pelvis_height": HIGH_PELVIS, "threshold": CONTACT_THRESHOLD})
    hand_contact_when_high = RewTerm(func=getup_terms.hand_contact_when_high, weight=-0.5,
                                     params={"sensor_cfg": HANDS, "min_pelvis_height": HIGH_PELVIS,
                                             "threshold": CONTACT_THRESHOLD})
    # 일어선 뒤에만
    stand_pose = RewTerm(func=getup_terms.stand_pose_when_up, weight=2.0, params={**GATE, "std": 0.3})
    stand_still = RewTerm(func=getup_terms.base_motion_when_up, weight=-0.5, params=GATE)
    # 공통 페널티
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    joint_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-3)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-5.0e-7,
                         params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)})
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-3.0e-6,
                             params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)})
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)


@configclass
class K1GetupTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class K1GetupEnvCfg(K1Rev1FlatEnvCfg):
    commands: K1GetupCommandsCfg = K1GetupCommandsCfg()
    events: K1GetupEventCfg = K1GetupEventCfg()
    rewards: K1GetupRewards = K1GetupRewards()
    terminations: K1GetupTerminationsCfg = K1GetupTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
        # 기존 보행용 리셋·외란 끄기
        self.events.reset_base = None
        self.events.reset_robot_joints = None
        self.events.push_robot = None



class K1GetupEnvCfg_PLAY(K1GetupEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.base_external_force_torque = None
