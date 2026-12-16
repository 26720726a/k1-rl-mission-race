"""3단계: 축구공 — 사람이 조종하며 공을 밀고 가는 "blind 드리블" (평지 + 공 오브젝트).

* 정책 관측은 다른 스킬과 **동일(390차원)** — 공 위치 관측 없음. MuJoCo(ai_sapiens)에 새 관측 term 이 필요 없다.
* 로봇은 항상 월드 +x 를 보고 시작하고, 공은 로봇 정면 앞(+0.35~+0.6 m, 좌우 ±0.15 m)에 놓인다.
* 속도 명령은 전진 위주 (heading 목표 ±0.3 rad).
* 보상: 기존 26개 + 공 전방 속도(ball_forward) + 공이 너무 멀어지면 페널티(ball_far).
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vel_mdp

from . import mdp as ball_mdp
from .base_env_cfg import K1MissionBaseEnvCfg

BALL_RADIUS = 0.11  # TODO: 미션 공 크기 (FIFA 5호 ≈ 0.11 m, mission_map/gen_mission.py 도 r=0.11)
BALL_MASS = 0.43    # TODO: 미션 공 질량 (gen_mission.py 도 0.43 kg)

# 공의 기본 위치(env origin 기준) = 로봇 정면 0.475 m. 리셋 때 아래 범위를 더해 +0.35~+0.6 m 가 된다.
BALL_DEFAULT_X = 0.475
BALL_RESET_X_RANGE = (-0.125, 0.125)  # → x = 0.35 ~ 0.60 m
BALL_RESET_Y_RANGE = (-0.15, 0.15)    # → y = -0.15 ~ +0.15 m

BALL_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Ball",
    spawn=sim_utils.SphereCfg(
        radius=BALL_RADIUS,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=BALL_MASS),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.8, dynamic_friction=0.6, restitution=0.5
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(BALL_DEFAULT_X, 0.0, BALL_RADIUS)),
)


@configclass
class K1MissionBallEnvCfg(K1MissionBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 씬에 공 추가 (관측에는 넣지 않는다)
        self.scene.ball = BALL_CFG

        # 로봇: 월드 +x 를 보고, env origin 에서 시작 (xy·yaw 랜덤 없음).
        # → 공(env origin 기준 리셋)과 로봇의 상대 위치가 정확히 공 리셋 범위가 된다.
        # (부모의 reset_base 는 xy ±0.5, yaw ±π 라서 공이 로봇 앞에 오지 않을 수 있음)
        self.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}

        # 공 리셋: 로봇 앞 +0.35~+0.6 m, 좌우 ±0.15 m, 속도 0
        self.events.reset_ball = EventTerm(
            func=vel_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": BALL_RESET_X_RANGE, "y": BALL_RESET_Y_RANGE},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("ball"),
            },
        )

        # 공 보상 (기존 26개 보상은 그대로)
        self.rewards.ball_forward = RewTerm(func=ball_mdp.ball_forward_velocity, weight=1.0)
        self.rewards.ball_far = RewTerm(func=ball_mdp.ball_too_far, weight=-0.5)

        # 명령: 전진 위주 + heading 목표를 작게
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (0.0, 0.6)
        cmd.ranges.heading = (-0.3, 0.3)
