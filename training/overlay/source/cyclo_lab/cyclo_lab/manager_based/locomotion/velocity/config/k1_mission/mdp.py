"""k1_mission 태스크용 보상 함수.

* 공(blind 드리블) 태스크: ``ball_forward_velocity``, ``ball_too_far``  (관측은 추가하지 않음)
* 지형 태스크(Rough/Stairs/Hurdle): ``foot_clearance_rel_ground`` (지면 기준 발 높이)

원본 ``velocity/mdp/rewards.py`` 는 수정하지 않고 이 파일에만 둔다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def ball_forward_velocity(
    env: ManagerBasedRLEnv,
    max_vel: float = 1.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """공의 속도 중 **로봇 yaw 프레임 전방(+x)** 성분을 [0, max_vel] 로 클립한 값.

    r = clip( ( R(q_yaw)^-1 v_ball^w )_x , 0, max_vel )

    q_yaw = yaw_quat(root_quat_w) → 로봇이 바라보는 방향 기준 (월드 +x 가 아님).
    """
    robot = env.scene[robot_cfg.name]
    ball = env.scene[ball_cfg.name]
    v_ball_yaw = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), ball.data.root_lin_vel_w)
    return torch.clamp(v_ball_yaw[:, 0], 0.0, max_vel)


def ball_too_far(
    env: ManagerBasedRLEnv,
    max_dist: float = 1.5,
    max_excess: float = 2.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """공-로봇 수평 거리가 ``max_dist`` 를 넘은 만큼 (상한 ``max_excess``). 보상 가중치는 음수로 사용.

    r = clip( ||p_ball,xy - p_robot,xy|| - max_dist , 0, max_excess )   (월드 프레임 수평 거리)
    """
    robot = env.scene[robot_cfg.name]
    ball = env.scene[ball_cfg.name]
    dist = torch.norm(ball.data.root_pos_w[:, :2] - robot.data.root_pos_w[:, :2], dim=1)
    return torch.clamp(dist - max_dist, 0.0, max_excess)


def foot_clearance_rel_ground(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    tanh_mult: float,
) -> torch.Tensor:
    """지면 기준 발 높이로 계산하는 foot_clearance (원본 ``foot_clearance_reward`` 의 지면 상대 버전).

    r = exp( - sum_i (z_i - g_i - h*)^2 * tanh(k * ||v_i,xy||) / std )

    z_i : 발 링크 원점의 월드 z (body_pos_w), v_i : 월드 발 xy 속도 (원본과 동일)
    g_i : **그 발 바로 아래** 지면의 월드 z. 각 발 링크에 붙인 단일 RayCaster(world 정렬, 아래 방향 1개)의
          ``ray_hits_w[:, 0, 2]``. 센서 이름은 ``"<body_name>_scanner"`` 규칙 (예: left_ankle_roll_link_scanner).
    """
    asset = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    ground_z = torch.stack(
        [env.scene.sensors[f"{asset.body_names[i]}_scanner"].data.ray_hits_w[:, 0, 2] for i in body_ids], dim=1
    )
    foot_z_rel = asset.data.body_pos_w[:, body_ids, 2] - ground_z
    foot_z_target_error = torch.square(foot_z_rel - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)
