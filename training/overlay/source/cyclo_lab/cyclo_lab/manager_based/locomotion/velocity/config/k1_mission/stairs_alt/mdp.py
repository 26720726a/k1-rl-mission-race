"""Stairs-Alt 전용 보상 함수 (기존 MIS/mdp.py, stairs_relh/mdp.py 는 수정하지 않음)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def step_length(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    stand_threshold: float = 0.1,
    target: float = 0.30,
    var: float = 0.01,
    min_air_time: float = 0.2,
) -> torch.Tensor:
    """발 착지 순간, 반대 발 대비 착지 발의 전진 거리 d 가 ``target`` 에 가까울수록 보상 (#28).

    f = sum_i fc_i * 1[ tau_i >= min_air_time ] * exp( -(d_i - target)^2 / var ),   d_i = (p_i - p_other)_xy . h
    fc_i : 발 i 의 first contact (contact sensor ``compute_first_contact(env.step_dt)``)
    tau_i: 발 i 의 직전 공중시간 (contact sensor ``data.last_air_time``). ``min_air_time`` 미만이면 그 착지는 0
           (발을 짧게 들었다 내리는 "두드리기"로 보상을 반복해서 얻지 못하게 함).
    p    : 발 링크 원점의 월드 위치, h : 로봇 yaw 방향 단위벡터 (yaw_quat(root_quat_w) 의 x 축 = heading)
    명령 xy 크기 < ``stand_threshold`` 이면 0.  발은 정확히 2개(왼·오른)여야 한다.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    asset = env.scene[asset_cfg.name]
    s_ids, a_ids = sensor_cfg.body_ids, asset_cfg.body_ids
    if len(s_ids) != 2 or len(a_ids) != 2:
        raise ValueError(f"step_length: 발 링크가 2개여야 한다 (센서 {len(s_ids)}, 로봇 {len(a_ids)})")
    # 센서 body 순서와 로봇 body 순서가 다르면 발 위치와 접촉이 엇갈린다 -> 이름으로 검사
    s_names = [contact_sensor.body_names[i] for i in s_ids]
    a_names = [asset.body_names[i] for i in a_ids]
    if s_names != a_names:
        raise RuntimeError(f"step_length: 센서/로봇 발 순서 불일치 {s_names} vs {a_names}")

    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, s_ids].float()  # (N, 2)
    # last_air_time 은 접촉이 시작된 물리 스텝에 갱신된다 (contact_sensor.py:419-423). float32 누적 오차(~1e-6)만큼 여유.
    last_air = contact_sensor.data.last_air_time[:, s_ids]  # (N, 2)
    first_contact = first_contact * (last_air >= min_air_time - 1.0e-5).float()
    pos_xy = asset.data.body_pos_w[:, a_ids, :2]  # (N, 2, 2)
    fwd = quat_apply(
        yaw_quat(asset.data.root_quat_w),
        torch.tensor([1.0, 0.0, 0.0], device=pos_xy.device).expand(pos_xy.shape[0], 3),
    )[:, :2]  # (N, 2)
    # d_i = (p_i - p_other) . h  ; 발 2개이므로 other = 1 - i
    diff = pos_xy - pos_xy.flip(dims=[1])  # (N, 2, 2): [i] = p_i - p_other
    d = torch.sum(diff * fwd.unsqueeze(1), dim=-1)  # (N, 2)
    f = torch.sum(first_contact * torch.exp(-torch.square(d - target) / var), dim=1)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return torch.where(cmd_norm < stand_threshold, torch.zeros_like(f), f)
