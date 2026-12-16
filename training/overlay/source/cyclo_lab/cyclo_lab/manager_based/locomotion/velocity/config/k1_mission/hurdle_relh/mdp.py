"""Hurdle-RelH 전용 보상 함수 (기존 mdp 파일은 수정하지 않음)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_stumble_history(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """발이 옆(수평)으로 부딪힌 순간이 센서 history 안에 한 번이라도 있으면 1.

    r = 1[ exists k, i : ||F_k,i,xy|| > |F_k,i,z|  and  ||F_k,i|| > threshold ]

    F : contact sensor ``net_forces_w_history`` (N, T, B, 3), 월드 프레임.
        k = 최근 T 개 물리 스텝 (``history_length``; 이 환경은 3, decimation 4),
        i = ``sensor_cfg.body_ids``.
    조건식은 ``stairs_relh.mdp.feet_stumble`` 과 같고, 보는 시점만 다르다.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    history = sensor.data.net_forces_w_history
    if history is None or history.shape[1] < 1:
        raise RuntimeError(f"{sensor_cfg.name}: contact sensor needs history_length > 0")
    f = history[:, :, sensor_cfg.body_ids, :]
    f_xy = torch.norm(f[..., :2], dim=-1)
    f_z = torch.abs(f[..., 2])
    f_mag = torch.norm(f, dim=-1)
    stumble = (f_xy > f_z) & (f_mag > threshold)
    return stumble.flatten(start_dim=1).any(dim=1).float()


def hurdle_top_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    min_ground_height: float = 0.01,
) -> torch.Tensor:
    """허들(바닥보다 높은 지면) 위에서 접촉한 발의 개수 (0, 1, 2).

    r = sum_i 1[ max_k ||F_k,i|| > threshold ]  *  1[ g_i > min_ground_height ]

    F : contact sensor ``net_forces_w_history`` (N, T, B, 3).  k = 최근 T 개 물리 스텝
        (``history_length``; 이 환경은 3, decimation 4), i = ``sensor_cfg.body_ids``.  힘의 방향은 보지 않는다.
    g_i : 발 i 의 단일 RayCaster ``"<body_name>_scanner"`` (#17 feet_clearance 와 같은 센서) 의
        ``ray_hits_w[:, 0, 2]``, 즉 발 링크 원점 바로 아래 지면의 **월드** z.  정책 주기마다 갱신.
        바닥이 월드 z = 0 인 지형(rails / plane)을 전제로 한다.  레이가 빗나가면(inf) 세지 않는다.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    history = sensor.data.net_forces_w_history
    if history is None or history.shape[1] < 1:
        raise RuntimeError(f"{sensor_cfg.name}: contact sensor needs history_length > 0")
    contact = (torch.norm(history[:, :, sensor_cfg.body_ids, :], dim=-1) > threshold).any(dim=1)  # (N, B)
    # 접촉 센서의 body 이름으로 레이를 골라 발 순서를 맞춘다
    ground_z = torch.stack(
        [env.scene.sensors[f"{sensor.body_names[i]}_scanner"].data.ray_hits_w[:, 0, 2] for i in sensor_cfg.body_ids],
        dim=1,
    )
    on_top = torch.isfinite(ground_z) & (ground_z > min_ground_height)
    return (contact & on_top).float().sum(dim=1)
