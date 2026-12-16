"""Stairs-RelH 전용 보상 함수 (기존 MIS/mdp.py 는 수정하지 않음)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_stumble(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """발이 옆(수평)으로 부딪힌 경우 1.

    r = 1[ exists i : ||F_i,xy|| > |F_i,z|  and  ||F_i|| > threshold ]

    F_i : contact sensor ``net_forces_w`` (현재 스텝, 월드 프레임), shape (N, B, 3) 중 ``sensor_cfg.body_ids``.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    f = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    f_xy = torch.norm(f[..., :2], dim=-1)
    f_z = torch.abs(f[..., 2])
    f_mag = torch.norm(f, dim=-1)
    stumble = (f_xy > f_z) & (f_mag > threshold)
    return torch.any(stumble, dim=1).float()
