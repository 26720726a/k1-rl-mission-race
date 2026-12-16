"""K1 기상(get-up) 태스크 전용 리셋 이벤트와 보상 함수.

API 기준: 설치된 Isaac Lab 2.3.0 (third_party/IsaacLab, VERSION 2.3.0).
쿼터니언 (w,x,y,z), asset.data.* 는 torch.Tensor 직접 반환, 쓰기 함수는 write_*_to_sim (env_ids 인자).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


# --------------------------------------------------------------------------- #
# 리셋: 무작위 넘어짐 + 기상 클립 프레임(RSI)
# --------------------------------------------------------------------------- #
_TABLE_CACHE: dict = {}


def _load_table(path: str, asset: Articulation, device) -> dict:
    key = (path, str(device))
    if key not in _TABLE_CACHE:
        t = np.load(path)
        names = [str(n) for n in t["joint_names"]]
        missing = [n for n in asset.joint_names if n not in names]
        if missing:
            raise ValueError(f"[getup] reset table에 없는 관절: {missing}")
        order = [names.index(n) for n in asset.joint_names]  # Isaac 관절 순서로 재배열
        _TABLE_CACHE[key] = {
            "joint_pos": torch.tensor(t["joint_pos"][:, order], dtype=torch.float32, device=device),
            "root_z": torch.tensor(t["root_z"], dtype=torch.float32, device=device),
            "quat": torch.tensor(t["root_quat_wxyz"], dtype=torch.float32, device=device),
            "n": int(t["root_z"].shape[0]),
        }
        print(f"[getup] reset table 로드: {path} ({_TABLE_CACHE[key]['n']} frames)")
    return _TABLE_CACHE[key]


def reset_getup_state(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    table_path: str,
    clip_ratio: float,
    fall_height_range: tuple[float, float],
    joint_noise_scale: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """일부 env는 기상 클립 프레임에서, 나머지는 무작위 자세로 공중에서 떨어뜨려 시작."""
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    asset: Articulation = env.scene[asset_cfg.name]
    dev = asset.device
    n = len(env_ids)

    lim = asset.data.soft_joint_pos_limits[env_ids]
    lo, hi = lim[..., 0], lim[..., 1]
    default_q = asset.data.default_joint_pos[env_ids]

    # (1) 무작위 넘어짐: SO(3) 무작위 방향, 공중에서 낙하, 관절은 기본자세와 한계 안 무작위 값 사이
    pos = env.scene.env_origins[env_ids].clone()
    pos[:, 2] += math_utils.sample_uniform(fall_height_range[0], fall_height_range[1], (n,), dev)
    quat = math_utils.random_orientation(n, dev)
    u = lo + torch.rand_like(default_q) * (hi - lo)
    alpha = torch.rand_like(default_q) * joint_noise_scale
    joint_pos = default_q + alpha * (u - default_q)

    # (2) 클립 프레임: 높이 보정된 루트 z + 무작위 yaw
    if clip_ratio > 0.0:
        tab = _load_table(table_path, asset, dev)
        k = (torch.rand(n, device=dev) < clip_ratio).nonzero(as_tuple=False).squeeze(-1)
        if k.numel() > 0:
            idx = torch.randint(0, tab["n"], (k.numel(),), device=dev)
            yaw = math_utils.sample_uniform(-math.pi, math.pi, (k.numel(),), dev)
            zero = torch.zeros_like(yaw)
            q_yaw = math_utils.quat_from_euler_xyz(zero, zero, yaw)
            quat[k] = math_utils.quat_mul(q_yaw, tab["quat"][idx])
            pos[k, 2] = env.scene.env_origins[env_ids[k], 2] + tab["root_z"][idx]
            joint_pos[k] = tab["joint_pos"][idx]

    joint_pos = torch.clamp(joint_pos, lo, hi)
    asset.write_root_pose_to_sim(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_velocity=torch.zeros((n, 6), device=dev), env_ids=env_ids)
    asset.write_joint_position_to_sim(position=joint_pos, env_ids=env_ids)
    asset.write_joint_velocity_to_sim(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)


# --------------------------------------------------------------------------- #
# 보상
# --------------------------------------------------------------------------- #
def _root_height(env, asset: Articulation) -> torch.Tensor:
    return asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]


def _upright(asset: Articulation) -> torch.Tensor:
    # projected gravity z: 똑바로 -1, 수평 0, 뒤집힘 +1  ->  1, 0.5, 0
    return 0.5 * (1.0 - asset.data.projected_gravity_b[:, 2])


def _standing(env, asset, stand_height: float, height_ratio: float, min_upright: float) -> torch.Tensor:
    return ((_root_height(env, asset) > height_ratio * stand_height) & (_upright(asset) > min_upright)).float()


def root_height_ratio(env: ManagerBasedRLEnv, stand_height: float,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """골반 높이 / 서 있는 높이 (0~1). 기상의 주 동기."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.clamp(_root_height(env, asset) / stand_height, 0.0, 1.0)


def upright(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """몸통 직립 정도 (0~1)."""
    return _upright(env.scene[asset_cfg.name])


def stand_pose_when_up(env: ManagerBasedRLEnv, stand_height: float, height_ratio: float, min_upright: float,
                       std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """일어선 뒤에만: 기본 자세(보행 정책 시작 자세)에 가까울수록 보상."""
    asset: Articulation = env.scene[asset_cfg.name]
    dq = asset.data.joint_pos - asset.data.default_joint_pos
    r = torch.exp(-torch.mean(torch.square(dq), dim=1) / std**2)
    return r * _standing(env, asset, stand_height, height_ratio, min_upright)


def base_motion_when_up(env: ManagerBasedRLEnv, stand_height: float, height_ratio: float, min_upright: float,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """일어선 뒤에만: 몸통 수평 선속도² + roll/pitch 각속도² (벌점용, weight 음수)."""
    asset: Articulation = env.scene[asset_cfg.name]
    v = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1)
    w = torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)
    return (v + w) * _standing(env, asset, stand_height, height_ratio, min_upright)


# --------------------------------------------------------------------------- #
# v2 보상: 머리 높이, 두 발 지지, 높이 든 상태의 손 접촉
# --------------------------------------------------------------------------- #
def head_height_ratio(env: ManagerBasedRLEnv, stand_head_height: float,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="head_link")) -> torch.Tensor:
    """머리 z / 선 자세 머리 z (0~1). 엉덩이만 든 자세로는 오르지 않는다."""
    asset: Articulation = env.scene[asset_cfg.name]
    z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2].mean(dim=1) - env.scene.env_origins[:, 2]
    return torch.clamp(z / stand_head_height, 0.0, 1.0)


def _contact(sensor, body_ids, threshold: float) -> torch.Tensor:
    """(num_envs, len(body_ids)) bool: 최근 history 중 최대 접촉력 > threshold [N]."""
    f = sensor.data.net_forces_w_history[:, :, body_ids].norm(dim=-1).max(dim=1)[0]
    return f > threshold


def feet_only_support(env: ManagerBasedRLEnv, feet_cfg: SceneEntityCfg, other_cfg: SceneEntityCfg,
                      min_upright: float, min_pelvis_height: float, threshold: float,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """직립 > min_upright, 골반 높이 > min_pelvis_height 에서 두 발이 닿고 그 밖의 body 는 닿지 않으면 1."""
    asset: Articulation = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[feet_cfg.name]
    both_feet = _contact(sensor, feet_cfg.body_ids, threshold).all(dim=1)
    others_free = ~_contact(sensor, other_cfg.body_ids, threshold).any(dim=1)
    gate = (_upright(asset) > min_upright) & (_root_height(env, asset) > min_pelvis_height)
    return (both_feet & others_free & gate).float()


def hand_contact_when_high(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, min_pelvis_height: float,
                           threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """골반 높이 > min_pelvis_height 인데 손이 닿아 있으면 1 (벌점용, weight 음수)."""
    asset: Articulation = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    hand = _contact(sensor, sensor_cfg.body_ids, threshold).any(dim=1)
    return (hand & (_root_height(env, asset) > min_pelvis_height)).float()
