"""Stairs-Alt2 전용 보상 함수 (기존 MIS/mdp.py, stairs_relh/, stairs_alt/ 는 수정하지 않음).

두 발 아래 지면 높이 g_i 는 기존 발 스캐너 ``<발 링크>_scanner`` (월드 정렬, 수직 아래 레이 1개,
``ray_hits_w[:, 0, 2]``) 로 잰다 (MIS/mdp.py:foot_clearance_rel_ground 와 같은 방법).  관측은 바꾸지 않는다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _check_feet(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, who: str):
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    asset = env.scene[asset_cfg.name]
    s_ids, a_ids = sensor_cfg.body_ids, asset_cfg.body_ids
    if len(s_ids) != 2 or len(a_ids) != 2:
        raise ValueError(f"{who}: 발 링크가 2개여야 한다 (센서 {len(s_ids)}, 로봇 {len(a_ids)})")
    s_names = [contact_sensor.body_names[i] for i in s_ids]
    a_names = [asset.body_names[i] for i in a_ids]
    if s_names != a_names:
        raise RuntimeError(f"{who}: 센서/로봇 발 순서 불일치 {s_names} vs {a_names}")
    return contact_sensor, asset, s_ids, a_ids, a_names


def _foot_ground_z(env, names: list[str]) -> torch.Tensor:
    """(N, 2) 각 발 바로 아래 지면의 월드 z (발 스캐너 레이 히트)."""
    return torch.stack([env.scene.sensors[f"{n}_scanner"].data.ray_hits_w[:, 0, 2] for n in names], dim=1)


def _height_diff(g: torch.Tensor) -> torch.Tensor:
    """(N, 2): [i] = |g_i - g_other|  (발 2개)."""
    return torch.abs(g - g.flip(dims=[1]))


def on_stairs_mask(env, scanner_name: str = "height_scanner", x_window: float = 0.35, range_thr: float = 0.015):
    """(N,) 계단 위 판정: 몸통 높이 스캐너 격자 중 |x_local| <= x_window 인 레이의 지면 z 범위(max-min) > range_thr.

    평지·꼭대기 플랫폼에서는 범위 ~0, 계단(rise >= 0.02, tread 0.30)에서는 0.30 m 안에 단차가 하나 이상 들어온다.
    무한값(레이 미적중)은 제외한다.
    """
    sc = env.scene.sensors[scanner_name]
    z = sc.data.ray_hits_w[..., 2]  # (N, R)
    sel = torch.abs(sc.ray_starts[0, :, 0]) <= x_window  # (R,) 로컬 x (yaw 정렬, 몸통 기준)
    z = z[:, sel]
    ok = torch.isfinite(z)
    zmax = torch.where(ok, z, torch.full_like(z, -1e9)).amax(dim=1)
    zmin = torch.where(ok, z, torch.full_like(z, 1e9)).amin(dim=1)
    return (zmax - zmin > range_thr) & ok.any(dim=1)


def step_length_stairs(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    stand_threshold: float = 0.1,
    target: float = 0.30,
    var: float = 0.01,
    min_air_time: float = 0.2,
    min_height_diff: float = 0.015,
) -> torch.Tensor:
    """#28 (Alt2): 계단에서 단을 바꿔 딛는 착지에만 보폭 보상.

    f = sum_i fc_i * 1[tau_i >= min_air_time] * 1[ |g_i - g_other| >= min_height_diff ] * exp(-(d_i - target)^2 / var)
    g_i : 발 i 아래 지면 z (발 스캐너).  두 발이 같은 높이(같은 단 또는 평지)면 그 착지는 0.
    나머지(fc_i, tau_i, d_i, 명령 게이트)는 stairs_alt.mdp.step_length 와 같다.
    """
    contact_sensor, asset, s_ids, a_ids, a_names = _check_feet(env, sensor_cfg, asset_cfg, "step_length_stairs")
    fc = contact_sensor.compute_first_contact(env.step_dt)[:, s_ids].float()
    last_air = contact_sensor.data.last_air_time[:, s_ids]
    fc = fc * (last_air >= min_air_time - 1.0e-5).float()
    fc = fc * (_height_diff(_foot_ground_z(env, a_names)) >= min_height_diff).float()

    pos_xy = asset.data.body_pos_w[:, a_ids, :2]
    fwd = quat_apply(
        yaw_quat(asset.data.root_quat_w),
        torch.tensor([1.0, 0.0, 0.0], device=pos_xy.device).expand(pos_xy.shape[0], 3),
    )[:, :2]
    d = torch.sum((pos_xy - pos_xy.flip(dims=[1])) * fwd.unsqueeze(1), dim=-1)
    f = torch.sum(fc * torch.exp(-torch.square(d - target) / var), dim=1)

    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return torch.where(cmd_norm < stand_threshold, torch.zeros_like(f), f)


def same_step_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    stand_threshold: float = 0.1,
    min_height_diff: float = 0.015,
    scanner_name: str = "height_scanner",
    x_window: float = 0.35,
    range_thr: float = 0.015,
) -> torch.Tensor:
    """계단 위에서 착지한 발이 반대 발과 같은 높이(< min_height_diff)면 1 (착지 스텝에만), 아니면 0.

    p = sum_i fc_i * 1[ on_stairs ] * 1[ |g_i - g_other| < min_height_diff ]     (가중치는 음수로 건다)
    on_stairs: ``on_stairs_mask`` (몸통 스캐너 |x|<=0.35 m 지면 z 범위 > 0.015 m).  평지에서는 0.
    fc_i 에는 공중시간 조건을 걸지 않는다 (발을 짧게 들었다 같은 단에 내려놓는 것도 같은 단 착지로 센다).
    명령 xy 크기 < stand_threshold 이면 0 (서 있을 때 두 발이 같은 단인 것은 정상).
    """
    contact_sensor, asset, s_ids, a_ids, a_names = _check_feet(env, sensor_cfg, asset_cfg, "same_step_penalty")
    fc = contact_sensor.compute_first_contact(env.step_dt)[:, s_ids].float()
    same = (_height_diff(_foot_ground_z(env, a_names)) < min_height_diff).float()
    p = torch.sum(fc * same, dim=1) * on_stairs_mask(env, scanner_name, x_window, range_thr).float()
    cmd_norm = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return torch.where(cmd_norm < stand_threshold, torch.zeros_like(p), p)
