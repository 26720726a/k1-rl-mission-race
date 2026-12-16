# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""점프 전용 이벤트/액션: 속도 한계 랜덤화 (reports/jump_vlim_randomization.md), 행동·관측 지연 랜덤화 (reports/jump_delay_randomization.md)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_joint_velocity_limits(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    joint_ranges: dict[str, tuple[float, float]],
    asset_name: str = "robot",
):
    """리셋되는 env마다 관절 속도 한계 [rad/s]를 U(lo, hi)로 샘플해 PhysX에 쓴다.

    Args:
        joint_ranges: {관절 이름 regex: (lo, hi)}. 여기에 없는 관절(팔·허리 등)은 건드리지 않는다.
            (좌/우 관절, 관절끼리 모두 독립 샘플.)
    """
    asset: Articulation = env.scene[asset_name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    else:
        env_ids = torch.as_tensor(env_ids, device=asset.device, dtype=torch.long)

    for pattern, (lo, hi) in joint_ranges.items():
        joint_ids, _ = asset.find_joints(pattern)
        if len(joint_ids) == 0:
            raise ValueError(f"randomize_joint_velocity_limits: no joint matches '{pattern}'")
        joint_ids = torch.as_tensor(joint_ids, device=asset.device, dtype=torch.long)
        limits = torch.empty(len(env_ids), len(joint_ids), device=asset.device).uniform_(lo, hi)
        asset.write_joint_velocity_limit_to_sim(limits, joint_ids=joint_ids, env_ids=env_ids)


# ---------------------------------------------------------------------------------------------
# 지연 랜덤화 (reports/jump_gui_failure_diag.md: MuJoCo 스택 관측 지연 ~1.1 ms, 명령 지연 ~1.7 ms)
# ---------------------------------------------------------------------------------------------
class DelayedJointPositionAction(JointPositionAction):
    """JointPositionAction + env별 행동 지연(물리 서브스텝 단위) + 관측용 직전 물리 스텝 상태 보관.

    * 행동 지연 k: 새 행동이 들어온 정책 스텝에서 처음 k개 서브스텝은 직전 정책 스텝의 관절 목표를 유지하고,
      이후 서브스텝에 새 목표를 쓴다. 액추에이터(ImplicitActuator PD)·게인은 건드리지 않는다.
    * k, 관측 지연 d(0/1 물리 스텝)는 리셋마다 env별로 샘플.
    * 관측 지연용 상태: 정책 스텝의 마지막 서브스텝 직전(= 최종 상태보다 1 물리 스텝 전)의 관절 pos/vel, base ang vel.
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self._decimation = env.cfg.decimation
        probs = torch.tensor(cfg.delay_probs, dtype=torch.float, device=dev)
        if len(probs) > self._decimation + 1 or torch.any(probs < 0) or probs.sum() <= 0:
            raise ValueError(f"invalid delay_probs {cfg.delay_probs} for decimation {self._decimation}")
        self._probs = probs / probs.sum()
        if cfg.fixed_delay_steps is not None and not (0 <= cfg.fixed_delay_steps <= self._decimation):
            raise ValueError(f"fixed_delay_steps {cfg.fixed_delay_steps} out of range [0, {self._decimation}]")
        self.delay_steps = torch.zeros(n, dtype=torch.long, device=dev)  # 행동 지연 k (물리 스텝)
        self.obs_delay_steps = torch.zeros(n, dtype=torch.long, device=dev)  # 관측 지연 d (0/1)
        self._prev_target = torch.zeros_like(self._processed_actions)
        self._needs_init = torch.ones(n, dtype=torch.bool, device=dev)
        self._substep = 0
        a = self._asset
        self.prev_joint_pos = a.data.joint_pos.clone()
        self.prev_joint_vel = a.data.joint_vel.clone()
        self.prev_ang_vel_b = a.data.root_ang_vel_b.clone()
        self.substep_log: list | None = None  # 검증용: [(substep, target[:, 0 ] clone)]
        self._sample(torch.arange(n, device=dev))

    def _sample(self, env_ids: torch.Tensor):
        c = self.cfg
        if c.fixed_delay_steps is not None:
            self.delay_steps[env_ids] = c.fixed_delay_steps
        else:
            self.delay_steps[env_ids] = torch.multinomial(self._probs, len(env_ids), replacement=True)
        if c.fixed_obs_delay_steps is not None:
            self.obs_delay_steps[env_ids] = c.fixed_obs_delay_steps
        else:
            self.obs_delay_steps[env_ids] = (torch.rand(len(env_ids), device=self.device) < c.obs_delay_prob).long()

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._sample(env_ids)
        self._needs_init[env_ids] = True  # 다음 process_actions 에서 현재 관절각을 '직전 목표'로 사용

    def process_actions(self, actions: torch.Tensor):
        cur = self._asset.data.joint_pos[:, self._joint_ids]
        self._prev_target[:] = torch.where(self._needs_init[:, None], cur, self._processed_actions)
        self._needs_init[:] = False
        super().process_actions(actions)
        self._substep = 0

    def apply_actions(self):
        s = self._substep
        if s == self._decimation - 1:  # 최종 상태보다 1 물리 스텝 전 상태 보관
            a = self._asset
            self.prev_joint_pos[:] = a.data.joint_pos
            self.prev_joint_vel[:] = a.data.joint_vel
            self.prev_ang_vel_b[:] = a.data.root_ang_vel_b
        target = torch.where((s < self.delay_steps)[:, None], self._prev_target, self._processed_actions)
        self._asset.set_joint_position_target(target, joint_ids=self._joint_ids)
        if self.substep_log is not None:
            self.substep_log.append((s, target.clone()))
        self._substep += 1

    def obs_is_delayed(self, env) -> torch.Tensor:
        """관측을 1 물리 스텝 이전 값으로 줄 env 마스크 (리셋 직후 첫 관측은 이전 값이 없으므로 제외)."""
        return (self.obs_delay_steps == 1) & (env.episode_length_buf > 0)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    # P(k=0), P(k=1), P(k=2): 리셋마다 env별로 뽑는 행동 지연(물리 스텝, 1 스텝 = sim.dt = 5 ms)
    delay_probs: tuple = (0.4, 0.5, 0.1)
    fixed_delay_steps: int | None = None  # 지정하면 모든 env 에 고정 (Play 용)
    # 관측 지연: P(1 물리 스텝 이전 값)
    obs_delay_prob: float = 0.4
    fixed_obs_delay_steps: int | None = None


def _delay_term(env) -> DelayedJointPositionAction:
    return env.action_manager.get_term("joint_pos")


def joint_pos_rel_delayed(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """mdp.joint_pos_rel 과 같은 정의, env별로 1 물리 스텝 이전 값."""
    a = env.scene[asset_cfg.name]
    term = _delay_term(env)
    q = torch.where(term.obs_is_delayed(env)[:, None], term.prev_joint_pos, a.data.joint_pos)
    return q[:, asset_cfg.joint_ids] - a.data.default_joint_pos[:, asset_cfg.joint_ids]


def joint_vel_rel_delayed(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """mdp.joint_vel_rel 과 같은 정의, env별로 1 물리 스텝 이전 값."""
    a = env.scene[asset_cfg.name]
    term = _delay_term(env)
    v = torch.where(term.obs_is_delayed(env)[:, None], term.prev_joint_vel, a.data.joint_vel)
    return v[:, asset_cfg.joint_ids] - a.data.default_joint_vel[:, asset_cfg.joint_ids]


def base_ang_vel_delayed(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """mdp.base_ang_vel 과 같은 정의, env별로 1 물리 스텝 이전 값."""
    a = env.scene[asset_cfg.name]
    term = _delay_term(env)
    return torch.where(term.obs_is_delayed(env)[:, None], term.prev_ang_vel_b, a.data.root_ang_vel_b)
