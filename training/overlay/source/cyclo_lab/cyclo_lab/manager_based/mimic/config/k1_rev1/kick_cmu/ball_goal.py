"""Ball and goal terms for the KickCMU task.

* BallReferenceTrajectoryCommand: the mimic reference command, which also puts the ball back
  every time it resamples the reference (env reset and clip loop), as RoboNaldo does in
  MotionCommand._resample_command -> reset_ball. Unlike RoboNaldo, a start at or after
  ball_far_start_s (the kick is already happening) puts the ball at ball_far_position instead, so
  it is never spawned inside the robot.
* Observations: ball and goal position in the robot anchor frame.
* Startup event: hollow-sphere inertia for the ball (PhysX would otherwise use a solid sphere).
* Logging only: Metrics/reference_trajectory/fail_in_window and fail_outside_window - the fraction of resets
  that were failures (not time-outs) at a reference time inside / outside failure_window_s.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform, subtract_frame_transforms

from cyclo_lab.manager_based.mimic.mdp.commands import ReferenceTrajectoryCommand, ReferenceTrajectoryCommandCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


class BallReferenceTrajectoryCommand(ReferenceTrajectoryCommand):
    """Reference-trajectory command that resets a static ball together with the reference state."""

    cfg: BallReferenceTrajectoryCommandCfg

    def __init__(self, cfg: BallReferenceTrajectoryCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.ball: RigidObject = env.scene[cfg.ball_asset_name]
        self.ball_nominal_position = torch.tensor(cfg.ball_position, dtype=torch.float32, device=self.device)
        # First reference frame that counts as "the ball is already gone" (None: rule off).
        self.ball_far_start_frame = None
        if cfg.ball_far_start_s is not None:
            self.ball_far_start_frame = math.ceil(cfg.ball_far_start_s / env.step_dt - 1e-6)
            self.ball_far_nominal_position = torch.tensor(cfg.ball_far_position, dtype=torch.float32, device=self.device)
        self.metrics["fail_in_window"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["fail_outside_window"] = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        # Record where in the clip the finished episodes failed, before the base class logs and resamples.
        if env_ids is not None and len(env_ids) > 0:
            failed = self._env.termination_manager.terminated[env_ids]
            time_s = self.frame_ids[env_ids] * self._env.step_dt
            low, high = self.cfg.failure_window_s
            inside = (time_s >= low) & (time_s <= high)
            self.metrics["fail_in_window"][env_ids] = (failed & inside).float()
            self.metrics["fail_outside_window"][env_ids] = (failed & ~inside).float()
        return super().reset(env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if len(env_ids) == 0:
            return
        self._reset_ball(env_ids)

    def _reset_ball(self, env_ids: Sequence[int]):
        """Ball at rest, placed according to the reference frame the env starts from (env-origin frame).

        Before ball_far_start_s: nominal spot plus uniform XY noise. From then on: ball_far_position, no noise.
        """
        count = len(env_ids)
        state = self.ball.data.default_root_state[env_ids].clone()
        position = self.ball_nominal_position.repeat(count, 1)
        low, high = self.cfg.ball_position_noise_xy
        position[:, :2] += sample_uniform(low, high, (count, 2), device=self.device)
        if self.ball_far_start_frame is not None:
            far = self.frame_ids[env_ids] >= self.ball_far_start_frame
            position[far] = self.ball_far_nominal_position
        state[:, 0:3] = position + self._env.scene.env_origins[env_ids]
        state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        state[:, 7:13] = 0.0
        self.ball.write_root_state_to_sim(state, env_ids=env_ids)


@configclass
class BallReferenceTrajectoryCommandCfg(ReferenceTrajectoryCommandCfg):
    """Reference-trajectory command settings plus the ball reset."""

    class_type: type = BallReferenceTrajectoryCommand
    ball_asset_name: str = "ball"
    ball_position: tuple[float, float, float] = MISSING
    """Nominal ball centre relative to the env origin (the frame of the reference NPZ) [m]."""
    ball_position_noise_xy: tuple[float, float] = (0.0, 0.0)
    """Uniform range added to x and y independently at every reset [m]."""
    ball_far_start_s: float | None = None
    """Starts at a reference time >= this [s] get the ball at ball_far_position. None: always the nominal spot."""
    ball_far_position: tuple[float, float, float] | None = None
    """Ball centre for late starts, relative to the env origin [m]."""
    failure_window_s: tuple[float, float] = (0.0, 0.0)
    """Reference-time window [s] for the fail_in_window metric (logging only)."""


def ball_position_in_anchor_frame(env: ManagerBasedEnv, command_name: str, asset_name: str) -> torch.Tensor:
    """Ball centre expressed in the robot anchor (torso) frame. Shape (num_envs, 3)."""
    command: ReferenceTrajectoryCommand = env.command_manager.get_term(command_name)
    ball: RigidObject = env.scene[asset_name]
    position, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w, command.robot_anchor_quat_w, ball.data.root_pos_w
    )
    return position


def goal_position_in_anchor_frame(
    env: ManagerBasedEnv, command_name: str, goal_position: tuple[float, float, float]
) -> torch.Tensor:
    """Fixed goal point (given relative to the env origin) in the robot anchor frame. Shape (num_envs, 3)."""
    command: ReferenceTrajectoryCommand = env.command_manager.get_term(command_name)
    goal_w = env.scene.env_origins + torch.tensor(goal_position, dtype=torch.float32, device=env.device)
    position, _ = subtract_frame_transforms(command.robot_anchor_pos_w, command.robot_anchor_quat_w, goal_w)
    return position


def set_hollow_sphere_inertia(env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_name: str, radius: float):
    """Set I = 2/3 m r^2 on every ball (startup). Applies to all envs; env_ids is ignored."""
    view = env.scene[asset_name].root_physx_view
    masses = view.get_masses()
    inertias = view.get_inertias().clone()
    value = (2.0 / 3.0) * masses.view(-1) * radius**2
    inertias[:] = 0.0
    for diagonal in (0, 4, 8):
        inertias[:, diagonal] = value
    view.set_inertias(inertias, torch.arange(inertias.shape[0], dtype=torch.int32, device=inertias.device))
