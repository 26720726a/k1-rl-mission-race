"""Stage-2b rewards and the clip-end termination (kick state: kick_tracker_s2b.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import cyclo_lab.manager_based.mimic.mdp as mimic_mdp
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2.kick_tracker import foot_ball_distance_reward
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2b.kick_s2b_command import KickStage2BCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _command(env: ManagerBasedRLEnv, command_name: str) -> KickStage2BCommand:
    command: KickStage2BCommand = env.command_manager.get_term(command_name)
    command.update_kick_state()
    return command


def reference_clip_end(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """The reference is on its last frame: one episode is one kick attempt."""
    command: KickStage2BCommand = env.command_manager.get_term(command_name)
    return command.frame_ids >= command.final_frame


def anchor_position_by_phase(
    env: ManagerBasedRLEnv, command_name: str, std: float, weight_before: float, weight_after: float
) -> torch.Tensor:
    """Anchor position tracking, weighted weight_before until the first ball contact and weight_after from then on."""
    command = _command(env, command_name)
    value = mimic_mdp.reference_anchor_position_tracking(env, command_name, std)
    return value * torch.where(command.tracker.contacted, weight_after, weight_before)


def anchor_orientation_by_phase(
    env: ManagerBasedRLEnv, command_name: str, std: float, weight_before: float, weight_after: float
) -> torch.Tensor:
    command = _command(env, command_name)
    value = mimic_mdp.reference_anchor_orientation_tracking(env, command_name, std)
    return value * torch.where(command.tracker.contacted, weight_after, weight_before)


def kicking_foot_ball_distance_before_contact(
    env: ManagerBasedRLEnv, command_name: str, std: float, contact_distance: float, end_time_s: float
) -> torch.Tensor:
    """Stage-2 foot-ball distance term, only until the first ball contact."""
    command = _command(env, command_name)
    foot = command.robot.data.body_pos_w[:, command.right_foot_body_id]
    distance = torch.norm(foot - command.ball.data.root_pos_w, dim=-1)
    value = foot_ball_distance_reward(
        distance, torch.zeros_like(command.tracker.contacted), command.frame_ids * command.dt, std,
        contact_distance, end_time_s,
    )
    return torch.where(command.tracker.contacted, torch.zeros_like(value), value)


def goal_scored_once(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_goal_once()


def ball_target_distance_once(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_target_once(std)


def ball_double_contact(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_double_contact()
