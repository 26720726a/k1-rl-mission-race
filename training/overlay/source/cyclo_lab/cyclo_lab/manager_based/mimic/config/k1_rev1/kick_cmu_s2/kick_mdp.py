"""Stage-2 observation and reward terms (formulas in kick_tracker.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.utils.math import matrix_from_quat, quat_mul, subtract_frame_transforms

from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2.kick_command import KickStage2Command, yaw_quaternion
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2.kick_tracker import foot_ball_distance_reward

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def reference_anchor_orientation_entry_aligned_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """mdp.reference_anchor_orientation_b with the reference turned by the entry pelvis yaw (policy group)."""
    command: KickStage2Command = env.command_manager.get_term(command_name)
    reference = quat_mul(yaw_quaternion(command.policy_reference_yaw), command.anchor_quat_w)
    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w, command.robot_anchor_quat_w, command.anchor_pos_w, reference
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


def goal_position_per_env_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """This attempt's goal point in the robot anchor (torso) frame. Shape (num_envs, 3)."""
    command: KickStage2Command = env.command_manager.get_term(command_name)
    goal_w = env.scene.env_origins + command.goal_position
    position, _ = subtract_frame_transforms(command.robot_anchor_pos_w, command.robot_anchor_quat_w, goal_w)
    return position


def _command(env: ManagerBasedRLEnv, command_name: str) -> KickStage2Command:
    command: KickStage2Command = env.command_manager.get_term(command_name)
    command.update_kick_state()
    return command


def ball_target_distance(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_target_distance(std)


def ball_contact_direction(env: ManagerBasedRLEnv, command_name: str, std: float, speed_gate: float) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_direction(std, speed_gate)


def right_foot_ball_contact(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_right_foot()


def ball_over_goal_line(env: ManagerBasedRLEnv, command_name: str, behind_penalty: float) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_over_line(behind_penalty)


def ball_launch_speed(env: ManagerBasedRLEnv, command_name: str, reference_speed: float) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_ball_speed(reference_speed)


def ball_overspeed(env: ManagerBasedRLEnv, command_name: str, clip: float) -> torch.Tensor:
    return _command(env, command_name).tracker.reward_overspeed(clip)


def kicking_foot_ball_distance(
    env: ManagerBasedRLEnv, command_name: str, std: float, contact_distance: float, end_time_s: float
) -> torch.Tensor:
    command = _command(env, command_name)
    foot = command.robot.data.body_pos_w[:, command.right_foot_body_id]
    distance = torch.norm(foot - command.ball.data.root_pos_w, dim=-1)
    return foot_ball_distance_reward(
        distance, command.tracker.right_contact, command.frame_ids * command.dt, std, contact_distance, end_time_s
    )
