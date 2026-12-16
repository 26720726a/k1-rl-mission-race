"""S3 reward and termination terms. Values are unweighted; the weights are set in kick_cmu_s3_env_cfg.py."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s3.kick_s3_command import KickS3Command

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _command(env: ManagerBasedRLEnv, command_name: str) -> KickS3Command:
    command: KickS3Command = env.command_manager.get_term(command_name)
    command.update_kick_state()
    return command


# ------------------------------------------------------------------ rewards
def mimic(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).mimic_value


def goal_scored(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).tracker.ev_score


def goal_direction(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).tracker.ev_direction


def early_contact(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).tracker.ev_early


def goal_void(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Goal reward already paid (share of N), taken back in the step the robot leaves the playing area."""
    return _command(env, command_name).tracker.ev_void


def wall_contact(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).tracker.robot_wall_now.float()


def left_area(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return _command(env, command_name).out_now.float()


# ------------------------------------------------------------------ terminations
def clip_end(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: KickS3Command = env.command_manager.get_term(command_name)
    return command.frame_ids >= command.end_frame


def robot_out_of_area(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: KickS3Command = env.command_manager.get_term(command_name)
    command.out_now[:] = command.robot_outside_area()
    return command.out_now
