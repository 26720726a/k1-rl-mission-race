"""S3 reference command: the stage-2 start states and ball placement, one kick per episode, the course around the ball.

Extends KickStage2Command (../kick_cmu_s2/, not changed):
  * every attempt starts at clip frame 0 and ends with the clip (termination "clip_end"); no clip loop
  * the walls and the goal frame are put around the ball at every reset
  * kick judgment, goal events and metrics: KickS3Tracker
  * r_mimic (normalized tracking, anchor weight and anchor offset switching at a valid contact)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, quat_error_magnitude

import cyclo_lab.manager_based.mimic.mdp as mdp
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu.ball_goal import BallReferenceTrajectoryCommand
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2.kick_command import (
    KickStage2Command,
    KickStage2CommandCfg,
    yaw_quaternion,
)
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s3 import course
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s3.kick_s3_tracker import (
    KickS3Tracker,
    offset_reference,
    yaw_of,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

class KickS3Command(KickStage2Command):
    cfg: KickS3CommandCfg

    def __init__(self, cfg: KickS3CommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n = self.num_envs
        robot_names = [name for name in self.contact_body_names if name not in cfg.course_asset_names.values()]
        self.robot_filter_count = len(robot_names)
        if self.contact_body_names[: self.robot_filter_count] != robot_names:
            raise ValueError("ball contact filters must list the robot bodies first")
        self.walls_filter = self.contact_body_names.index(cfg.course_asset_names["course_walls"])
        self.frame_filter = self.contact_body_names.index(cfg.course_asset_names["goal_frame"])
        self.course_parts = [env.scene[name] for name in cfg.course_asset_names]
        self.structure_sensors = [env.scene.sensors[name] for name in cfg.structure_sensor_names]
        self.arena_yaw = course.arena_yaw(cfg.kick_direction)
        self.arena_quat = yaw_quaternion(torch.tensor([self.arena_yaw], device=self.device))[0]

        self.final_frame = self.reference.num_frames - 1
        self.end_frame = torch.full((n,), self.final_frame, dtype=torch.long, device=self.device)
        self.desynced = torch.zeros(n, dtype=torch.bool, device=self.device)
        # "left the playing area in this step", written by the out_of_area termination function every step.
        # (TerminationManager.get_term keeps an env's last done reason until another term fires for it.)
        self.out_now = torch.zeros(n, dtype=torch.bool, device=self.device)

        self.tracker = KickS3Tracker(
            n,
            self.device,
            self.dt,
            right_foot_index=self.contact_body_names.index(cfg.kicking_foot_body_name),
            goal_steps=cfg.goal_steps,
            valid_window_s=cfg.valid_window_s,
            direction_delay_s=cfg.direction_delay_s,
            direction_std=cfg.direction_std,
            direction_min_displacement=cfg.direction_min_displacement,
            score_share=cfg.score_share,
            direction_share=cfg.direction_share,
            early_share=cfg.early_share,
            anchor_weight_before=cfg.anchor_weight_before,
            anchor_weight_after=cfg.anchor_weight_after,
            anchor_ramp_s=cfg.anchor_ramp_s,
            score_line_y=course.SCORE_LINE_Y,
            score_half_width=course.SCORE_HALF_WIDTH,
            wall_face_y=course.NORTH,
            ball_radius=course.BALL_RADIUS,
            goal_gap=course.GOAL_GAP,
            crossbar_z=course.CROSSBAR_Z,
            contact_force_threshold=cfg.contact_force_threshold,
            buffer_size=cfg.stats_buffer_size,
        )
        # anchor offset fixed at a valid contact (world frame)
        self.contact_ref_pos = torch.zeros(n, 3, device=self.device)
        self.contact_robot_pos = torch.zeros(n, 3, device=self.device)
        self.yaw_offset = torch.zeros(n, device=self.device)
        # values of the current step
        self.mimic_value = torch.zeros(n, device=self.device)
        self.anchor_position_value = torch.zeros(n, device=self.device)
        self.anchor_orientation_value = torch.zeros(n, device=self.device)

    # ------------------------------------------------------------------ start of an attempt
    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        # stage-2 start state and ball; calls self.tracker.reset(...) through _reset_tracker below
        tracker, self.tracker = self.tracker, _IgnoreReset()
        try:
            super()._resample_command(env_ids)
        finally:
            self.tracker = tracker
        self.tracker.reset(env_ids, self.start_type[env_ids])
        self.contact_ref_pos[env_ids] = 0.0
        self.contact_robot_pos[env_ids] = 0.0
        self.yaw_offset[env_ids] = 0.0
        self.out_now[env_ids] = False
        self._place_course(env_ids)

        self.end_frame[env_ids] = self.final_frame
        self.desynced[env_ids] = False
        # Spread the clip phases of the envs: the attempts that begin with the first steps of the run end early
        # once.  (All envs are reset together at the start and every episode has the same length.)
        if self.cfg.desync_first_episode and self._env.common_step_counter <= 1:
            self.end_frame[env_ids] = torch.randint(
                self.cfg.desync_min_frame, self.final_frame + 1, (len(env_ids),), device=self.device
            )
            self.desynced[env_ids] = True

    def _place_course(self, env_ids: torch.Tensor):
        position = self.ball_spawn_position[env_ids] + self._env.scene.env_origins[env_ids]
        position[:, 2] = self._env.scene.env_origins[env_ids, 2]
        pose = torch.cat([position, self.arena_quat.expand(len(env_ids), 4)], dim=-1)
        for part in self.course_parts:
            part.write_root_pose_to_sim(pose, env_ids=env_ids)

    # ------------------------------------------------------------------ geometry
    def to_arena(self, points: torch.Tensor) -> torch.Tensor:
        """World points (N, ..., 3) -> arena frame (origin at the ball spawn on the ground)."""
        extra = points.dim() - 2
        origin = self._env.scene.env_origins.clone()
        origin[:, :2] += self.ball_spawn_position[:, :2]
        relative = points - origin.view(self.num_envs, *([1] * extra), 3)
        quat = self.arena_quat.expand(*points.shape[:-1], 4)
        return quat_apply_inverse(quat, relative)

    def robot_outside_area(self) -> torch.Tensor:
        """Any robot body (link origin) outside the rectangle of the course soccer section."""
        local = self.to_arena(self.robot.data.body_pos_w)
        x_min, x_max, y_min, y_max = course.RECTANGLE
        x, y = local[..., 0], local[..., 1]
        return ((x < x_min) | (x > x_max) | (y < y_min) | (y > y_max)).any(dim=1)

    # ------------------------------------------------------------------ one step
    def update_kick_state(self):
        """Contacts, judgment and tracking values, once per env step (called by the reward terms before resets)."""
        step = self._env.common_step_counter
        if step == self._kick_step:
            return
        self._kick_step = step
        history = torch.norm(self.contact_sensor.data.force_matrix_w_history, dim=-1).amax(dim=2)  # (N, H, F)
        threshold = self.cfg.contact_force_threshold
        robot_wall = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for sensor in self.structure_sensors:
            force = torch.norm(sensor.data.force_matrix_w_history, dim=-1)
            robot_wall |= (force > threshold).flatten(1).any(dim=1)
        self.tracker.update(
            history[:, :, : self.robot_filter_count],
            history[:, :, self.frame_filter].amax(dim=1),
            history[:, :, self.walls_filter].amax(dim=1),
            robot_wall,
            self.to_arena(self.ball.data.root_pos_w),
            torch.norm(self.ball.data.root_lin_vel_w, dim=-1),
            self.frame_ids * self.dt,
            self.out_now,
        )
        self._update_tracking()

    def _update_tracking(self):
        tracker = self.tracker
        new = tracker.new_valid
        if new.any():
            self.contact_ref_pos[new] = self.anchor_pos_w[new]
            self.contact_robot_pos[new] = self.robot_anchor_pos_w[new]
            turn = yaw_of(self.robot_anchor_quat_w[new]) - yaw_of(self.anchor_quat_w[new])
            self.yaw_offset[new] = torch.atan2(torch.sin(turn), torch.cos(turn))
        ref_pos, ref_quat = self.anchor_pos_w, self.anchor_quat_w
        moved_pos, moved_quat = offset_reference(
            ref_pos, ref_quat, self.contact_ref_pos, self.contact_robot_pos, self.yaw_offset
        )
        valid = tracker.valid[:, None]
        target_pos = torch.where(valid, moved_pos, ref_pos)
        target_quat = torch.where(valid, moved_quat, ref_quat)
        s = self.cfg.mimic_stds
        error = torch.sum(torch.square(target_pos - self.robot_anchor_pos_w), dim=-1)
        self.anchor_position_value[:] = torch.exp(-error / s["anchor_position"] ** 2)
        error = quat_error_magnitude(target_quat, self.robot_anchor_quat_w) ** 2
        self.anchor_orientation_value[:] = torch.exp(-error / s["anchor_orientation"] ** 2)

        name = self.cfg.log_name
        body = (
            mdp.reference_body_position_tracking(self._env, name, s["body_position"])
            + mdp.reference_body_orientation_tracking(self._env, name, s["body_orientation"])
            + mdp.reference_body_linear_velocity_tracking(self._env, name, s["body_linear_velocity"])
            + mdp.reference_body_angular_velocity_tracking(self._env, name, s["body_angular_velocity"])
        )
        weight = tracker.anchor_weight()
        anchor = weight * (self.anchor_position_value + self.anchor_orientation_value)
        self.mimic_value[:] = torch.nan_to_num((body + anchor) / (4.0 + 2.0 * weight))
        joint_rms = torch.sqrt(torch.mean(torch.square(self.joint_pos - self.robot_joint_pos), dim=-1))
        body_error = torch.norm(self.aligned_body_position_w - self.robot_body_pos_w, dim=-1).mean(dim=-1)
        tracker.add_tracking(self.mimic_value, joint_rms, body_error)

    # ------------------------------------------------------------------ end of an attempt
    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is not None and len(env_ids) > 0:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
            self.update_kick_state()
            terminated = self._env.termination_manager.terminated[ids]
            out = self.out_now[ids] & terminated
            completed = self.frame_ids[ids] >= self.final_frame
            # age > 1: drops the mimic first-step termination after a full env.reset().
            counted = (
                self.attempt_active[ids] & (terminated | completed) & (self.tracker.age[ids] > 1) & ~self.desynced[ids]
            )
            if counted.any():
                self.tracker.finish(ids[counted], (terminated & ~out)[counted], out[counted])
            self.attempt_active[ids] = False
        extras = BallReferenceTrajectoryCommand.reset(self, env_ids)
        extras.update(self.tracker.stats())
        return extras

    def _update_command(self):
        # no clip loop handling: the episode ends with the clip (termination "clip_end")
        BallReferenceTrajectoryCommand._update_command(self)


class _IgnoreReset:
    """Stands in for the tracker while the stage-2 start code runs (its reset signature differs)."""

    def reset(self, *args, **kwargs):
        pass


@configclass
class KickS3CommandCfg(KickStage2CommandCfg):
    class_type: type = KickS3Command

    course_asset_names: dict[str, str] = MISSING
    """Scene name of each course part -> last element of its prim path."""
    structure_sensor_names: tuple[str, ...] = MISSING
    """Contact sensors of the course parts against the robot bodies."""

    # judgment and goal reward (shares of goal_steps)
    goal_steps: int = 185
    valid_window_s: tuple[float, float] = (1.55, 1.95)
    direction_delay_s: float = 0.2
    direction_std: float = 0.30
    direction_min_displacement: float = 0.05
    score_share: float = 0.7
    direction_share: float = 0.3
    early_share: float = 0.2

    # tracking
    anchor_weight_before: float = 0.1
    anchor_weight_after: float = 0.5
    anchor_ramp_s: float = 0.2
    mimic_stds: dict[str, float] = MISSING

    desync_first_episode: bool = True
    desync_min_frame: int = 24
