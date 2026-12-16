"""Stage-2 reference command: start states, ball / goal placement, kick state and metrics.

Extends the stage-1 BallReferenceTrajectoryCommand (../kick_cmu/ball_goal.py); nothing there is changed.

Start state of every attempt (env reset and clip loop):
  * reference frame 0 with probability frame0_fraction, else uniform in [1, early_start_end_s) frames
  * of the frame-0 starts, flat_start_fraction puts the robot in a standing pose (flat-walking entry) with
    the pelvis at the reference frame-0 pelvis x / y and yaw; the rest use reference frame 0
  * the mimic reset noise is added to both (pose, velocity, joints); the yaw range is robot_yaw_range
Ball: nominal spot + uniform x / y within ball_xy_range, at rest. Goal point: goal_distance from the ball
along the kick direction, so it moves with the ball.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, sample_uniform

from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu.ball_goal import (
    BallReferenceTrajectoryCommand,
    BallReferenceTrajectoryCommandCfg,
)
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2.kick_tracker import (
    START_FLAT,
    START_MID,
    START_REF0,
    KickTracker,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def yaw_of(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_quaternion(yaw: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(yaw)
    return quat_from_euler_xyz(zero, zero, yaw)


class KickStage2Command(BallReferenceTrajectoryCommand):
    cfg: KickStage2CommandCfg

    def __init__(self, cfg: KickStage2CommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n = self.num_envs
        self.dt = env.step_dt
        self.early_start_end_frame = math.ceil(cfg.early_start_end_s / self.dt - 1e-6)  # exclusive
        if not 1 < self.early_start_end_frame <= self.reference.num_frames:
            raise ValueError(f"early_start_end_s {cfg.early_start_end_s} gives no early start frame")

        names = list(self.robot.joint_names)

        def pose_tensor(pose: dict[str, float]) -> torch.Tensor:
            if sorted(pose) != sorted(names):
                raise ValueError(f"flat pose joints differ from the robot joints: {sorted(set(pose) ^ set(names))}")
            return torch.tensor([pose[j] for j in names], dtype=torch.float32, device=self.device)

        self.flat_pose_a = pose_tensor(cfg.flat_pose_a)
        self.flat_pose_b = pose_tensor(cfg.flat_pose_b)
        self.right_foot_body_id = self.robot.body_names.index(cfg.kicking_foot_body_name)

        direction = torch.tensor(cfg.kick_direction, dtype=torch.float32, device=self.device)
        self.kick_direction = direction / torch.norm(direction)

        sensor = env.scene.sensors[cfg.contact_sensor_name]
        self.contact_sensor = sensor
        self.contact_body_names = [path.rsplit("/", 1)[-1] for path in sensor.cfg.filter_prim_paths_expr]
        self.tracker = KickTracker(
            n,
            self.device,
            kick_direction=cfg.kick_direction,
            post_line=cfg.post_line_distance,
            score_line=cfg.score_line_distance,
            mouth_half_width=cfg.mouth_half_width,
            mouth_height=cfg.mouth_height,
            right_foot_index=self.contact_body_names.index(cfg.kicking_foot_body_name),
            contact_force_threshold=cfg.contact_force_threshold,
            contact_window_steps=cfg.contact_window_steps,
            buffer_size=cfg.stats_buffer_size,
            overspeed_limit=cfg.overspeed_limit,
        )

        self.goal_position = torch.zeros(n, 3, device=self.device)  # env-origin frame
        self.ball_spawn_position = torch.zeros(n, 3, device=self.device)
        self.policy_reference_yaw = torch.zeros(n, device=self.device)
        self.start_type = torch.zeros(n, dtype=torch.long, device=self.device)
        self.start_frame = torch.zeros(n, dtype=torch.long, device=self.device)
        self.start_blend = torch.zeros(n, device=self.device)  # u of the standing pose (standing starts)
        self.attempt_active = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._kick_step = -1

    # ------------------------------------------------------------------ start states
    def curriculum_scale(self) -> float:
        """Factor on ball_xy_range and robot_yaw_range: start_scale -> 1 over curriculum_steps env steps."""
        if self.cfg.curriculum_steps <= 0:
            return 1.0
        progress = min(self._env.common_step_counter / self.cfg.curriculum_steps, 1.0)
        return self.cfg.curriculum_start_scale + (1.0 - self.cfg.curriculum_start_scale) * progress

    def _sample_start_frames(self, env_ids: torch.Tensor):
        count = len(env_ids)
        frames = torch.zeros(count, dtype=torch.long, device=self.device)
        if not self.cfg.start_from_zero:
            early = torch.rand(count, device=self.device) >= self.cfg.frame0_fraction
            random_frames = torch.randint(1, self.early_start_end_frame, (count,), device=self.device)
            frames = torch.where(early, random_frames, frames)
        self.frame_ids[env_ids] = frames

    def _flat_root_height(self, blend: torch.Tensor) -> torch.Tensor:
        """Pelvis height with both soles on the ground: quadratic through blend 0, 0.5, 1."""
        h0, h_half, h1 = self.cfg.flat_root_height
        bulge = h_half - 0.5 * (h0 + h1)
        return h0 + (h1 - h0) * blend + 4.0 * bulge * blend * (1.0 - blend)

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        count = len(env_ids)
        self._sample_start_frames(env_ids)
        frames = self.frame_ids[env_ids]
        flat = (frames == 0) & (torch.rand(count, device=self.device) < self.cfg.flat_start_fraction)
        origins = self._env.scene.env_origins[env_ids]

        # reference state (indexing makes copies)
        root_pos = self.body_pos_w[env_ids, 0]
        root_ori = self.body_quat_w[env_ids, 0]
        root_lin_vel = self.body_lin_vel_w[env_ids, 0]
        root_ang_vel = self.body_ang_vel_w[env_ids, 0]
        joint_pos = self.joint_pos[env_ids]
        joint_vel = self.joint_vel[env_ids]

        # standing pose in place of the reference state
        low, high = self.cfg.flat_pose_blend
        blend = sample_uniform(low, high, (count,), device=self.device)
        flat_pos = self.reference.body_position_w[0, 0].repeat(count, 1)
        flat_pos[:, 2] = self._flat_root_height(blend)
        flat_yaw = yaw_of(self.reference.body_orientation_w[0, 0]).repeat(count)
        flat_joint = self.flat_pose_a + blend[:, None] * (self.flat_pose_b - self.flat_pose_a)
        mask = flat[:, None]
        root_pos = torch.where(mask, flat_pos + origins, root_pos)
        root_ori = torch.where(mask, yaw_quaternion(flat_yaw), root_ori)
        root_lin_vel = torch.where(mask, torch.zeros_like(root_lin_vel), root_lin_vel)
        root_ang_vel = torch.where(mask, torch.zeros_like(root_ang_vel), root_ang_vel)
        joint_pos = torch.where(mask, flat_joint, joint_pos)
        joint_vel = torch.where(mask, torch.zeros_like(joint_vel), joint_vel)

        # reset noise (same distributions as the mimic command; yaw range from robot_yaw_range)
        scale = self.curriculum_scale()
        yaw_range = self.cfg.robot_yaw_range * scale
        ranges = [self.cfg.reset_pose_noise.get(key, (0.0, 0.0)) for key in _AXES[:5]] + [(-yaw_range, yaw_range)]
        ranges = torch.tensor(ranges, device=self.device)
        noise = sample_uniform(ranges[:, 0], ranges[:, 1], (count, 6), device=self.device)
        root_pos = root_pos + noise[:, 0:3]
        root_pos[:, 2] += self.cfg.reset_height_offset
        root_ori = quat_mul(quat_from_euler_xyz(noise[:, 3], noise[:, 4], noise[:, 5]), root_ori)
        ranges = torch.tensor([self.cfg.reset_velocity_noise.get(key, (0.0, 0.0)) for key in _AXES], device=self.device)
        noise = sample_uniform(ranges[:, 0], ranges[:, 1], (count, 6), device=self.device)
        root_lin_vel = root_lin_vel + noise[:, :3]
        root_ang_vel = root_ang_vel + noise[:, 3:]
        joint_pos = joint_pos + sample_uniform(*self.cfg.reset_joint_position_noise, joint_pos.shape, joint_pos.device)
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])

        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1), env_ids=env_ids
        )

        self._reset_ball(env_ids)

        # Yaw the deployment applies to the reference at skill entry: robot pelvis yaw onto the reference
        # pelvis yaw (official_port/kick_align.py), from the root state just written.
        if self.cfg.align_policy_reference_yaw:
            turn = yaw_of(root_ori) - yaw_of(self.reference.body_orientation_w[frames, 0])
            self.policy_reference_yaw[env_ids] = torch.atan2(torch.sin(turn), torch.cos(turn))
        else:
            self.policy_reference_yaw[env_ids] = 0.0

        start_type = torch.full((count,), START_MID, dtype=torch.long, device=self.device)
        start_type[frames == 0] = START_REF0
        start_type[flat] = START_FLAT
        self.start_type[env_ids] = start_type
        self.start_frame[env_ids] = frames
        self.start_blend[env_ids] = blend
        self.tracker.reset(env_ids, self.ball_spawn_position[env_ids], self.goal_position[env_ids], start_type)
        self.attempt_active[env_ids] = True

    def _reset_ball(self, env_ids: torch.Tensor):
        count = len(env_ids)
        amplitude = self.cfg.ball_xy_range * self.curriculum_scale()
        position = self.ball_nominal_position.repeat(count, 1)
        position[:, :2] += sample_uniform(-amplitude, amplitude, (count, 2), device=self.device)
        state = self.ball.data.default_root_state[env_ids].clone()
        state[:, 0:3] = position + self._env.scene.env_origins[env_ids]
        state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
        state[:, 7:13] = 0.0
        self.ball.write_root_state_to_sim(state, env_ids=env_ids)
        goal = position.clone()
        goal[:, :2] += self.cfg.goal_distance * self.kick_direction
        goal[:, 2] = self.cfg.goal_height
        self.ball_spawn_position[env_ids] = position
        self.goal_position[env_ids] = goal

    # ------------------------------------------------------------------ kick state and metrics
    def update_kick_state(self):
        """Read the ball and its contacts once per env step (called by the reward terms before resets)."""
        step = self._env.common_step_counter
        if step == self._kick_step:
            return
        self._kick_step = step
        history = self.contact_sensor.data.force_matrix_w_history  # (N, substeps, 1, bodies, 3)
        forces = torch.norm(history, dim=-1).amax(dim=(1, 2))
        ball_pos = self.ball.data.root_pos_w - self._env.scene.env_origins
        self.tracker.update(forces, ball_pos, self.ball.data.root_lin_vel_w, self.frame_ids * self.dt)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is not None and len(env_ids) > 0:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
            self.update_kick_state()
            terminated = self._env.termination_manager.terminated[ids]
            completed = self.frame_ids[ids] >= self.reference.num_frames - 1
            # age > 1: drops the mimic first-step termination after a full env.reset() (all envs at once).
            # episode_length_buf cannot tell: the runner randomizes it at the start of training.
            counted = self.attempt_active[ids] & (terminated | completed) & (self.tracker.age[ids] > 1)
            if counted.any():
                self.tracker.finish(ids[counted], terminated[counted])
            self.attempt_active[ids] = False
        extras = super().reset(env_ids)
        extras.update(self.tracker.stats())
        extras["kick_range_scale"] = self.curriculum_scale()
        return extras

    def _update_command(self):
        # attempts that reach the end of the clip in this step (the base class resamples them)
        ending = torch.where(self.attempt_active & (self.frame_ids + 1 >= self.reference.num_frames))[0]
        if len(ending) > 0:
            self.update_kick_state()
            self.tracker.finish(ending, torch.zeros(len(ending), dtype=torch.bool, device=self.device))
            self.attempt_active[ending] = False
            if self.cfg.reset_actions_on_clip_loop:
                # a new attempt starts like a skill entry: last action 0, new delay sample
                self._env.action_manager.reset(ending)
            # The env fills extras["log"] only when envs reset: refresh the kick statistics here too.
            log = self._env.extras.get("log")
            if log is not None:
                for name, value in self.tracker.stats().items():
                    log[f"Metrics/{self.cfg.log_name}/{name}"] = value
        super()._update_command()


@configclass
class KickStage2CommandCfg(BallReferenceTrajectoryCommandCfg):
    class_type: type = KickStage2Command

    # start states
    frame0_fraction: float = 0.9
    """Probability that an attempt starts at reference frame 0."""
    early_start_end_s: float = 1.70
    """The other starts are uniform over frames [1, early_start_end_s)."""
    flat_start_fraction: float = 0.5
    """Share of the frame-0 starts that use the standing pose."""
    flat_pose_a: dict[str, float] = MISSING
    flat_pose_b: dict[str, float] = MISSING
    flat_pose_blend: tuple[float, float] = (0.0, 0.0)
    """pose = a + u (b - a), u uniform in this range per attempt. (0, 0): pose a only, (1, 1): pose b only."""
    flat_root_height: tuple[float, float, float] = MISSING
    """Pelvis height [m] with the soles on the ground at u = 0, 0.5, 1."""
    robot_yaw_range: float = 0.175
    """Half range [rad] of the root yaw noise at every start (replaces reset_pose_noise['yaw'])."""
    reset_height_offset: float = 0.0
    """Added to the root height of every start [m]."""
    reset_actions_on_clip_loop: bool = True
    align_policy_reference_yaw: bool = True
    """Policy anchor-orientation observation uses the reference turned by (start pelvis yaw - reference
    pelvis yaw), as the deployment does at skill entry. False: the world-fixed reference of stage 1."""

    # ball and goal (env-origin frame)
    ball_xy_range: float = 0.10
    """Half range [m] of the ball x and y offsets."""
    curriculum_steps: int = 0
    """Env steps over which ball_xy_range and robot_yaw_range grow to full size. 0: off."""
    curriculum_start_scale: float = 0.5
    kick_direction: tuple[float, float] = MISSING
    goal_distance: float = MISSING
    goal_height: float = MISSING

    # judgment
    post_line_distance: float = MISSING
    score_line_distance: float = MISSING
    mouth_half_width: float = MISSING
    mouth_height: float = MISSING
    overspeed_limit: float = 5.8
    kicking_foot_body_name: str = "right_ankle_roll_link"
    contact_sensor_name: str = "ball_contact"
    log_name: str = "reference_trajectory"
    """Command term name, used for the metric tags."""
    contact_force_threshold: float = 1.0
    contact_window_steps: int = 10
    stats_buffer_size: int = 4096
