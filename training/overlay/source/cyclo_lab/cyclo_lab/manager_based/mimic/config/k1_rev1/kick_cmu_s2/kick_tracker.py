"""Per-env state of one kick attempt, goal judgment, goal reward formulas and attempt statistics.

Pure torch (no Isaac Lab import), so it can be checked on the host
(~/rl_project/tools/kick_cmu_s2/host_check.py).

Frame: positions are relative to the env origin (the frame of the reference NPZ), z up from the ground.
An "attempt" runs from one reference resample to the next (env reset or clip loop).

Goal judgment (official course, k1_course/course_cfg.py ball_scored, moved to the training frame):
the goal sits on the kick direction through the ball spawn.
  * post line: the ball centre must cross it clear of the posts and the crossbar
    (|lateral| <= mouth_half_width, height <= mouth_height; the course has solid posts, training has none)
  * score line: ... and then get fully past the goal line (course ball_scored: y > top_y1 + radius)
A ball that touches a post in the course and still goes in counts as a miss here.
"""

from __future__ import annotations

import math

import torch

START_FLAT, START_REF0, START_MID = 0, 1, 2
START_NAMES = ("flat", "ref0", "mid")

# columns of the finished-attempt ring buffer
_TYPE, _CONTACT, _RIGHT, _DIR_VALID, _DIR_DEG, _SPEED, _TIME, _SCORED, _FAILED, _REACHED, _LATERAL = range(11)


class KickTracker:
    def __init__(
        self,
        num_envs: int,
        device,
        kick_direction: tuple[float, float],
        post_line: float,
        score_line: float,
        mouth_half_width: float,
        mouth_height: float,
        right_foot_index: int,
        contact_force_threshold: float = 1.0,
        contact_window_steps: int = 10,
        direction_min_displacement: float = 0.05,
        behind_distance: float = 0.5,
        buffer_size: int = 4096,
        overspeed_limit: float = 5.8,
    ):
        self.num_envs = num_envs
        self.device = device
        norm = math.hypot(*kick_direction)
        self.k = torch.tensor([kick_direction[0] / norm, kick_direction[1] / norm], dtype=torch.float32, device=device)
        self.n = torch.stack([-self.k[1], self.k[0]])  # left of the kick direction
        self.post_line = post_line
        self.score_line = score_line
        self.mouth_half_width = mouth_half_width
        self.mouth_height = mouth_height
        self.angle_tolerance = math.atan(mouth_half_width / post_line)
        self.right_foot_index = right_foot_index
        self.contact_force_threshold = contact_force_threshold
        self.contact_window_steps = contact_window_steps
        self.direction_min_displacement = direction_min_displacement
        self.behind_distance = behind_distance
        self.overspeed_limit = overspeed_limit

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(num_envs, *shape, dtype=dtype, device=device)

        self.spawn = zeros(3)
        self.goal = zeros(3)
        self.start_type = zeros(dtype=torch.long)
        self.age = zeros(dtype=torch.long)
        self.contacted = zeros(dtype=torch.bool)
        self.right_contact = zeros(dtype=torch.bool)
        self.contact_age = zeros(dtype=torch.long)
        self.contact_time = zeros()
        self.launch_speed = zeros()
        self.direction_error = zeros()  # rad, + = left of the kick direction
        self.direction_valid = zeros(dtype=torch.bool)
        self.min_target_distance = zeros()
        self.previous = zeros(3)  # (along, lateral, height) at the previous update
        self.post_checked = zeros(dtype=torch.bool)
        self.post_lateral = zeros()  # lateral offset at the post line [m], + = left; valid if post_checked
        self.through = zeros(dtype=torch.bool)
        self.scored = zeros(dtype=torch.bool)
        self.behind = zeros(dtype=torch.bool)

        self.buffer = torch.zeros(buffer_size, 11, dtype=torch.float32, device=device)
        self.buffer_count = 0
        self.buffer_next = 0

    # ------------------------------------------------------------------ attempt life cycle
    def reset(self, env_ids: torch.Tensor, spawn: torch.Tensor, goal: torch.Tensor, start_type: torch.Tensor):
        self.spawn[env_ids] = spawn
        self.goal[env_ids] = goal
        self.start_type[env_ids] = start_type
        for t in (self.age, self.contact_age):
            t[env_ids] = 0
        for t in (self.contacted, self.right_contact, self.direction_valid, self.post_checked, self.through,
                  self.scored, self.behind):
            t[env_ids] = False
        for t in (self.contact_time, self.launch_speed, self.direction_error, self.post_lateral):
            t[env_ids] = 0.0
        self.min_target_distance[env_ids] = 10.0
        self.previous[env_ids] = 0.0
        self.previous[env_ids, 2] = spawn[:, 2]

    def update(self, forces: torch.Tensor, ball_pos: torch.Tensor, ball_vel: torch.Tensor, time_s: torch.Tensor):
        """One policy step.

        Args:
            forces: (N, F) largest ball contact force [N] from each robot body during the step.
            ball_pos, ball_vel: (N, 3) ball centre / velocity, env-origin frame.
            time_s: (N,) reference time of this step.
        """
        self.age += 1
        hit = forces > self.contact_force_threshold
        new = hit.any(dim=1) & ~self.contacted
        self.contacted |= new
        self.contact_age[new] = self.age[new]
        self.contact_time[new] = time_s[new]
        window = self.contacted & (self.age - self.contact_age <= self.contact_window_steps)
        self.right_contact |= window & hit[:, self.right_foot_index]
        speed = torch.norm(ball_vel, dim=-1)
        self.launch_speed[:] = torch.where(window, torch.maximum(self.launch_speed, speed), self.launch_speed)

        disp = ball_pos[:, :2] - self.spawn[:, :2]
        along = disp @ self.k
        lateral = disp @ self.n
        height = ball_pos[:, 2]
        turn = window & (torch.norm(disp, dim=-1) > self.direction_min_displacement)
        self.direction_error[:] = torch.where(turn, torch.atan2(lateral, along), self.direction_error)
        self.direction_valid |= turn

        distance = torch.norm(ball_pos - self.goal, dim=-1)
        self.min_target_distance[:] = torch.where(
            self.contacted, torch.minimum(self.min_target_distance, distance), self.min_target_distance
        )

        prev_along = self.previous[:, 0]
        crossing = self.contacted & ~self.post_checked & (prev_along < self.post_line) & (along >= self.post_line)
        frac = (self.post_line - prev_along) / torch.clamp(along - prev_along, min=1e-6)
        lateral_c = self.previous[:, 1] + frac * (lateral - self.previous[:, 1])
        height_c = self.previous[:, 2] + frac * (height - self.previous[:, 2])
        self.through |= crossing & (lateral_c.abs() <= self.mouth_half_width) & (height_c <= self.mouth_height)
        self.post_lateral[:] = torch.where(crossing, lateral_c, self.post_lateral)
        self.post_checked |= crossing
        self.scored |= self.through & (along >= self.score_line)
        self.behind[:] = self.contacted & (along < -self.behind_distance)
        self.previous[:] = torch.stack([along, lateral, height], dim=-1)  # in place: resets may run outside inference mode

    def finish(self, env_ids: torch.Tensor, failed: torch.Tensor):
        """Store finished attempts. failed: (len(env_ids),) ended by a termination condition."""
        count = len(env_ids)
        if count == 0:
            return
        size = self.buffer.shape[0]
        if count > size:
            env_ids, failed, count = env_ids[-size:], failed[-size:], size
        row = torch.stack(
            [
                self.start_type[env_ids].float(),
                self.contacted[env_ids].float(),
                self.right_contact[env_ids].float(),
                self.direction_valid[env_ids].float(),
                torch.rad2deg(self.direction_error[env_ids]),
                self.launch_speed[env_ids],
                self.contact_time[env_ids],
                self.scored[env_ids].float(),
                failed.float(),
                self.post_checked[env_ids].float(),
                self.post_lateral[env_ids],
            ],
            dim=-1,
        )
        slots = (torch.arange(count, device=self.device) + self.buffer_next) % size
        self.buffer[slots] = row
        self.buffer_next = (self.buffer_next + count) % size
        self.buffer_count = min(self.buffer_count + count, size)

    # ------------------------------------------------------------------ statistics over the buffer
    def stats(self) -> dict[str, float]:
        """Rates over the last finished attempts. -1 = no sample yet."""
        data = self.buffer[: self.buffer_count]

        def mean(values: torch.Tensor) -> float:
            return float(values.float().mean()) if values.numel() else -1.0

        def median(values: torch.Tensor) -> float:
            return float(torch.quantile(values.float(), 0.5)) if values.numel() else -1.0

        contact = data[:, _CONTACT] > 0.5
        valid = data[:, _DIR_VALID] > 0.5
        direction = data[:, _DIR_DEG]
        within = valid & (direction.abs() <= math.degrees(self.angle_tolerance))
        out = {
            "kick_attempts": float(self.buffer_count),
            "kick_contact_rate": mean(contact),
            "kick_right_foot_rate": mean(data[:, _RIGHT]),
            "kick_dir_err_median_deg": median(direction[valid]),
            "kick_dir_abs_err_median_deg": median(direction[valid].abs()),
            "kick_dir_within_tol_rate": mean(within),
            "kick_score_rate": mean(data[:, _SCORED]),
            "kick_fall_rate": mean(data[:, _FAILED]),
            "kick_ball_speed_mean": mean(data[:, _SPEED][contact]),
            "kick_overspeed_rate": mean(data[:, _SPEED] > self.overspeed_limit),
            "kick_contact_time_median_s": median(data[:, _TIME][contact]),
            "kick_reached_post_line_rate": mean(data[:, _REACHED]),
            "kick_post_line_abs_lateral_median_m": median(data[:, _LATERAL][data[:, _REACHED] > 0.5].abs()),
        }
        for index, name in enumerate(START_NAMES):
            sub = data[data[:, _TYPE] == index]
            out[f"{name}_attempts"] = float(sub.shape[0])
            out[f"{name}_score_rate"] = mean(sub[:, _SCORED])
            out[f"{name}_fall_rate"] = mean(sub[:, _FAILED])
        return out

    # ------------------------------------------------------------------ reward values (unweighted)
    def reward_target_distance(self, std: float) -> torch.Tensor:
        """exp(-d_min^2 / std^2): closest 3-D approach of the ball to the goal point since the contact."""
        return self.contacted * torch.exp(-torch.square(self.min_target_distance) / std**2)

    def reward_direction(self, std: float, speed_gate: float) -> torch.Tensor:
        """exp(-(angle error / std)^2) of the ball displacement, scaled down for taps slower than speed_gate."""
        gate = torch.clamp(self.launch_speed / speed_gate, max=1.0)
        return self.direction_valid * torch.exp(-torch.square(self.direction_error / std)) * gate

    def reward_right_foot(self) -> torch.Tensor:
        return self.right_contact.float()

    def reward_over_line(self, behind_penalty: float) -> torch.Tensor:
        return self.scored.float() - behind_penalty * self.behind.float()

    def reward_ball_speed(self, reference_speed: float) -> torch.Tensor:
        return self.contacted * torch.clamp(self.launch_speed / reference_speed, max=1.0)

    def reward_overspeed(self, clip: float) -> torch.Tensor:
        """Speed above overspeed_limit [m/s], clipped (use with a negative weight)."""
        return self.contacted * torch.clamp(self.launch_speed - self.overspeed_limit, min=0.0, max=clip)


def foot_ball_distance_reward(
    distance: torch.Tensor,
    right_contact: torch.Tensor,
    time_s: torch.Tensor,
    std: float,
    contact_distance: float,
    end_time_s: float,
) -> torch.Tensor:
    """RoboNaldo robot_feet_ball_distance: 1 / (1 + (max(d - contact_distance, 0) / std)^2), held at 1
    after the right-foot contact, 0 once the reference is past end_time_s (recovery phase)."""
    excess = torch.clamp(distance - contact_distance, min=0.0)
    excess = torch.where(right_contact, torch.zeros_like(excess), excess)
    reward = 1.0 / (1.0 + torch.square(excess / std))
    return torch.where(time_s > end_time_s, torch.zeros_like(reward), reward)
