"""State of one S3 attempt (= one episode = one kick): contact judgment, goal events, metrics, anchor offset.

Pure torch (no Isaac Lab import), so it is checked on the host (~/rl_project/tools/kick_cmu_s3/host_check.py).
All tensors are updated in place (the runner steps in inference mode; resets may run outside it).

Ball positions are in the arena frame (course.py): origin = ball spawn on the ground, +x right of the kick
direction, +y along it.  Goal rewards are kept in units of N (the stated per-episode maximum of r_goal):
score 0.7, direction 0.3, early contact -0.2.
"""

from __future__ import annotations

import math

import torch

START_FLAT, START_REF0, START_MID = 0, 1, 2

# columns of one finished attempt
COLUMNS = (
    "start_type", "contact", "contact_time", "in_window", "early", "right_foot", "valid", "scored", "in_goal",
    "dir_valid", "dir_deg", "frame_hit", "over_bar", "speed", "wall", "wall_steps", "out", "fallen",
    "mimic_sum", "goal_sum", "post_joint_rms", "post_body_error", "post_steps", "steps",
)
_C = {name: i for i, name in enumerate(COLUMNS)}


# ---------------------------------------------------------------------------- quaternions (w, x, y, z)
def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def yaw_of(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def offset_reference(
    ref_pos: torch.Tensor,
    ref_quat: torch.Tensor,
    contact_ref_pos: torch.Tensor,
    contact_robot_pos: torch.Tensor,
    yaw_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference anchor moved by the offset fixed at the contact.

    x, y: contact_robot + Rz(yaw_offset) (ref - contact_ref).  z: the reference's.  Orientation: Rz(yaw_offset) ref.
    """
    c, s = torch.cos(yaw_offset), torch.sin(yaw_offset)
    delta = ref_pos - contact_ref_pos
    x = contact_robot_pos[:, 0] + c * delta[:, 0] - s * delta[:, 1]
    y = contact_robot_pos[:, 1] + s * delta[:, 0] + c * delta[:, 1]
    zero = torch.zeros_like(yaw_offset)
    turn = torch.stack([torch.cos(yaw_offset / 2), zero, zero, torch.sin(yaw_offset / 2)], dim=-1)
    return torch.stack([x, y, ref_pos[:, 2]], dim=-1), quat_mul(turn, ref_quat)


class KickS3Tracker:
    def __init__(
        self,
        num_envs: int,
        device,
        step_dt: float,
        right_foot_index: int,
        goal_steps: int = 185,
        valid_window_s: tuple[float, float] = (1.55, 1.95),
        direction_delay_s: float = 0.2,
        direction_std: float = 0.30,
        direction_min_displacement: float = 0.05,
        score_share: float = 0.7,
        direction_share: float = 0.3,
        early_share: float = 0.2,
        anchor_weight_before: float = 0.1,
        anchor_weight_after: float = 0.5,
        anchor_ramp_s: float = 0.2,
        score_line_y: float = 1.481,
        score_half_width: float = 0.30,
        wall_face_y: float = 1.371,
        ball_radius: float = 0.11,
        goal_gap: float = 0.36,
        crossbar_z: float = 0.43,
        contact_force_threshold: float = 1.0,
        speed_window_steps: int = 10,
        buffer_size: int = 4096,
    ):
        self.num_envs, self.device, self.dt = num_envs, device, step_dt
        self.right_foot_index = right_foot_index
        self.goal_steps = goal_steps
        self.window = valid_window_s
        self.direction_delay_steps = round(direction_delay_s / step_dt)
        self.direction_std = direction_std
        self.direction_min_displacement = direction_min_displacement
        self.shares = (score_share, direction_share, early_share)
        self.anchor_before, self.anchor_after = anchor_weight_before, anchor_weight_after
        self.anchor_ramp_s = anchor_ramp_s
        self.score_line_y, self.score_half_width = score_line_y, score_half_width
        # ball centre height / position at which "over the crossbar" is judged
        self.over_plane_y = wall_face_y - ball_radius - 0.01
        self.over_half_width = goal_gap + ball_radius
        self.crossbar_z = crossbar_z
        self.threshold = contact_force_threshold
        self.speed_window_steps = speed_window_steps

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(num_envs, *shape, dtype=dtype, device=device)

        self.start_type = zeros(dtype=torch.long)
        self.age = zeros(dtype=torch.long)
        self.contacted = zeros(dtype=torch.bool)
        self.contact_age = zeros(dtype=torch.long)
        self.contact_time = zeros()
        self.right_first = zeros(dtype=torch.bool)
        self.valid = zeros(dtype=torch.bool)
        self.early = zeros(dtype=torch.bool)
        self.new_valid = zeros(dtype=torch.bool)  # valid contact detected in this step
        self.speed = zeros()
        self.dir_captured = zeros(dtype=torch.bool)
        self.dir_valid = zeros(dtype=torch.bool)
        self.dir_error = zeros()  # rad, + = left of the goal direction
        self.dir_paid = zeros(dtype=torch.bool)
        self.in_goal = zeros(dtype=torch.bool)  # official ball_scored seen (any kick)
        self.scored = zeros(dtype=torch.bool)  # in goal after a valid contact (rewarded)
        self.over_checked = zeros(dtype=torch.bool)
        self.over_bar = zeros(dtype=torch.bool)
        self.frame_hit = zeros(dtype=torch.bool)
        self.ball_wall_hit = zeros(dtype=torch.bool)
        self.robot_wall_now = zeros(dtype=torch.bool)
        self.wall_steps = zeros(dtype=torch.long)
        self.goal_paid = zeros()  # positive goal reward paid in this attempt (units of N)
        self.goal_sum = zeros()  # r_goal sum (units of N)
        self.mimic_sum = zeros()
        self.post_joint = zeros()
        self.post_body = zeros()
        self.post_steps = zeros(dtype=torch.long)
        # events of the current step (values read by the reward terms)
        self.ev_score = zeros()
        self.ev_direction = zeros()
        self.ev_early = zeros()
        self.ev_void = zeros()

        self.buffer = torch.zeros(buffer_size, len(COLUMNS), dtype=torch.float32, device=device)
        self.buffer_count = 0
        self.buffer_next = 0
        self.last_rows = zeros(len(COLUMNS))  # last finished attempt of each env (evaluation scripts)
        self.finished_count = zeros(dtype=torch.long)

    # ------------------------------------------------------------------ attempt life cycle
    def reset(self, env_ids: torch.Tensor, start_type: torch.Tensor):
        self.start_type[env_ids] = start_type
        for t in (self.age, self.contact_age, self.wall_steps, self.post_steps):
            t[env_ids] = 0
        for t in (self.contacted, self.right_first, self.valid, self.early, self.new_valid, self.dir_captured,
                  self.dir_valid, self.dir_paid, self.in_goal, self.scored, self.over_checked, self.over_bar,
                  self.frame_hit, self.ball_wall_hit, self.robot_wall_now):
            t[env_ids] = False
        for t in (self.contact_time, self.speed, self.dir_error, self.goal_paid, self.goal_sum, self.mimic_sum,
                  self.post_joint, self.post_body, self.ev_score, self.ev_direction, self.ev_early, self.ev_void):
            t[env_ids] = 0.0

    def update(
        self,
        robot_forces: torch.Tensor,
        ball_frame_force: torch.Tensor,
        ball_wall_force: torch.Tensor,
        robot_wall: torch.Tensor,
        ball_local: torch.Tensor,
        ball_speed: torch.Tensor,
        time_s: torch.Tensor,
        out_of_area: torch.Tensor,
    ):
        """One policy step.

        Args:
            robot_forces: (N, H, F) ball contact force [N] from each robot body, H physics substeps,
                index 0 = the latest substep (Isaac Lab force history).
            ball_frame_force, ball_wall_force: (N,) largest ball contact force with goal frame / walls.
            robot_wall: (N,) bool, a robot body touched a wall or the goal frame in this step.
            ball_local: (N, 3) ball centre in the arena frame.
            ball_speed: (N,) ball speed.
            time_s: (N,) reference (clip) time of this step.
            out_of_area: (N,) bool, the attempt ends in this step because the robot left the playing area.
        """
        self.age += 1
        for t in (self.ev_score, self.ev_direction, self.ev_early, self.ev_void):
            t[:] = 0.0

        # first contact: the earliest physics substep of the step with a robot-ball contact
        hit = robot_forces > self.threshold  # (N, H, F)
        any_sub = hit.any(dim=2)  # (N, H)
        new = any_sub.any(dim=1) & ~self.contacted
        history = hit.shape[1]
        earliest = history - 1 - torch.argmax(any_sub.flip(dims=[1]).int(), dim=1)
        right = hit[torch.arange(self.num_envs, device=self.device), earliest, self.right_foot_index]
        eps = 1e-6
        early = new & (time_s < self.window[0] - eps)
        in_window = (time_s >= self.window[0] - eps) & (time_s <= self.window[1] + eps)
        self.contacted |= new
        self.contact_age[:] = torch.where(new, self.age, self.contact_age)
        self.contact_time[:] = torch.where(new, time_s, self.contact_time)
        self.right_first[:] = torch.where(new, right, self.right_first)
        self.early |= early
        self.new_valid[:] = new & in_window & right
        self.valid |= self.new_valid

        since = self.age - self.contact_age
        window = self.contacted & (since <= self.speed_window_steps)
        self.speed[:] = torch.where(window, torch.maximum(self.speed, ball_speed), self.speed)

        # ball against the structure
        frame_now = ball_frame_force > self.threshold
        wall_now = ball_wall_force > self.threshold
        self.frame_hit |= frame_now
        self.ball_wall_hit |= wall_now

        # departure direction: displacement 0.2 s after the contact, or at the first structure contact before
        x, y, z = ball_local[:, 0], ball_local[:, 1], ball_local[:, 2]
        capture = self.contacted & ~self.dir_captured & ((since >= self.direction_delay_steps) | frame_now | wall_now)
        self.dir_valid |= capture & (torch.hypot(x, y) > self.direction_min_displacement)
        self.dir_error[:] = torch.where(capture, torch.atan2(-x, y), self.dir_error)
        self.dir_captured |= capture

        # goal (official ball_scored) and over the crossbar
        self.in_goal |= (y > self.score_line_y) & (x.abs() < self.score_half_width)
        reach = ~self.over_checked & (y >= self.over_plane_y) & (x.abs() <= self.over_half_width)
        self.over_bar |= reach & (z > self.crossbar_z)
        self.over_checked |= reach

        # events (nothing is paid in the step that leaves the playing area)
        allowed = ~out_of_area
        score = allowed & self.valid & self.in_goal & ~self.scored
        self.scored |= score
        direction = allowed & self.valid & ~self.dir_paid & (since >= self.direction_delay_steps) & self.dir_captured
        self.dir_paid |= direction
        value = torch.exp(-torch.square(self.dir_error / self.direction_std)) * self.dir_valid
        self.ev_score[:] = score.float()
        self.ev_direction[:] = torch.where(direction, value, torch.zeros_like(value))
        self.ev_early[:] = early.float()
        score_share, direction_share, early_share = self.shares
        self.ev_void[:] = torch.where(out_of_area, self.goal_paid, torch.zeros_like(self.goal_paid))
        gained = score_share * self.ev_score + direction_share * self.ev_direction
        self.goal_paid[:] = torch.where(out_of_area, torch.zeros_like(self.goal_paid), self.goal_paid + gained)
        self.goal_sum += gained - early_share * self.ev_early - self.ev_void

        self.robot_wall_now[:] = robot_wall
        self.wall_steps += robot_wall.long()

    def anchor_weight(self) -> torch.Tensor:
        """Weight of each anchor term inside r_mimic: ramps up over anchor_ramp_s from a valid contact."""
        progress = torch.clamp((self.age - self.contact_age).float() * self.dt / self.anchor_ramp_s, 0.0, 1.0)
        weight = self.anchor_before + (self.anchor_after - self.anchor_before) * progress
        return torch.where(self.valid, weight, torch.full_like(weight, self.anchor_before))

    def add_tracking(self, mimic: torch.Tensor, joint_rms: torch.Tensor, body_error: torch.Tensor):
        self.mimic_sum += mimic
        self.post_joint += joint_rms * self.contacted
        self.post_body += body_error * self.contacted
        self.post_steps += self.contacted.long()

    def finish(self, env_ids: torch.Tensor, fallen: torch.Tensor, out: torch.Tensor):
        """Store finished attempts. fallen / out: (len(env_ids),) ended by a fall term / by leaving the area."""
        count = len(env_ids)
        if count == 0:
            return
        i = env_ids
        t = self.contact_time[i]
        steps = self.age[i].clamp(min=1).float()
        post = self.post_steps[i].clamp(min=1).float()
        values = {
            "start_type": self.start_type[i], "contact": self.contacted[i], "contact_time": t,
            "in_window": self.contacted[i] & (t >= self.window[0] - 1e-6) & (t <= self.window[1] + 1e-6),
            "early": self.early[i], "right_foot": self.right_first[i], "valid": self.valid[i],
            "scored": self.scored[i] & ~out, "in_goal": self.in_goal[i], "dir_valid": self.dir_valid[i],
            "dir_deg": torch.rad2deg(self.dir_error[i]), "frame_hit": self.frame_hit[i],
            "over_bar": self.over_bar[i], "speed": self.speed[i], "wall": self.wall_steps[i] > 0,
            "wall_steps": self.wall_steps[i].float() / steps, "out": out, "fallen": fallen,
            "mimic_sum": self.mimic_sum[i], "goal_sum": self.goal_sum[i] * self.goal_steps,
            "post_joint_rms": self.post_joint[i] / post, "post_body_error": self.post_body[i] / post,
            "post_steps": self.post_steps[i], "steps": self.age[i],
        }
        row = torch.stack([values[name].float() for name in COLUMNS], dim=-1)
        self.last_rows[i] = row
        self.finished_count[i] += 1
        size = self.buffer.shape[0]
        if count > size:
            row, count = row[-size:], size
        slots = (torch.arange(count, device=self.device) + self.buffer_next) % size
        self.buffer[slots] = row
        self.buffer_next = (self.buffer_next + count) % size
        self.buffer_count = min(self.buffer_count + count, size)

    # ------------------------------------------------------------------ statistics over the buffer
    def stats(self) -> dict[str, float]:
        return summarize(self.buffer[: self.buffer_count])


def summarize(data: torch.Tensor) -> dict[str, float]:
    """Rates over finished attempts (rows of COLUMNS). -1 = no sample yet."""

    def col(rows, name):
        return rows[:, _C[name]]

    def mean(values):
        return float(values.float().mean()) if values.numel() else -1.0

    def median(values):
        return float(torch.quantile(values.float(), 0.5)) if values.numel() else -1.0

    contact = data[col(data, "contact") > 0.5]
    directed = data[(col(data, "contact") > 0.5) & (col(data, "dir_valid") > 0.5)]
    post = data[col(data, "post_steps") > 0.5]
    out = {
        "kick_attempts": float(data.shape[0]),
        "kick_score_rate": mean(col(data, "scored")),
        "kick_in_goal_any_rate": mean(col(data, "in_goal")),
        "kick_contact_rate": mean(col(data, "contact")),
        "kick_contact_time_median_s": median(col(contact, "contact_time")),
        "kick_contact_in_window_rate": mean(col(data, "in_window")),
        "kick_early_contact_rate": mean(col(data, "early")),
        "kick_right_foot_rate": mean(col(data, "right_foot")),
        "kick_valid_contact_rate": mean(col(data, "valid")),
        "kick_dir_err_median_deg": median(col(directed, "dir_deg")),
        "kick_dir_abs_err_median_deg": median(col(directed, "dir_deg").abs()),
        "kick_frame_hit_rate": mean(col(data, "frame_hit")),
        "kick_over_bar_rate": mean(col(data, "over_bar")),
        "kick_ball_speed_mean": mean(col(contact, "speed")),
        "wall_contact_rate": mean(col(data, "wall")),
        "wall_contact_step_fraction": mean(col(data, "wall_steps")),
        "out_of_area_rate": mean(col(data, "out")),
        "kick_fall_rate": mean(col(data, "fallen")),
        "post_contact_joint_rms_rad": mean(col(post, "post_joint_rms")),
        "post_contact_body_error_m": mean(col(post, "post_body_error")),
        "r_mimic_sum": mean(col(data, "mimic_sum")),
        "r_goal_sum": mean(col(data, "goal_sum")),
        "episode_steps_mean": mean(col(data, "steps")),
    }
    for index, name in ((START_FLAT, "flat"), (START_REF0, "ref0")):
        rows = data[col(data, "start_type") == index]
        out[f"{name}_attempts"] = float(rows.shape[0])
        out[f"{name}_score_rate"] = mean(col(rows, "scored"))
        out[f"{name}_fall_rate"] = mean(col(rows, "fallen"))
    return out


def direction_reward_table(errors_deg, std: float = 0.30) -> list[float]:
    """exp(-(error / std)^2) for errors in degrees (report helper)."""
    return [math.exp(-((math.radians(e) / std) ** 2)) for e in errors_deg]
