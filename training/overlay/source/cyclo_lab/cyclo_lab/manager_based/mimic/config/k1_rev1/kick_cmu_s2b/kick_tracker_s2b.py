"""Stage-2b additions to the stage-2 kick tracker (pure torch; checked by tools/kick_cmu_s2b/host_check.py).

* goal rewards as one-off events: "scored" once at the scoring step, "target" once when the ball gets past
  the score-line distance or, if it never does, on the last clip frame
* double contact: a new ball contact after at least double_gap_steps without one
* optional gate: goal rewards only if the first contact is at or after min_contact_time_s (0: off)
* tracking error before / after the first contact, per attempt
"""

from __future__ import annotations

import torch

from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2.kick_tracker import START_MID, KickTracker

# columns of the extra ring buffer (same slots as the stage-2 buffer)
_EXTRA, _GOAL_PAID, _PRE_N, _PRE_JOINT, _PRE_BODY, _POST_N, _POST_JOINT, _POST_BODY = range(8)


class KickTrackerS2B(KickTracker):
    def __init__(
        self,
        num_envs: int,
        device,
        *args,
        final_time_s: float,
        double_gap_steps: int = 5,
        min_contact_time_s: float = 0.0,
        early_contact_time_s: float = 1.4,
        **kwargs,
    ):
        super().__init__(num_envs, device, *args, **kwargs)
        self.final_time_s = final_time_s
        self.double_gap_steps = double_gap_steps
        self.min_contact_time_s = min_contact_time_s
        self.early_contact_time_s = early_contact_time_s

        def zeros(dtype=torch.float32):
            return torch.zeros(num_envs, dtype=dtype, device=device)

        self.goal_paid = zeros(torch.bool)
        self.target_paid = zeros(torch.bool)
        self.score_event = zeros(torch.bool)
        self.target_event = zeros(torch.bool)
        self.extra_event = zeros(torch.bool)
        self.extra_count = zeros(torch.long)
        self.last_hit_age = zeros(torch.long)
        self.error_sums = torch.zeros(num_envs, 6, device=device)  # pre n, joint, body; post n, joint, body
        self.extra_buffer = torch.zeros(self.buffer.shape[0], 8, dtype=torch.float32, device=device)

    # ------------------------------------------------------------------ attempt life cycle
    def reset(self, env_ids, spawn, goal, start_type):
        super().reset(env_ids, spawn, goal, start_type)
        for t in (self.goal_paid, self.target_paid, self.score_event, self.target_event, self.extra_event):
            t[env_ids] = False
        self.extra_count[env_ids] = 0
        self.last_hit_age[env_ids] = 0
        self.error_sums[env_ids] = 0.0

    def update(self, forces, ball_pos, ball_vel, time_s):
        contacted_before = self.contacted.clone()
        super().update(forces, ball_pos, ball_vel, time_s)
        hit = (forces > self.contact_force_threshold).any(dim=1)
        self.extra_event[:] = hit & contacted_before & (self.age - self.last_hit_age > self.double_gap_steps)
        self.extra_count += self.extra_event
        self.last_hit_age[:] = torch.where(hit, self.age, self.last_hit_age)

        allowed = self.allowed()
        self.score_event[:] = self.scored & allowed & ~self.goal_paid
        self.goal_paid |= self.score_event
        final = time_s >= self.final_time_s - 1e-6
        past_line = self.previous[:, 0] >= self.score_line
        self.target_event[:] = allowed & ~self.target_paid & (past_line | final)
        self.target_paid |= self.target_event

    def add_tracking_error(self, joint_rms: torch.Tensor, body_error: torch.Tensor):
        """One step's tracking error, counted after the first contact or before it."""
        post = self.contacted.float()
        pre = 1.0 - post
        step = torch.stack([pre, pre * joint_rms, pre * body_error, post, post * joint_rms, post * body_error], dim=-1)
        self.error_sums += step

    def finish(self, env_ids, failed):
        count = len(env_ids)
        if count == 0:
            return
        size = self.buffer.shape[0]
        ids = env_ids[-size:] if count > size else env_ids
        slots = (torch.arange(len(ids), device=self.device) + self.buffer_next) % size
        sums = self.error_sums[ids]
        pre_n, post_n = sums[:, 0], sums[:, 3]
        row = torch.stack(
            [
                self.extra_count[ids].float(),
                self.goal_paid[ids].float(),
                pre_n,
                sums[:, 1] / pre_n.clamp(min=1.0),
                sums[:, 2] / pre_n.clamp(min=1.0),
                post_n,
                sums[:, 4] / post_n.clamp(min=1.0),
                sums[:, 5] / post_n.clamp(min=1.0),
            ],
            dim=-1,
        )
        super().finish(env_ids, failed)
        self.extra_buffer[slots] = row

    def stats(self) -> dict[str, float]:
        out = super().stats()
        data = self.buffer[: self.buffer_count]
        extra = self.extra_buffer[: self.buffer_count]

        def mean(values):
            return float(values.float().mean()) if values.numel() else -1.0

        def median(values):
            return float(torch.quantile(values.float(), 0.5)) if values.numel() else -1.0

        contact = data[:, 1] > 0.5
        from_zero = contact & (data[:, 0] < START_MID)  # frame-0 starts: contact time = time since the start
        times = data[:, 6][from_zero]
        has_post, has_pre = extra[:, _POST_N] > 0, extra[:, _PRE_N] > 0
        out.update(
            {
                "kick_double_contact_rate": mean(extra[:, _EXTRA][contact] > 0),
                "kick_extra_contacts_mean": mean(extra[:, _EXTRA][contact]),
                "kick_goal_reward_rate": mean(extra[:, _GOAL_PAID]),
                "kick_contact_time_f0_median_s": median(times),
                "kick_early_contact_rate": mean(times < self.early_contact_time_s),
                "post_contact_joint_rms_rad": mean(extra[:, _POST_JOINT][has_post]),
                "post_contact_body_error_m": mean(extra[:, _POST_BODY][has_post]),
                "pre_contact_joint_rms_rad": mean(extra[:, _PRE_JOINT][has_pre]),
                "pre_contact_body_error_m": mean(extra[:, _PRE_BODY][has_pre]),
            }
        )
        return out

    # ------------------------------------------------------------------ reward values (unweighted)
    def allowed(self) -> torch.Tensor:
        """Envs whose goal rewards count: touched, and not before min_contact_time_s."""
        return self.contacted & (self.contact_time >= self.min_contact_time_s - 1e-6)

    def reward_goal_once(self) -> torch.Tensor:
        return self.score_event.float()

    def reward_target_once(self, std: float) -> torch.Tensor:
        return self.target_event * torch.exp(-torch.square(self.min_target_distance) / std**2)

    def reward_double_contact(self) -> torch.Tensor:
        return self.extra_event.float()

    def reward_direction(self, std: float, speed_gate: float) -> torch.Tensor:
        return super().reward_direction(std, speed_gate) * self.allowed()

    def reward_right_foot(self) -> torch.Tensor:
        return super().reward_right_foot() * self.allowed()

    def reward_ball_speed(self, reference_speed: float) -> torch.Tensor:
        return super().reward_ball_speed(reference_speed) * self.allowed()
