"""Stage-2b command: the stage-2 command with the 2b tracker and tracking-error bookkeeping.

An attempt is one episode here: the "clip_end" termination ends it on the last reference frame, before the
stage-2 clip loop would resample the reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.utils import configclass

from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2.kick_command import (
    KickStage2Command,
    KickStage2CommandCfg,
)
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2b.kick_tracker_s2b import KickTrackerS2B

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class KickStage2BCommand(KickStage2Command):
    cfg: KickStage2BCommandCfg

    def __init__(self, cfg: KickStage2BCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.final_frame = self.reference.num_frames - 1
        base = self.tracker
        self.tracker = KickTrackerS2B(
            self.num_envs,
            self.device,
            kick_direction=cfg.kick_direction,
            post_line=cfg.post_line_distance,
            score_line=cfg.score_line_distance,
            mouth_half_width=cfg.mouth_half_width,
            mouth_height=cfg.mouth_height,
            right_foot_index=base.right_foot_index,
            contact_force_threshold=cfg.contact_force_threshold,
            contact_window_steps=cfg.contact_window_steps,
            buffer_size=cfg.stats_buffer_size,
            overspeed_limit=cfg.overspeed_limit,
            final_time_s=self.final_frame * self.dt,
            double_gap_steps=round(cfg.double_contact_gap_s / self.dt),
            min_contact_time_s=cfg.goal_min_contact_time_s,
            early_contact_time_s=cfg.early_contact_time_s,
        )

    def update_kick_state(self):
        if self._env.common_step_counter == self._kick_step:
            return
        super().update_kick_state()
        joint_rms = torch.sqrt(torch.mean(torch.square(self.robot_joint_pos - self.joint_pos), dim=-1))
        body_error = torch.norm(self.aligned_body_position_w - self.robot_body_pos_w, dim=-1).mean(dim=-1)
        self.tracker.add_tracking_error(joint_rms, body_error)


@configclass
class KickStage2BCommandCfg(KickStage2CommandCfg):
    class_type: type = KickStage2BCommand

    double_contact_gap_s: float = 0.1
    """A ball contact after at least this long without one counts as a second contact."""
    goal_min_contact_time_s: float = 0.0
    """Goal rewards only if the first contact is at or after this reference time [s]. 0: no gate."""
    early_contact_time_s: float = 1.4
    """Metric only: frame-0 attempts that touch the ball before this time."""
