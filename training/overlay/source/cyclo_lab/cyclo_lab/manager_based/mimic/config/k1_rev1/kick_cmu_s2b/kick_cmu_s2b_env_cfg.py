"""K1 Rev.1 KickCMU stage 2b: one attempt per episode, goal rewards paid once, tracking restored after contact.

Subclass of the stage-2 configuration (../kick_cmu_s2/, not changed). Start states, ball placement, delay
randomization, friction, termination thresholds and the 130 / 262 observations are stage 2's.
Report: ~/rl_project/reports/20261201_kickcmu_s2b.md.

Optional contact-time gate (off by default):
  env.commands.reference_trajectory.goal_min_contact_time_s=1.4
"""

from dataclasses import fields

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2 import kick_cmu_s2_env_cfg as stage2
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2b import kick_s2b_mdp
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2b.kick_s2b_command import KickStage2BCommandCfg
from cyclo_lab.manager_based.mimic.tracking_env_cfg import TerminationsCfg

_COMMAND = "reference_trajectory"

# One episode = one attempt. The clip has 185 frames at 50 Hz (3.70 s); the "clip_end" termination fires on the
# last frame (184), before the reference would loop. episode_length_s equals the clip length, so the generic
# time-out (185 steps) never comes first: a frame-0 attempt ends after 184 steps, a start at frame k after 184 - k.
EPISODE_LENGTH_S = 3.70
# True: the clip end is a time-out, the value of the last state is bootstrapped (as stage 1 / 2 time-outs).
CLIP_END_IS_TIME_OUT = True

# One-off goal rewards, in reward units (the manager multiplies weight x step_dt, so weight = units / 0.02).
# RoboNaldo stage 3 pays goal_reward_burst 500 x 0.02 s x 10 steps = 100 per goal with about 5 per second of
# tracking over 10 s (ratio about 2). Here the tracking maximum of one attempt is about 17: 20 + 10 gives 1.8.
# Stage 2 collected about 18 from its persistent target / line terms for a kick at the reference time.
GOAL_SCORED_REWARD = 20.0
GOAL_TARGET_REWARD = 10.0  # x exp(-d_min^2 / 0.5^2)
DOUBLE_CONTACT_PENALTY = 2.0  # per second contact

# Anchor tracking weights before / after the first ball contact (stage 2 / stage 1)
ANCHOR_WEIGHT_BEFORE = stage2.ANCHOR_POSITION_WEIGHT  # 0.1
ANCHOR_WEIGHT_AFTER = 0.5


@configclass
class KickCMUS2BRewardsCfg(stage2.KickCMUS2RewardsCfg):
    """Stage-2 rewards; the persistent target-distance and goal-line terms are replaced by one-off ones."""

    ball_target_distance = None
    ball_over_goal_line = None

    goal_scored_once = RewTerm(func=kick_s2b_mdp.goal_scored_once, weight=0.0, params={"command_name": _COMMAND})
    ball_target_distance_once = RewTerm(
        func=kick_s2b_mdp.ball_target_distance_once, weight=0.0, params={"command_name": _COMMAND, "std": 0.5}
    )
    ball_double_contact = RewTerm(
        func=kick_s2b_mdp.ball_double_contact, weight=0.0, params={"command_name": _COMMAND}
    )


@configclass
class KickCMUS2BTerminationsCfg(TerminationsCfg):
    clip_end = DoneTerm(
        func=kick_s2b_mdp.reference_clip_end, params={"command_name": _COMMAND}, time_out=CLIP_END_IS_TIME_OUT
    )


@configclass
class K1Rev1KickCMUS2BEnvCfg(stage2.K1Rev1KickCMUS2EnvCfg):
    rewards: KickCMUS2BRewardsCfg = KickCMUS2BRewardsCfg()
    terminations: KickCMUS2BTerminationsCfg = KickCMUS2BTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()  # all stage-2 settings, including the termination thresholds
        self.episode_length_s = EPISODE_LENGTH_S

        base = self.commands.reference_trajectory
        self.commands.reference_trajectory = KickStage2BCommandCfg(
            **{f.name: getattr(base, f.name) for f in fields(base) if f.name != "class_type"}
        )

        step_dt = self.decimation * self.sim.dt
        self.rewards.goal_scored_once.weight = GOAL_SCORED_REWARD / step_dt
        self.rewards.ball_target_distance_once.weight = GOAL_TARGET_REWARD / step_dt
        self.rewards.ball_double_contact.weight = -DOUBLE_CONTACT_PENALTY / step_dt

        # foot-ball distance only until the contact
        self.rewards.kicking_foot_ball_distance.func = kick_s2b_mdp.kicking_foot_ball_distance_before_contact

        # anchor tracking: stage-2 weights until the contact, stage-1 weights afterwards
        for name, func in (
            ("reference_anchor_position", kick_s2b_mdp.anchor_position_by_phase),
            ("reference_anchor_orientation", kick_s2b_mdp.anchor_orientation_by_phase),
        ):
            term = getattr(self.rewards, name)
            term.func = func
            term.weight = 1.0
            term.params = {
                "command_name": _COMMAND,
                "std": term.params["std"],
                "weight_before": ANCHOR_WEIGHT_BEFORE,
                "weight_after": ANCHOR_WEIGHT_AFTER,
            }


@configclass
class K1Rev1KickCMUS2BPlayEnvCfg(K1Rev1KickCMUS2BEnvCfg):
    """Deployment-like, as the stage-2 Play: frame 0, standing pose, nominal ball, no noise, no delay."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        command = self.commands.reference_trajectory
        command.start_from_zero = True
        command.flat_start_fraction = 1.0
        command.ball_xy_range = 0.0
        command.robot_yaw_range = 0.0
        command.curriculum_steps = 0
        self.events.push_robot = None
        self.observations.policy.enable_corruption = False
        self.actions.joint_pos.fixed_delay_steps = 0
        self.actions.joint_pos.fixed_obs_delay_steps = 0
