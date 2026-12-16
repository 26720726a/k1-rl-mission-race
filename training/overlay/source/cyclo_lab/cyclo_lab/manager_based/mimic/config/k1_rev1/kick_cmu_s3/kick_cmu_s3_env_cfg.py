"""K1 Rev.1 KickCMU S3: one episode = one kick on the course soccer section, half tracking / half goal.

Subclass of the stage-2 configuration (../kick_cmu_s2/, not changed): start states, ball placement, reset noise,
delays, friction, observations (130 / 262), PPO and termination thresholds are the stage-2 ones.  Resume from the
stage-1 checkpoint.  Report: ~/rl_project/reports/20261201_KickCMU_S3.md.

Reward, per step (REWARD_UNIT converts r units into Isaac weight units; Isaac adds weight x value x dt):
  r = 0.5 r_mimic + 0.5 r_goal + r_wall + r_reg
With N = GOAL_STEPS, the episode maximum of 0.5 r_goal is 0.5 N, the same as 0.5 r_mimic summed over the clip.
"""

from dataclasses import fields

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu import kick_cmu_env_cfg as stage1
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2 import kick_cmu_s2_env_cfg as stage2
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s3 import course, kick_s3_mdp
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s3.course_spawner import CoursePartCfg
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s3.kick_s3_command import KickS3CommandCfg

_COMMAND = "reference_trajectory"

EPISODE_LENGTH_S = 3.70  # the clip: 185 frames at 50 Hz; used by Isaac Lab to scale the reward logs
GOAL_STEPS = 185  # N

# ------------------------------------------------------------------ reward
# Isaac weight units per 1.0 of r: 0.5 r_mimic(max 1) then weighs 5.0, the sum of the stage-1 tracking weights,
# so the regularization terms (stage-1 weights) keep their stage-1 strength.
REWARD_UNIT = 10.0
MIMIC_SHARE, GOAL_SHARE = 0.5, 0.5
SCORE_SHARE, DIRECTION_SHARE, EARLY_SHARE = 0.7, 0.3, 0.2  # of N
WALL_PENALTY = 0.5  # r units per step with a wall contact (= the per-step maximum of 0.5 r_mimic)
OUT_PENALTY_SHARE = 0.2  # of N, in r units (r_wall is not multiplied by GOAL_SHARE)
ANCHOR_WEIGHT_BEFORE, ANCHOR_WEIGHT_AFTER, ANCHOR_RAMP_S = 0.1, 0.5, 0.2
VALID_WINDOW_S = (1.55, 1.95)
DIRECTION_STD = 0.30  # rad (0.15 until 2026-12-01: almost no signal at the stage-1 error)
# stds of the stage-1 tracking terms (mimic/tracking_env_cfg.py RewardsCfg)
MIMIC_STDS = {
    "anchor_position": 0.3, "anchor_orientation": 0.4, "body_position": 0.3, "body_orientation": 0.4,
    "body_linear_velocity": 1.0, "body_angular_velocity": 3.14,
}

# ------------------------------------------------------------------ scene
COURSE_PARTS = {"course_walls": "CourseWalls", "goal_frame": "GoalFrame"}
_ARENA_YAW = course.arena_yaw(stage2.KICK_DIRECTION)
_ARENA_POSE = RigidObjectCfg.InitialStateCfg(
    pos=(stage1.BALL_POSITION[0], stage1.BALL_POSITION[1], 0.0),
    rot=(__import__("math").cos(_ARENA_YAW / 2), 0.0, 0.0, __import__("math").sin(_ARENA_YAW / 2)),
)
_ROBOT_FILTERS = [f"{{ENV_REGEX_NS}}/Robot/{name}" for name in stage2.ROBOT_BODY_NAMES]


def _course_part(prim_name: str, boxes=(), capsules=(), color=(0.86, 0.85, 0.80)) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        init_state=_ARENA_POSE,
        spawn=CoursePartCfg(
            boxes=list(boxes),
            capsules=list(capsules),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            activate_contact_sensors=True,
            # friction: ball (1.0, multiply) x 1.0 = 1.0 as on the course; robot-wall = the robot's value.
            # restitution "max": the walls' measured MuJoCo value applies to the ball.
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=course.WALL_FRICTION,
                dynamic_friction=course.WALL_FRICTION,
                restitution=course.WALL_RESTITUTION,
                friction_combine_mode="multiply",
                restitution_combine_mode="max",
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
    )


def _structure_sensor(prim_name: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
        history_length=4,
        update_period=0.0,
        filter_prim_paths_expr=list(_ROBOT_FILTERS),
    )


@configclass
class KickCMUS3SceneCfg(stage2.KickCMUS2SceneCfg):
    """Stage-2 scene plus the course walls and goal frame around each ball."""

    course_walls: RigidObjectCfg = _course_part("CourseWalls", boxes=course.wall_boxes())
    goal_frame: RigidObjectCfg = _course_part("GoalFrame", capsules=course.frame_capsules(), color=(0.97, 0.97, 0.97))
    ball_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        history_length=4,
        update_period=0.0,
        filter_prim_paths_expr=_ROBOT_FILTERS + [f"{{ENV_REGEX_NS}}/{name}" for name in COURSE_PARTS.values()],
    )
    walls_contact: ContactSensorCfg = _structure_sensor("CourseWalls")
    frame_contact: ContactSensorCfg = _structure_sensor("GoalFrame")


@configclass
class K1Rev1KickCMUS3EnvCfg(stage2.K1Rev1KickCMUS2EnvCfg):
    # env spacing 5 m: the course part around each ball is about 3.8 m x 3.6 m
    scene: KickCMUS3SceneCfg = KickCMUS3SceneCfg(num_envs=2048, env_spacing=5.0)

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = EPISODE_LENGTH_S

        base = self.commands.reference_trajectory
        keep = {f.name: getattr(base, f.name) for f in fields(base) if f.name != "class_type"}
        keep.update(start_from_zero=True, curriculum_steps=0)
        self.commands.reference_trajectory = KickS3CommandCfg(
            **keep,
            course_asset_names=dict(COURSE_PARTS),
            structure_sensor_names=("walls_contact", "frame_contact"),
            goal_steps=GOAL_STEPS,
            valid_window_s=VALID_WINDOW_S,
            direction_std=DIRECTION_STD,
            score_share=SCORE_SHARE,
            direction_share=DIRECTION_SHARE,
            early_share=EARLY_SHARE,
            anchor_weight_before=ANCHOR_WEIGHT_BEFORE,
            anchor_weight_after=ANCHOR_WEIGHT_AFTER,
            anchor_ramp_s=ANCHOR_RAMP_S,
            mimic_stds=dict(MIMIC_STDS),
        )

        # rewards: drop the separate tracking terms and every stage-2 ball term; regularization stays
        for name in (
            "reference_anchor_position", "reference_anchor_orientation", "reference_body_position",
            "reference_body_orientation", "reference_body_linear_velocity", "reference_body_angular_velocity",
            "ball_target_distance", "ball_contact_direction", "right_foot_ball_contact", "ball_over_goal_line",
            "kicking_foot_ball_distance", "ball_launch_speed", "ball_overspeed",
        ):
            setattr(self.rewards, name, None)
        goal = GOAL_SHARE * REWARD_UNIT * GOAL_STEPS  # weight x 1.0 on one step = 0.5 N in r units
        p = {"command_name": _COMMAND}
        self.rewards.mimic = RewTerm(func=kick_s3_mdp.mimic, weight=MIMIC_SHARE * REWARD_UNIT, params=p)
        self.rewards.goal_scored = RewTerm(func=kick_s3_mdp.goal_scored, weight=SCORE_SHARE * goal, params=p)
        self.rewards.goal_direction = RewTerm(func=kick_s3_mdp.goal_direction, weight=DIRECTION_SHARE * goal, params=p)
        self.rewards.early_contact = RewTerm(func=kick_s3_mdp.early_contact, weight=-EARLY_SHARE * goal, params=p)
        self.rewards.goal_void = RewTerm(func=kick_s3_mdp.goal_void, weight=-goal, params=p)
        self.rewards.wall_contact = RewTerm(func=kick_s3_mdp.wall_contact, weight=-WALL_PENALTY * REWARD_UNIT, params=p)
        self.rewards.left_area = RewTerm(
            func=kick_s3_mdp.left_area, weight=-OUT_PENALTY_SHARE * REWARD_UNIT * GOAL_STEPS, params=p
        )

        # one episode = one kick
        self.terminations.time_out = None
        self.terminations.clip_end = DoneTerm(func=kick_s3_mdp.clip_end, time_out=True, params=p)
        self.terminations.out_of_area = DoneTerm(func=kick_s3_mdp.robot_out_of_area, params=p)


@configclass
class K1Rev1KickCMUS3PlayEnvCfg(K1Rev1KickCMUS3EnvCfg):
    """Deployment-like: frame 0, standing pose, nominal ball, no alignment noise, no delay."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        command = self.commands.reference_trajectory
        command.flat_start_fraction = 1.0
        command.ball_xy_range = 0.0
        command.robot_yaw_range = 0.0
        command.desync_first_episode = False
        self.events.push_robot = None
        self.observations.policy.enable_corruption = False
        self.actions.joint_pos.fixed_delay_steps = 0
        self.actions.joint_pos.fixed_obs_delay_steps = 0
