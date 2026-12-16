"""K1 Rev.1 KickCMU stage 2: aim the stage-1 kick (starting from the standing pose, with alignment errors).

Subclass of the stage-1 configuration (../kick_cmu/kick_cmu_env_cfg.py, not changed). The policy and
critic observations keep the stage-1 terms, order and size (130 / 262), so a stage-1 checkpoint resumes.
Report: ~/rl_project/reports/20261201_KickCMU_stage2.md.

Every value below can be overridden on the command line, e.g.
  env.commands.reference_trajectory.flat_pose_blend=[1.0,1.0]   (only the MuJoCo entry pose)
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import fields

import isaaclab.sim as sim_utils
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from cyclo_lab.assets.robots.K1_rev1 import K1_REV1_URDF_PATH
from cyclo_lab.manager_based.mimic.config.k1_rev1.base_env_cfg import K1Rev1MimicRewardsCfg
from cyclo_lab.manager_based.mimic.config.k1_rev1.jump_events import (
    DelayedJointPositionActionCfg,
    base_ang_vel_delayed,
    joint_pos_rel_delayed,
    joint_vel_rel_delayed,
)
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu import kick_cmu_env_cfg as stage1
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2 import kick_mdp
from cyclo_lab.manager_based.mimic.config.k1_rev1.kick_cmu_s2.kick_command import KickStage2CommandCfg

_COMMAND = "reference_trajectory"

# ------------------------------------------------------------------ start states
FRAME0_FRACTION = 0.9
EARLY_START_END_S = stage1.BALL_FAR_START_S  # 1.70 s; later starts (far ball) are not used in this stage
FLAT_START_FRACTION = 0.5
ROBOT_YAW_RANGE = 0.175  # +-10 deg
BALL_XY_RANGE = 0.10

# Standing poses (joint name -> rad).
# A: official course reset pose K1_REV1_INIT_STATE
#    (kw_rl_termprj_2026/third_party/cyclo_mjlab/source/assets/robots/robotis_k1/k1_rev1.py:68-82)
_JOINTS = [f"{side}_{name}_joint" for side in ("left", "right") for name in (
    "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll",
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")] + ["waist_yaw_joint"]
_COURSE_INIT_SET = {
    "left_hip_pitch_joint": -0.3, "right_hip_pitch_joint": -0.3,
    "left_knee_joint": 0.63, "right_knee_joint": 0.63,
    "left_ankle_pitch_joint": -0.33, "right_ankle_pitch_joint": -0.33,
    "left_elbow_joint": 0.95, "right_elbow_joint": 0.95,
    "left_shoulder_roll_joint": 0.2, "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2, "right_shoulder_pitch_joint": 0.2,
}
FLAT_POSE_COURSE_INIT = {j: _COURSE_INIT_SET.get(j, 0.0) for j in _JOINTS}
# B: measured state at the kick entry in MuJoCo after the flat-walking policy stood on the course
#    (median of 64 runs, tools/kick_cmu/diag/out/mj_batch_view.npz).
FLAT_POSE_MUJOCO_ENTRY = {
    "left_hip_pitch_joint": -0.132, "left_hip_roll_joint": 0.0, "left_hip_yaw_joint": -0.017,
    "left_knee_joint": 0.22, "left_ankle_pitch_joint": -0.113, "left_ankle_roll_joint": -0.003,
    "right_hip_pitch_joint": -0.128, "right_hip_roll_joint": -0.02, "right_hip_yaw_joint": 0.011,
    "right_knee_joint": 0.2, "right_ankle_pitch_joint": -0.096, "right_ankle_roll_joint": 0.026,
    "waist_yaw_joint": 0.0,
    "left_shoulder_pitch_joint": 0.209, "left_shoulder_roll_joint": 0.251, "left_shoulder_yaw_joint": 0.015,
    "left_elbow_joint": 1.028, "left_wrist_roll_joint": 0.144,
    "right_shoulder_pitch_joint": 0.372, "right_shoulder_roll_joint": -0.251, "right_shoulder_yaw_joint": -0.017,
    "right_elbow_joint": 0.794, "right_wrist_roll_joint": -0.175,
}
# pelvis height with the soles on the ground at blend 0 / 0.5 / 1 (MuJoCo forward kinematics of the course model)
FLAT_ROOT_HEIGHT = (0.7652, 0.7835, 0.7944)
FLAT_POSE_BLEND = (0.0, 1.0)  # every standing pose between A and B (decided 2026-12-01)

# ------------------------------------------------------------------ goal (official course, course_cfg.py)
_GOAL_WIDTH, _GOAL_HEIGHT, _WALL_THICKNESS = 0.60, 0.40, 0.10
_COURSE_GOAL_LINE_Y = 11.478933  # top_y1: north face of the soccer corridor
_COURSE_BALL_Y = 10.108133
KICK_DIRECTION = (
    stage1.GOAL_POSITION[0] - stage1.BALL_POSITION[0],
    stage1.GOAL_POSITION[1] - stage1.BALL_POSITION[1],
)
GOAL_DISTANCE = math.hypot(*KICK_DIRECTION)  # 1.48 m, as in stage 1
POST_LINE_DISTANCE = _COURSE_GOAL_LINE_Y + _WALL_THICKNESS / 2 - _COURSE_BALL_Y  # 1.421
SCORE_LINE_DISTANCE = _COURSE_GOAL_LINE_Y + stage1.BALL_RADIUS - _COURSE_BALL_Y  # 1.481
MOUTH_HALF_WIDTH = _GOAL_WIDTH / 2 - stage1.BALL_RADIUS  # 0.19 (+-7.6 deg at the post line)
MOUTH_HEIGHT = _GOAL_HEIGHT - stage1.BALL_RADIUS  # 0.29

# ------------------------------------------------------------------ physics
# Ball material: PhysX combines two materials with the higher-priority mode (average < min < multiply < max,
# isaaclab physics_materials_cfg.py). Robot shapes use "average", the ground "multiply" with friction 1.0, so
# a ball with friction 1.0 and "multiply" gives ball-robot = robot value (MuJoCo course: the foot geoms have
# priority 1, so ball-foot uses the foot value) and ball-ground = 1.0 (MuJoCo: max(0.8, 1.0)).
BALL_FRICTION_S2 = 1.0

# Delay randomization: copy of the Jump130 settings (../jump130/jump130_env_cfg.py).
DELAY_PROBS = (0.4, 0.5, 0.1)  # P(action delay 0 / 1 / 2 physics steps of 5 ms)
OBS_DELAY_PROB = 0.4  # joint pos / vel and base ang vel one physics step old

# Terminations (RoboNaldo task_params_1.yaml: anchor 0.5, end effectors 0.35)
ANCHOR_HEIGHT_THRESHOLD = 0.5
END_BODY_THRESHOLD = 0.35

# ------------------------------------------------------------------ rewards (weights are multiplied by dt)
ANCHOR_POSITION_WEIGHT = 0.1  # stage 1: 0.5
ANCHOR_ORIENTATION_WEIGHT = 0.1  # stage 1: 0.5
FOOT_DISTANCE_END_S = 2.2  # impact of the reference at 1.74 s

# robot rigid bodies in Isaac: every URDF link (25; the fixed-joint head_link stays a body of its own)
ROBOT_BODY_NAMES = [link.get("name") for link in ET.parse(K1_REV1_URDF_PATH).getroot().findall("link")]


@configclass
class KickCMUS2SceneCfg(stage1.KickCMUSceneCfg):
    """Stage-1 scene plus the ball's contact sensor (one filtered force per robot body)."""

    ball_contact: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        history_length=4,  # = decimation: every physics step of the policy step
        update_period=0.0,
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{name}" for name in ROBOT_BODY_NAMES],
    )


@configclass
class KickCMUS2RewardsCfg(K1Rev1MimicRewardsCfg):
    """Stage-1 tracking and regularization terms plus the kick goal terms.

    Starting point: RoboNaldo stage 2a (task_params_1.yaml, effective weight = weight_scale x 0.8).
    """

    ball_target_distance = RewTerm(
        func=kick_mdp.ball_target_distance, weight=8.0, params={"command_name": _COMMAND, "std": 0.5}
    )
    ball_contact_direction = RewTerm(
        func=kick_mdp.ball_contact_direction,
        weight=2.0,
        params={"command_name": _COMMAND, "std": 0.3, "speed_gate": 1.0},
    )
    right_foot_ball_contact = RewTerm(
        func=kick_mdp.right_foot_ball_contact, weight=0.8, params={"command_name": _COMMAND}
    )
    ball_over_goal_line = RewTerm(
        func=kick_mdp.ball_over_goal_line, weight=2.0, params={"command_name": _COMMAND, "behind_penalty": 0.5}
    )
    kicking_foot_ball_distance = RewTerm(
        func=kick_mdp.kicking_foot_ball_distance,
        weight=0.8,
        params={"command_name": _COMMAND, "std": 0.5, "contact_distance": 0.115, "end_time_s": FOOT_DISTANCE_END_S},
    )
    ball_launch_speed = RewTerm(
        func=kick_mdp.ball_launch_speed, weight=0.2, params={"command_name": _COMMAND, "reference_speed": 3.0}
    )
    ball_overspeed = RewTerm(
        func=kick_mdp.ball_overspeed, weight=-2.0, params={"command_name": _COMMAND, "clip": 5.0}
    )


@configclass
class K1Rev1KickCMUS2EnvCfg(stage1.K1Rev1KickCMUEnvCfg):
    scene: KickCMUS2SceneCfg = KickCMUS2SceneCfg(num_envs=2048, env_spacing=2.5)
    rewards: KickCMUS2RewardsCfg = KickCMUS2RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # reference command: stage-1 settings, with the stage-2 start states, ball placement and metrics
        base = self.commands.reference_trajectory
        keep = {f.name: getattr(base, f.name) for f in fields(base) if f.name != "class_type"}
        keep.update(ball_far_start_s=None, ball_far_position=None, ball_position_noise_xy=(0.0, 0.0))
        self.commands.reference_trajectory = KickStage2CommandCfg(
            **keep,
            frame0_fraction=FRAME0_FRACTION,
            early_start_end_s=EARLY_START_END_S,
            flat_start_fraction=FLAT_START_FRACTION,
            flat_pose_a=dict(FLAT_POSE_COURSE_INIT),
            flat_pose_b=dict(FLAT_POSE_MUJOCO_ENTRY),
            flat_pose_blend=FLAT_POSE_BLEND,
            flat_root_height=FLAT_ROOT_HEIGHT,
            robot_yaw_range=ROBOT_YAW_RANGE,
            ball_xy_range=BALL_XY_RANGE,
            kick_direction=KICK_DIRECTION,
            goal_distance=GOAL_DISTANCE,
            goal_height=stage1.GOAL_POSITION[2],
            post_line_distance=POST_LINE_DISTANCE,
            score_line_distance=SCORE_LINE_DISTANCE,
            mouth_half_width=MOUTH_HALF_WIDTH,
            mouth_height=MOUTH_HEIGHT,
        )

        # ball: friction combination and contact reporting
        self.scene.ball.spawn.physics_material.static_friction = BALL_FRICTION_S2
        self.scene.ball.spawn.physics_material.dynamic_friction = BALL_FRICTION_S2
        self.scene.ball.spawn.physics_material.friction_combine_mode = "multiply"
        self.scene.ball.spawn.activate_contact_sensors = True

        # observations: same terms, order and size; the goal now moves with the ball
        for group in (self.observations.policy, self.observations.critic):
            group.goal_position_b.func = kick_mdp.goal_position_per_env_b
            group.goal_position_b.params = {"command_name": _COMMAND}
        self.observations.policy.motion_anchor_ori_b.func = kick_mdp.reference_anchor_orientation_entry_aligned_b

        # delay randomization (Jump130)
        old = self.actions.joint_pos
        self.actions.joint_pos = DelayedJointPositionActionCfg(
            **{f.name: getattr(old, f.name) for f in fields(old) if f.name != "class_type"}
        )
        self.actions.joint_pos.delay_probs = DELAY_PROBS
        self.actions.joint_pos.obs_delay_prob = OBS_DELAY_PROB
        self.observations.policy.base_ang_vel.func = base_ang_vel_delayed
        self.observations.policy.joint_pos_rel.func = joint_pos_rel_delayed
        self.observations.policy.joint_vel_rel.func = joint_vel_rel_delayed

        # looser tracking of the global anchor, looser early termination
        self.rewards.reference_anchor_position.weight = ANCHOR_POSITION_WEIGHT
        self.rewards.reference_anchor_orientation.weight = ANCHOR_ORIENTATION_WEIGHT
        self.terminations.anchor_height.params["threshold"] = ANCHOR_HEIGHT_THRESHOLD
        self.terminations.end_body_pos.params["threshold"] = END_BODY_THRESHOLD


@configclass
class K1Rev1KickCMUS2PlayEnvCfg(K1Rev1KickCMUS2EnvCfg):
    """Deployment-like: frame 0, standing pose, nominal ball, no alignment noise, no delay."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1e9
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
